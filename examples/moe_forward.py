# MoE Scope | All-to-All | CPU | BF16 | Forward only
# torchrun --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=2 moe_forward.py
import torch
import torch.nn.functional as F
import torch.distributed as dist

EP, EXPERTS, N, K = 2, 8, 4, 2  # N tokens per rank
LOCAL = EXPERTS // EP
WIDTH = 16  # Small example model width
DTYPE = torch.bfloat16
torch.set_num_threads(1)
dist.init_process_group("gloo")
rank = dist.get_rank()
if dist.get_world_size() != EP:
    raise RuntimeError(f"Launch with {EP} processes")

# Router
# [head, source rank, token, Top-k slot], copied from the editor
EXPERT_IDS = torch.tensor([
    [  # Head 0
        [[4,0],[6,5],[1,4],[2,5]],  # R0
        [[6,4],[1,7],[5,3],[1,4]],  # R1
    ],
], dtype=torch.long)
WEIGHTS = torch.tensor([
    [  # Head 0
        [[0.686,0.314],[0.611,0.389],[0.004,0.996],[0.471,0.529]],  # R0
        [[0.837,0.163],[0.052,0.948],[0.592,0.408],[0.032,0.968]],  # R1
    ],
], dtype=torch.float32)
# Each token's weights already sum to one.
torch.testing.assert_close(WEIGHTS.sum(-1), torch.ones_like(WEIGHTS[..., 0]))

def expert(rows, e):
    # Recreate the same small SwiGLU weights for each global expert ID.
    seed = 100 + e
    gen = torch.Generator().manual_seed(seed)
    d = rows.size(1)
    w1 = (torch.randn(d, 4 * d, generator=gen) / d**0.5).to(DTYPE)
    w2 = (torch.randn(2 * d, d, generator=gen) / (2 * d)**0.5).to(DTYPE)
    gate, up = (rows @ w1).chunk(2, dim=-1)
    return (F.silu(gate) * up) @ w2

def moe(x, ids, weights):
    # x [N, D], ids and weights [N, K]
    D = x.size(1)

    # Dispatch / Gather by expert (send)
    # A flat slot i belongs to token i // K. Each destination owns LOCAL experts.
    flat_ids = ids.flatten()
    order = flat_ids.argsort(stable=True)
    send_tokens = order // K
    send_w = weights.flatten()[order]
    send_x = x[send_tokens]
    send_counts = torch.bincount(flat_ids, minlength=EXPERTS).view(EP, LOCAL)

    # Dispatch / All-to-All
    # Exchange expert counts first. Rows of recv_counts are source ranks.
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    send = send_counts.sum(1).tolist()
    recv = recv_counts.sum(1).tolist()

    # Exchange activation rows, routing weights and original token IDs with the same splits.
    recv_x = x.new_empty((sum(recv), D))
    recv_w = weights.new_empty(sum(recv))
    recv_tokens = send_tokens.new_empty(sum(recv))
    dist.all_to_all_single(recv_x, send_x, output_split_sizes=recv,
                           input_split_sizes=send)
    dist.all_to_all_single(recv_w, send_w, output_split_sizes=recv,
                           input_split_sizes=send)
    dist.all_to_all_single(recv_tokens, send_tokens, output_split_sizes=recv,
                           input_split_sizes=send)

    # Dispatch / Gather by expert (receive)
    # Rebuild local expert IDs from the source-major counts.
    recv_ids = torch.arange(LOCAL).repeat(EP).repeat_interleave(recv_counts.flatten())
    perm = recv_ids.argsort(stable=True)
    batch = recv_x[perm]
    row_weights = recv_w[perm]
    counts = recv_counts.sum(0)

    # Experts
    parts = batch.split(counts.tolist())
    expert_y = torch.cat([
        expert(rows, rank * LOCAL + i)
        for i, rows in enumerate(parts)
    ])
    # Apply each routing weight once on the expert rank, before combine.
    weighted = (expert_y.float() * row_weights[:, None]).to(DTYPE)

    # Gather by token + Sum
    # Align (original rank, token ID) keys with the expert-ordered output rows.
    owners = torch.arange(EP).repeat_interleave(recv_counts.sum(1))
    row_keys = (owners * N + recv_tokens)[perm]
    return_keys, group = row_keys.unique(sorted=True, return_inverse=True)
    return_send = torch.bincount(return_keys // N, minlength=EP).tolist()

    # Dispatch already tells the owner which expert ranks will return a partial.
    # Each peer sends unique tokens in ascending order.
    expert_ranks = torch.arange(EP).repeat_interleave(send_counts.sum(1))
    expected_keys = (expert_ranks * N + send_tokens).unique(sorted=True)
    return_recv = torch.bincount(expected_keys // N, minlength=EP).tolist()

    # Accumulate in FP32 and send one BF16 partial sum per token and peer.
    partial = torch.zeros((return_keys.numel(), D), dtype=torch.float32)
    partial.index_add_(0, group, weighted.float())
    send_y = partial.to(DTYPE)

    # Combine / All-to-All
    # The return split sizes count unique token rows, not expert assignments.
    returned = x.new_empty((sum(return_recv), D))
    dist.all_to_all_single(returned, send_y, output_split_sizes=return_recv,
                           input_split_sizes=return_send)

    # Gather by token + Sum
    # Sum the partials from different expert ranks at the original token position.
    out = torch.zeros_like(x, dtype=torch.float32)
    out.index_add_(0, expected_keys % N, returned.float())
    return out.to(DTYPE)

def checked_forward(x):
    ids = EXPERT_IDS[0, rank]
    weights = WEIGHTS[0, rank]
    y = moe(x, ids, weights)

    # Direct reference: evaluate each selected expert without any permutations.
    ref = torch.zeros((EP, N, x.size(1)), dtype=torch.float32)
    for t in range(N):
        for j, e in enumerate(ids[t].tolist()):
            value = expert(x[t:t + 1], e)[0]
            contribution = weights[t, j] * value.float()
            ref[e // LOCAL, t] += contribution.to(DTYPE).float()  # BF16 combine input
    ref = ref.to(DTYPE).float().sum(dim=0)  # Match the BF16 return payload.
    torch.testing.assert_close(y, ref.to(DTYPE), rtol=0.01, atol=0.002)
    return y

torch.manual_seed(7)
inputs = torch.randn(EP, N, WIDTH).to(DTYPE)[rank]

output = checked_forward(inputs)

assert output.shape == inputs.shape and torch.isfinite(output).all()
print(f"R{rank} | {N} tokens | Top-{K} | reference passed | y[0, :4] = {output[0, :4].tolist()}")
dist.destroy_process_group()
