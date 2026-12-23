const MoeExchange = (() => {
  'use strict';
  const {headCount, headsPerRank, expertChoices, editorRows, sameRow, localStageNames, routingMode, jointDispatch, tensorParallelSize} =
    typeof module !== 'undefined' && module.exports ? require('./model.js') : MoeModel;

  // The diagram indexes global ranks. PyTorch splits follow process-group order.
  function splitsForRank(matrix,rank,peers=matrix.map((_,i)=>i)) {
    return {send:peers.map(i=>matrix[rank][i]),receive:peers.map(i=>matrix[i][rank])};
  }

  // Render one source's inputs per line so a hand-edited router can be replayed
  // without relying on Python and JavaScript sharing a random number generator.
  function table(name,heads,c,key,dtype,worldSize) {
    const n=c.tokens/worldSize;
    const data=heads.map((routes,h)=>{
      const rows=Array.from({length:worldSize},(_,r)=>{
        const values=routes.slice(r*n,(r+1)*n).map(row=>row.map(a=>a[key]));
        return `        ${JSON.stringify(values)},  # R${r}`;
      });
      return `    [  # Head ${h}\n${rows.join('\n')}\n    ],`;
    });
    return `${name} = torch.tensor([\n${data.join('\n')}\n], dtype=torch.${dtype})`;
  }

  function choiceRouter(c,routes,worldSize) {
    const world=c.tp>1?'WORLD':'EP', source=c.tp>1?'global_rank':'rank';
    const picks=editorRows(c,routes);
    const {logits,picks:seeded}=expertChoices(c,'random',c.seed);
    const replay=picks.some((row,e)=>!sameRow(row,seeded[e]));
    const tensor=(rows,dtype)=>`torch.tensor([\n${rows.map(row=>'    '+JSON.stringify(row)+',').join('\n')}\n], dtype=torch.${dtype})`;
    const gather=worldSize===1?'scores = local_scores':`# Select over ${c.tp>1?'all global ranks':'the full EP group'} before any activation dispatch.
parts = [torch.empty_like(local_scores) for _ in range(${world})]
dist.all_gather(parts, local_scores${c.tp>1?', group=dist.group.WORLD':''})
scores = torch.cat(parts)`;
    const selection=replay?`# Replay the preset or edited picks directly, [expert, capacity].
token_ids = ${tensor(picks.map(row=>row.map(a=>a.t)),'long')}
gates = ${tensor(picks.map(row=>row.map(a=>a.w)),'float32')}`:
      `# Seeded example logits, [token, expert]. Normalize across experts.
logits = ${tensor(logits,'float64')}
local_scores = logits.view(${world}, N, EXPERTS)[${source}].softmax(dim=-1)
${gather}
# Each expert picks tokens independently. Preserve their original scores.
gates, token_ids = scores.T.topk(CAPACITY, dim=1)
gates = gates.round(decimals=6).float()`;

    const n=c.tokens/worldSize;
    const sources=c.tp>1?Array.from({length:worldSize},(_,r)=>
      `# Tokens [${r*n}:${(r+1)*n}] on R${r}\n`).join(''):'';
    return `${sources}${selection}

# Transpose picks into a token-major lookup. -1 marks an unselected pair.
ids = torch.full((${world} * N, EXPERTS), -1, dtype=torch.long)
weights = torch.zeros(${world} * N, EXPERTS)
experts = torch.arange(EXPERTS)[:, None].expand_as(token_ids)
ids[token_ids, experts] = experts
weights[token_ids, experts] = gates
assert torch.all((ids >= 0).sum(0) == CAPACITY)
EXPERT_IDS = ids.view(1, ${world}, N, EXPERTS)
WEIGHTS = weights.view(1, ${world}, N, EXPERTS)`;
  }


  // A rank starts with full tokens. After the first transpose it owns
  // complete heads, including every expert and every token for those heads.
  function headParallel(add,local,target,groupArg,source) {
    add(null,null,`w_in = (torch.randn(WIDTH, WIDTH) / WIDTH**0.5).to(DTYPE)
w_out = (torch.randn(WIDTH, WIDTH) / WIDTH**0.5).to(DTYPE)`);
    add('project','Project + split',`# [local tokens, heads, head width]
projected = (inputs @ w_in).view(N, HEADS, HEAD_DIM)
parts = projected.transpose(0, 1).contiguous()`);
    if (local) {
      add(null,null,'by_head = parts');
    } else {
      add('head-send','All-to-All / To heads',`# Send LOCAL_HEADS consecutive heads to each rank, before Top-k routing.
received = torch.empty_like(parts)
dist.all_to_all_single(received, parts${groupArg})
# [source, local head, token, feature] -> [local head, all tokens, feature]
by_head = received.view(HEAD_PARALLEL, LOCAL_HEADS, N, HEAD_DIM)
by_head = by_head.transpose(0, 1).reshape(LOCAL_HEADS, HEAD_PARALLEL * N, HEAD_DIM)`);
    }
    add(null,null,`# Read the editor's router outputs only after the head layout is ready.
results = []
for i, rows in enumerate(by_head):
    head = rank * LOCAL_HEADS + i
    results.append(moe(rows, head))`);
    if (local) {
      add(null,null,'returned = torch.stack(results)');
    } else {
      add('head-return','All-to-All / To token owners',`# One summed sub-token per head and token, independent of K.
outgoing = torch.stack(results).view(LOCAL_HEADS, HEAD_PARALLEL, N, HEAD_DIM)
outgoing = outgoing.transpose(0, 1).contiguous().view(HEADS, N, HEAD_DIM)
returned = torch.empty_like(outgoing)
dist.all_to_all_single(returned, outgoing${groupArg})`);
    }
    add('reconstruct','Concat + projection',`# Join heads in their original order on the source rank.
joined = returned.transpose(0, 1).reshape(N, WIDTH)
${target} = joined @ w_out`);
    add(null,null,`# Verify the returned heads against direct, per-token local evaluation.
ref = torch.zeros_like(projected, dtype=torch.float32)
for t in range(N):
    for h in range(HEADS):
        for j, e in enumerate(EXPERT_IDS[h, ${source}, t].tolist()):
            y = expert(projected[t:t + 1, h], e, h)[0]
            ref[t, h] += WEIGHTS[h, ${source}, t, j] * y.float()
torch.testing.assert_close(joined, ref.to(DTYPE).reshape(N, WIDTH), rtol=0.01, atol=0.002)`);
  }

  function processGroups(parallel,tp,ranks,joint,shared) {
    if (ranks===1 && tp===1) return 'rank = 0';
    const size=tp===1?parallel:'WORLD';
    const groups=[];
    if (tp>1 && !joint && ranks>1) groups.push(`# Every process creates the same groups in the same order.
# Route tokens across ${parallel} ranks at a fixed TP shard.
for shard in range(TP):
    peers = [r * TP + shard for r in range(${parallel})]
    group = dist.new_group(peers)
    if shard == tp_rank:
        route_group = group`);
    if (tp>1 && (!joint || shared)) groups.push(ranks===1?'tp_group = dist.group.WORLD':`# ${joint?'Only the shared expert needs its own TP group.':'Gather expert rows and reduce-scatter outputs at a fixed '+parallel+' coordinate.'}
for r in range(${parallel}):
    peers = [r * TP + shard for shard in range(TP)]
    group = dist.new_group(peers)
    if r == rank:
        tp_group = group`);
    return `dist.init_process_group("gloo")
${tp===1?'rank = dist.get_rank()':`TP = ${tp}
WORLD = ${parallel} * TP
global_rank = dist.get_rank()
# rank is the ${parallel} coordinate. Global rank = rank * TP + tp_rank.
rank, tp_rank = divmod(global_rank, TP)`}
if dist.get_world_size() != ${size}:
    raise RuntimeError(f"Launch with {${size}} processes")${groups.length?'\n\n'+groups.join('\n\n'):''}`;
  }

  // Sequence-parallel inputs have distinct rows. The shared expert has equal
  // splits, while routed experts need per-peer counts and padded transfers.
  const tpGather=`def tp_gather(rows):
    pieces = [torch.empty_like(rows) for _ in range(TP)]
    dist.all_gather(pieces, rows, group=tp_group)
    return torch.stack(pieces)`;
  const tpScatter=`def tp_scatter(partials):
    local = partials.new_empty((partials.size(0) // TP, partials.size(1)))
    if hasattr(dist, "reduce_scatter_single"):
        dist.reduce_scatter_single(local, partials, group=tp_group)
    else:
        dist.reduce_scatter_tensor(local, partials, group=tp_group)
    return local.to(DTYPE)`;

  // A stage is written once. The inspector, clipboard and exported file all
  // use the same source, including the route snapshot and all active heads.
  function program(c,headRoutes) {
    const {ranks,experts,k,type}=c;
    const tp=tensorParallelSize(c), worldSize=ranks*tp;
    const sourceRank=tp>1?'global_rank':'rank';
    const mode=routingMode(c);
    const joint=jointDispatch(c);
    const separateTP=tp>1 && !joint;
    const groupArg=joint?', group=dist.group.WORLD':tp>1?', group=route_group':'';
    const routeSize=joint?'WORLD':'EP';
    const local=ranks===1 && !joint;
    const multiLatent=mode==='hp';
    const choice=type==='expert-choice';
    const shared=c.shared===1;
    const deep=mode==='deepep';
    const allgather=mode==='allgather';
    const alltoall=mode==='a2a';
    const numHeads=headCount(c);
    if (multiLatent) headsPerRank(c);
    const heads=headRoutes.slice(0,numHeads);
    if (heads.length!==numHeads) throw new Error("Missing head routes.");
    const parallel=multiLatent?'HEAD_PARALLEL':'EP';
    const filename='moe_forward.py';
    const command=worldSize===1?`python ${filename}`:
      `torchrun --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=${worldSize} ${filename}`;
    const blocks=[], stages=new Map();
    const section=({title,source})=>`# ${title}\n${source}`;
    function add(id,title,source,indented=false) {
      const step={title,source};
      if (id) stages.set(id,step);
      const body=id?section(step):source;
      blocks.push(indented ? body.replace(/^(?=.)/gm,'    ') : body);
    }
    const stage=(id,title,source)=>add(id,title,source,true);
    // Joint dispatchers keep TP partials in FP32 until the group reduction.
    const bf16Combine=alltoall || (deep && !joint);
    const modeLabel = multiLatent?'Head Parallel':local?(tp===1?'Local only':'EP = 1'):deep?'Flex / DeepEP layout in PyTorch (no DeepEP kernels)':
      allgather?'AllGather / ReduceScatter':'All-to-All';
    const groups=processGroups(parallel,tp,ranks,joint,shared);
    add(null,null,`# MoE Scope | ${choice?'Expert Choice MoE | ':''}${modeLabel}${tp>1?' | TP/SP = '+tp:''} | CPU | BF16 | Forward only
# ${command}
import torch
import torch.nn.functional as F${worldSize===1?'':'\nimport torch.distributed as dist'}

${parallel}, EXPERTS, N, ${choice?'CAPACITY':'K'} = ${ranks}, ${experts}, ${c.tokens/worldSize}, ${k}  # N tokens per rank
${multiLatent?`WIDTH = 16  # Small example model width
HEADS = ${numHeads}
HEAD_DIM = WIDTH // HEADS
LOCAL_HEADS = HEADS // HEAD_PARALLEL`:`LOCAL = EXPERTS // EP
WIDTH = 16  # Small example model width`}
DTYPE = torch.bfloat16
torch.set_num_threads(1)
${groups}`);
    if (choice) add('router','Expert Choice router',choiceRouter(c,heads[0],worldSize));
    else add('router','Router',`# [head, source rank, token, Top-k slot], copied from the editor
${table('EXPERT_IDS',heads,c,'e','long',worldSize)}
${table('WEIGHTS',heads,c,'w','float32',worldSize)}
# Each token's weights already sum to one.
torch.testing.assert_close(WEIGHTS.sum(-1), torch.ones_like(WEIGHTS[..., 0]))`);

    const shardArg=tp>1?', shard=tp_rank':'';
    const expert=`def expert(rows, e${multiLatent?', head=0':''}${tp>1?', shard=None':''}):
    # Recreate the same small SwiGLU weights for each ${multiLatent?'(head, expert) pair':'global expert ID'}.
    seed = 100 + e${multiLatent?' + head * EXPERTS':''}
    gen = torch.Generator().manual_seed(seed)
    d = rows.size(1)
    w1 = (torch.randn(d, 4 * d, generator=gen) / d**0.5).to(DTYPE)
    w2 = (torch.randn(2 * d, d, generator=gen) / (2 * d)**0.5).to(DTYPE)
    ${tp>1?`if shard is not None:
        # Take matching hidden channels from gate, up and down.
        w_gate, w_up = w1.chunk(2, dim=1)
        gate = rows @ w_gate.chunk(TP, dim=1)[shard]
        up = rows @ w_up.chunk(TP, dim=1)[shard]
        down = w2.chunk(TP, dim=0)[shard]
        return (F.silu(gate) * up).float() @ down.float()

    # The direct reference uses full weights and no communication.
    `:''}gate, up = (rows @ w1).chunk(2, dim=-1)
    return (F.silu(gate) * up)${joint?'.float() @ w2.float()':' @ w2'}`;
    add(null,null,expert);
    if (separateTP || (shared && tp>1)) {
      add(null,null,tpGather);
      add(null,null,tpScatter);
    }
    add(null,null,multiLatent?`def moe(x, head):
    # ${tp>1?'One head, with sequence rows from the current HP group.':'All tokens for one head. Every expert of this head is local.'}`:`def moe(x, ids, weights):
    # x [N, D], ids and weights [N, ${choice?'EXPERTS':'K'}]
    D = x.size(1)`);
    const choiceOrder=`# Flatten only selected pairs. A token can appear zero or more times.
tokens, flat_ids = torch.where(ids >= 0)
order = flat_ids.argsort(stable=True)`;
    const localExpertBatch=`row, slot = torch.where(all_ids // LOCAL == rank)
local_e = all_ids[row, slot] % LOCAL
perm = local_e.argsort(stable=True)
row, slot = row[perm], slot[perm]
batch = all_x[row]
row_weights = all_w[row, slot]
counts = torch.bincount(local_e, minlength=LOCAL)`;
    if (local || multiLatent) {
      const sources=tp>1?'head, tp_rank::TP':'head';
      const router=multiLatent?`# Match the editor's Top-k outputs to the received source-major rows.
ids = EXPERT_IDS[${sources}].reshape(HEAD_PARALLEL * N, K)
weights = WEIGHTS[${sources}].reshape(HEAD_PARALLEL * N, K)
`:'';
      stage('permute',localStageNames.gather,choice?`${choiceOrder}
batch = x[tokens[order]]
row_weights = weights[tokens, flat_ids][order]
counts = torch.bincount(flat_ids, minlength=EXPERTS)`:`${router}# Sorted slots point straight to the input tokens.
order = ids.flatten().argsort(stable=True)
batch = x[order // K]
row_weights = weights.flatten()[order]
counts = torch.bincount(ids.flatten(), minlength=EXPERTS)`);
    } else if (allgather) {
      stage('gather',joint?'EP × TP AllGather':'AllGather',`def gather(t):
    parts = [torch.empty_like(t) for _ in range(${routeSize})]
    dist.all_gather(parts, t${groupArg})
    return torch.cat(parts)

# Source-rank order. This collective can overlap router computation.
all_x = gather(x)  # [${routeSize} * N, D]`);
      stage('gather-metadata','Router / Routing metadata AllGather',`# Gather expert IDs and routing weights in the same order as the activations.
all_ids = gather(ids)      # [${routeSize} * N, ${choice?'EXPERTS':'K'}]
all_w = gather(weights)   # [${routeSize} * N, ${choice?'EXPERTS':'K'}]`);
      stage('permute',localStageNames.gather,`# Pack the gathered token rows into contiguous local expert batches.
${localExpertBatch}`);
    } else if (deep) {
      stage('dispatch',joint?'Flex dispatch · EP × TP':'Dispatch',`# One activation per (destination rank, token), even with several hits.
${joint?`# Expand each selected expert to all TP shards of its EP owner.
selected, slot = torch.where(ids >= 0)
ep_dest = ids[selected, slot] // LOCAL
destinations = ep_dest[:, None] * TP + torch.arange(TP)
pairs = (destinations * N + selected[:, None]).unique(sorted=True)`:choice?`selected, selected_ids = torch.where(ids >= 0)
pairs = ((selected_ids // LOCAL) * N + selected).unique(sorted=True)`:
'pairs = ((ids // LOCAL) * N + torch.arange(N)[:, None]).unique(sorted=True)'}
tokens = pairs % N
sizes = torch.bincount(pairs // N, minlength=${routeSize})
incoming = torch.empty_like(sizes)
dist.all_to_all_single(incoming, sizes${groupArg})
send, recv = sizes.tolist(), incoming.tolist()

def exchange(t, src_sizes, dst_sizes):
    out = t.new_empty((sum(dst_sizes), t.size(1)))
    dist.all_to_all_single(out, t.contiguous(), output_split_sizes=dst_sizes,
                           input_split_sizes=src_sizes${groupArg})
    return out

# Route metadata travels separately in this reference implementation.
all_x = exchange(x[tokens], send, recv)
all_ids = exchange(ids[tokens], send, recv)
all_w = exchange(weights[tokens], send, recv)
${localExpertBatch}`);
    } else {
      const order=choice?`${choiceOrder}
send_tokens = tokens[order]
send_w = weights[tokens, flat_ids][order]`:`# A flat slot i belongs to token i // K. Each destination owns LOCAL experts.
flat_ids = ids.flatten()
order = flat_ids.argsort(stable=True)
send_tokens = order // K
send_w = weights.flatten()[order]`;
      stage('reorder',`Dispatch / ${localStageNames.gather} (send)`,`${order}
send_x = x[send_tokens]
send_counts = torch.bincount(flat_ids, minlength=EXPERTS).view(EP, LOCAL)`);
      stage('send-split','Dispatch / All-to-All',`# Exchange expert counts first. Rows of recv_counts are source ranks.
recv_counts = torch.empty_like(send_counts)
dist.all_to_all_single(recv_counts, send_counts${groupArg})
send = send_counts.sum(1).tolist()
recv = recv_counts.sum(1).tolist()

# Exchange activation rows, routing weights and original token IDs with the same splits.
recv_x = x.new_empty((sum(recv), D))
recv_w = weights.new_empty(sum(recv))
recv_tokens = send_tokens.new_empty(sum(recv))
dist.all_to_all_single(recv_x, send_x, output_split_sizes=recv,
                       input_split_sizes=send${groupArg})
dist.all_to_all_single(recv_w, send_w, output_split_sizes=recv,
                       input_split_sizes=send${groupArg})
dist.all_to_all_single(recv_tokens, send_tokens, output_split_sizes=recv,
                       input_split_sizes=send${groupArg})`);
      stage('permute',`Dispatch / ${localStageNames.gather} (receive)`,`# Rebuild local expert IDs from the source-major counts.
recv_ids = torch.arange(LOCAL).repeat(EP).repeat_interleave(recv_counts.flatten())
perm = recv_ids.argsort(stable=True)
batch = recv_x[perm]
row_weights = recv_w[perm]
counts = recv_counts.sum(0)`);
    }

    if (separateTP) stage('tp-gather','TP AllGather',`# Each TP rank holds different rows, already sorted by local expert.
tp_counts = tp_gather(counts)  # [TP, local experts]
sizes = tp_counts.sum(1)
# Gloo needs equal buffers, including when the whole group is idle.
stride = max(1, int(sizes.max()))
padded = batch.new_zeros((stride, batch.size(1)))
padded[:batch.size(0)] = batch
gathered = tp_gather(padded).flatten(0, 1)

# Drop padding and merge rows by expert. Save their TP-major return positions.
valid = torch.arange(stride)[None, :] < sizes[:, None]
local_ids = torch.arange(counts.numel()).repeat(TP)
expert_ids = local_ids.repeat_interleave(tp_counts.flatten())
positions = torch.where(valid.flatten())[0][expert_ids.argsort(stable=True)]
batch = gathered[positions]
counts = tp_counts.sum(0)`);
    const compute=`parts = batch.split(counts.tolist())
expert_y = torch.cat([
    expert(rows, ${multiLatent?'i, head':'rank * LOCAL + i'}${shardArg})
    for i, rows in enumerate(parts)
])`;
    const weight=`# Apply each routing weight once ${multiLatent?'on the head rank, before restoring token order.':'on the expert rank, before combine.'}
weighted = (expert_y.float() * row_weights[:, None])${bf16Combine?'.to(DTYPE)':''}`;
    if (separateTP) {
      stage('experts','Expert shards',compute);
      stage('tp-scatter','TP ReduceScatter',`# Restore TP-major order and sum the partial down-projections in FP32.
partials = expert_y.new_zeros((TP * stride, expert_y.size(1)))
partials[positions] = expert_y
expert_y = tp_scatter(partials)[:row_weights.numel()]
${weight}`);
    } else {
      stage('experts',joint?'Expert shards':'Experts',compute+'\n'+weight);
    }

    if (deep) {
      stage('combine',joint?'Flex combine · EP × TP':'Combine',`# Scatter-add the weighted expert rows into one partial sum per token.
partial = torch.zeros_like(all_x, dtype=torch.float32)
partial.index_add_(0, row, weighted.float())
returned = exchange(${joint?'partial':'partial.to(DTYPE)'}, recv, send)
${joint?'# Sum all selected expert and TP shard contributions at the token owner.\n':''}out = torch.zeros(N, D)
out.index_add_(0, tokens, returned.float())
return out.to(DTYPE)`);
    } else if (allgather) {
      stage('unpermute-sum',localStageNames.gatherSum,`# Scatter-add weighted expert rows back to token order on this rank.
partial = torch.zeros(${routeSize} * N, D)
partial.index_add_(0, row, weighted)`);
      stage('scatter',joint?'EP × TP ReduceScatter':'ReduceScatter',`${joint?'# Sum weighted contributions across experts and TP shards, restoring the original sequence rows.\n':''}out = torch.empty(N, D)
if hasattr(dist, "reduce_scatter_single"):
    dist.reduce_scatter_single(out, partial${groupArg})
else:
    dist.reduce_scatter_tensor(out, partial${groupArg})
return out.to(DTYPE)`);
    } else if (alltoall) {
      stage('local-sum',localStageNames.gatherSum,`# Align (original rank, token ID) keys with the expert-ordered output rows.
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
send_y = partial.to(DTYPE)`);
      stage('return-split','Combine / All-to-All',`# The return split sizes count unique token rows, not expert assignments.
returned = x.new_empty((sum(return_recv), D))
dist.all_to_all_single(returned, send_y, output_split_sizes=return_recv,
                       input_split_sizes=return_send${groupArg})`);
      stage('unpermute-sum',localStageNames.gatherSum,`# Sum the partials from different expert ranks at the original token position.
out = torch.zeros_like(x, dtype=torch.float32)
out.index_add_(0, expected_keys % N, returned.float())
return out.to(DTYPE)`);
    }
    if (local || multiLatent) {
      const undo='weighted[order.argsort()]';
      const shape=multiLatent?'HEAD_PARALLEL * N, K, HEAD_DIM':'N, K, D';
      const restore=choice?`# Restore the original order of selected (token, expert) pairs.
restored = ${undo}`:`# Undo the initial expert sort to recover [token, Top-k slot, feature].
restored = ${undo}.view(${shape})`;
      const sum=choice?`# Accumulate variable numbers of contributions. Unselected rows stay zero.
out = torch.zeros_like(x, dtype=torch.float32)
out.index_add_(0, tokens, restored.float())
return out.to(DTYPE)`:`# The expert outputs are already weighted. Sum the Top-k slots in FP32.
return restored.float().sum(dim=1).to(DTYPE)`;
      const source=[section({title:'Restore route order',source:restore}),section({title:'Sum by token',source:sum})].join('\n\n');
      add(null,null,source,true);
      stages.set('unpermute-sum',{title:localStageNames.gatherSum,source});
    }
    if (!multiLatent) {
      add(null,null,`def checked_forward(x):
    ids = EXPERT_IDS[0, ${sourceRank}]
    weights = WEIGHTS[0, ${sourceRank}]
    y = moe(x, ids, weights)

    # Direct reference: evaluate each selected expert without any permutations.
    ref = ${alltoall?'torch.zeros((EP, N, x.size(1)), dtype=torch.float32)':'torch.zeros_like(x, dtype=torch.float32)'}
    for t in range(N):
        for j, e in enumerate(ids[t].tolist()):
${choice?'            if e < 0:\n                continue\n':''}            value = expert(x[t:t + 1], e)[0]
            contribution = weights[t, j] * value.float()
            ${alltoall?'ref[e // LOCAL, t]':'ref[t]'} += contribution${bf16Combine?'.to(DTYPE).float()  # BF16 combine input':''}
    ${alltoall?'ref = ref.to(DTYPE).float().sum(dim=0)  # Match the BF16 return payload.\n    ':deep && !joint?'# DeepEP also rounds each rank-local partial sum to BF16.\n    ':''}torch.testing.assert_close(y, ref.to(DTYPE), rtol=${deep && !joint?'0.02, atol=0.02':'0.01, atol=0.002'})
    return y`);
    }
    add(null,null,`torch.manual_seed(7)
inputs = torch.randn(${tp>1?'WORLD':parallel}, N, WIDTH).to(DTYPE)[${sourceRank}]`);
    const target=shared?'routed':'output';
    if (shared) {
      add('shared','Shared expert',`# Use the same weights on every rank, after all routed expert IDs.
# Process each original token once, at full model width.
shared_id = ${multiLatent?'HEADS * EXPERTS':'EXPERTS'}
${tp>1?`# All sequence shards have N rows, so S0 needs no padding or permutation.
shared_x = tp_gather(inputs).flatten(0, 1)
shared_partial = expert(shared_x, shared_id, shard=tp_rank)
shared_out = tp_scatter(shared_partial)`:'shared_out = expert(inputs, shared_id)'}`);
    }
    if (multiLatent) {
      headParallel(add,local,target,groupArg,sourceRank);
    } else if (type==='latent') {
      add('project','Down-projection',`inner = WIDTH // 2
w_in = (torch.randn(WIDTH, inner) / WIDTH**0.5).to(DTYPE)
projected = inputs @ w_in`);
      add(null,null,'result = checked_forward(projected)');
      add('reconstruct','Up-projection',`w_out = (torch.randn(inner, WIDTH) / inner**0.5).to(DTYPE)
${target} = result @ w_out`);
    } else {
      add(null,null,`${target} = checked_forward(inputs)`);
    }
    if (shared) {
      add('add','Add',`# Add both branches at model width on the original rank.
output = (routed.float() + shared_out.float()).to(DTYPE)`);
      add(null,null,`# Check the shared branch with independent per-token calls.
ref_shared = torch.cat([expert(inputs[t:t + 1], shared_id) for t in range(N)])${joint?'.to(DTYPE)':''}
ref_output = (routed.float() + ref_shared.float()).to(DTYPE)
torch.testing.assert_close(output, ref_output, rtol=0.01, atol=0.002)`);
    }
    const label=tp>1?`R{global_rank} · ${multiLatent?'HP':'EP'} {rank} · TP {tp_rank}`:'R{rank}';
    add(null,null,`assert output.shape == inputs.shape and torch.isfinite(output).all()
print(f"${label} | {N} tokens | ${choice?'Capacity {CAPACITY}':'Top-{K}'} | reference passed | y[0, :4] = {output[0, :4].tolist()}")${worldSize===1?'':'\ndist.destroy_process_group()'}`);

    // Show the helper with each excerpt, but define it only once in the script.
    for (const id of ['experts','shared']) {
      if (stages.has(id)) stages.get(id).source+=`\n\n# Helper defined above moe() in the full script\n${expert}`;
    }
    if (tp>1) {
      for (const [id,helper] of [['tp-gather',tpGather],['tp-scatter',tpScatter]]) {
        if (separateTP) stages.get(id).source+='\n\n'+helper;
        if (shared) stages.get('shared').source+='\n\n'+helper;
      }
    }
    function group(id,title,children) {
      const source=children.map(key=>section(stages.get(key))).join('\n\n');
      stages.set(id,{title,source});
    }
    if (alltoall) {
      group('dispatch','Dispatch',['reorder','send-split','permute']);
      group('combine','Combine',['local-sum','return-split','unpermute-sum']);
    }
    if (allgather) {
      group('dispatch','Dispatch',['gather','gather-metadata','permute']);
      group('combine','Combine',['unpermute-sum','scatter']);
    }
    return {command,filename,stages,source:blocks.join('\n\n')+'\n'};
  }

  return {splitsForRank,program};
})();

if (typeof module !== 'undefined' && module.exports) module.exports=MoeExchange;
