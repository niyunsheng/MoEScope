const MoeExchange = (() => {
  'use strict';
  const {headCount, headsPerRank, choiceLogits, editorRows, routesFor} = typeof module !== 'undefined' && module.exports ? require('./model.js') : MoeModel;

  function splitsForRank(matrix,rank) {
    return {send:matrix[rank],receive:matrix.map(row=>row[rank])};
  }

  // Render one rank's inputs per line so a hand-edited router can be replayed
  // without relying on Python and JavaScript sharing a random number generator.
  function table(name,heads,c,key,dtype) {
    const n=c.tokens/c.ranks;
    const data=heads.map((routes,h)=>{
      const rows=Array.from({length:c.ranks},(_,r)=>{
        const values=routes.slice(r*n,(r+1)*n).map(row=>row.map(a=>a[key]));
        return `        ${JSON.stringify(values)},  # R${r}`;
      });
      return `    [  # Head ${h}\n${rows.join('\n')}\n    ],`;
    });
    return `${name} = torch.tensor([\n${data.join('\n')}\n], dtype=torch.${dtype})`;
  }

  function choiceRouter(c,routes) {
    const picks=editorRows(c,routes);
    const random=editorRows(c,routesFor(c,'random',c.seed));
    const replay=picks.some((row,e)=>row.some(({t,w},j)=>t!==random[e][j].t || w!==random[e][j].w));
    const tensor=(rows,dtype)=>`torch.tensor([\n${rows.map(row=>'    '+JSON.stringify(row)+',').join('\n')}\n], dtype=torch.${dtype})`;
    const gather=c.ranks===1?'scores = local_scores':`# Select over the full EP group before any activation dispatch.
parts = [torch.empty_like(local_scores) for _ in range(EP)]
dist.all_gather(parts, local_scores)
scores = torch.cat(parts)`;
    const selection=replay?`# Replay the preset or edited picks directly, [expert, capacity].
token_ids = ${tensor(picks.map(row=>row.map(a=>a.t)),'long')}
gates = ${tensor(picks.map(row=>row.map(a=>a.w)),'float32')}`:
      `# Seeded example logits, [token, expert]. Normalize across experts.
logits = ${tensor(choiceLogits(c,c.seed),'float64')}
local_scores = logits.view(EP, N, EXPERTS)[rank].softmax(dim=-1)
${gather}
# Each expert picks tokens independently. Preserve their original scores.
gates, token_ids = scores.T.topk(CAPACITY, dim=1)
gates = gates.round(decimals=6).float()`;

    return `${selection}

# Transpose picks into a token-major lookup. -1 marks an unselected pair.
ids = torch.full((EP * N, EXPERTS), -1, dtype=torch.long)
weights = torch.zeros(EP * N, EXPERTS)
experts = torch.arange(EXPERTS)[:, None].expand_as(token_ids)
ids[token_ids, experts] = experts
weights[token_ids, experts] = gates
assert torch.all((ids >= 0).sum(0) == CAPACITY)
EXPERT_IDS = ids.view(1, EP, N, EXPERTS)
WEIGHTS = weights.view(1, EP, N, EXPERTS)`;
  }


  // A rank starts with full tokens. After the first transpose it owns
  // complete heads, including every expert and every token for those heads.
  function headParallel(add,local,target) {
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
dist.all_to_all_single(received, parts)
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
dist.all_to_all_single(returned, outgoing)`);
    }
    add('reconstruct','Concat + projection',`# Join heads in their original order on the source rank.
joined = returned.transpose(0, 1).reshape(N, WIDTH)
${target} = joined @ w_out`);
    add(null,null,`# Verify the returned heads against direct, per-token local evaluation.
ref = torch.zeros_like(projected, dtype=torch.float32)
for t in range(N):
    for h in range(HEADS):
        for j, e in enumerate(EXPERT_IDS[h, rank, t].tolist()):
            y = expert(projected[t:t + 1, h], e, h)[0]
            ref[t, h] += WEIGHTS[h, rank, t, j] * y.float()
torch.testing.assert_close(joined, ref.to(DTYPE).reshape(N, WIDTH), rtol=0.01, atol=0.002)`);
  }

  // A stage is written once. The inspector, clipboard and exported file all
  // use the same source, including the route snapshot and all active heads.
  function program(c,headRoutes) {
    const {ranks,experts,k,type}=c;
    const local=ranks===1;
    const multiLatent=type==='multi-latent';
    const choice=type==='expert-choice';
    const shared=c.shared===1;
    const deep=!multiLatent && !local && c.backend==='deepep';
    const facet=!multiLatent && !local && c.backend==='facet';
    const numHeads=headCount(c);
    if (multiLatent) headsPerRank(c);
    const heads=headRoutes.slice(0,numHeads);
    if (heads.length!==numHeads) throw new Error("Missing head routes.");
    const parallel=multiLatent?'HEAD_PARALLEL':'EP';
    const filename='moe_forward.py';
    const command=local?`python ${filename}`:
      `torchrun --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=${ranks} ${filename}`;
    const blocks=[], stages=new Map();
    function add(id,title,source,indented=false) {
      if (id) stages.set(id,{title,source});
      const body=id ? `# ${title}\n${source}` : source;
      blocks.push(indented ? body.replace(/^(?=.)/gm,'    ') : body);
    }
    const stage=(id,title,source)=>add(id,title,source,true);
    // All-to-All and DeepEP round expert rows before the return path.
    const bf16Combine=!local && !facet && !multiLatent;
    const mode = multiLatent?'Head Parallel':local?'Local only':deep?'DeepEP expanded layout in PyTorch (no DeepEP kernels)':
      facet?'AllGather / ReduceScatter':'All-to-All';
    add(null,null,`# MoE Scope | ${choice?'Expert Choice MoE | ':''}${mode} | CPU | BF16 | Forward only
# ${command}
import torch
import torch.nn.functional as F${local?'':'\nimport torch.distributed as dist'}

${parallel}, EXPERTS, N, ${choice?'CAPACITY':'K'} = ${ranks}, ${experts}, ${c.tokens/ranks}, ${k}  # N tokens per rank
${multiLatent?`WIDTH = 16  # Small example model width
HEADS = ${numHeads}
HEAD_DIM = WIDTH // HEADS
LOCAL_HEADS = HEADS // HEAD_PARALLEL`:`LOCAL = EXPERTS // EP
WIDTH = 16  # Small example model width`}
DTYPE = torch.bfloat16
torch.set_num_threads(1)
${local?'rank = 0':`dist.init_process_group("gloo")
rank = dist.get_rank()
if dist.get_world_size() != ${parallel}:
    raise RuntimeError(f"Launch with {${parallel}} processes")`}`);
    if (choice) add('router','Expert Choice router',choiceRouter(c,heads[0]));
    else add('router','Router',`# [head, source rank, token, Top-k slot], copied from the editor
${table('EXPERT_IDS',heads,c,'e','long')}
${table('WEIGHTS',heads,c,'w','float32')}
# Each token's weights already sum to one.
torch.testing.assert_close(WEIGHTS.sum(-1), torch.ones_like(WEIGHTS[..., 0]))`);

    const expert=`def expert(rows, e${multiLatent?', head=0':''}):
    # Recreate the same small SwiGLU weights for each ${multiLatent?'(head, expert) pair':'global expert ID'}.
    seed = 100 + e${multiLatent?' + head * EXPERTS':''}
    gen = torch.Generator().manual_seed(seed)
    d = rows.size(1)
    w1 = (torch.randn(d, 4 * d, generator=gen) / d**0.5).to(DTYPE)
    w2 = (torch.randn(2 * d, d, generator=gen) / (2 * d)**0.5).to(DTYPE)
    gate, up = (rows @ w1).chunk(2, dim=-1)
    return (F.silu(gate) * up) @ w2`;
    add(null,null,expert);
    add(null,null,multiLatent?`def moe(x, head):
    # All tokens for one head. Every expert of this head is local.`:`def moe(x, ids, weights):
    # x [N, D], ids and weights [N, ${choice?'EXPERTS':'K'}]
    D = x.size(1)`);
    const choiceOrder=`# Flatten only selected pairs. A token can appear zero or more times.
tokens, flat_ids = torch.where(ids >= 0)
order = flat_ids.argsort(stable=True)`;
    if (local || multiLatent) {
      const router=multiLatent?`# Match the editor's Top-k outputs to the received source-major rows.
ids = EXPERT_IDS[head].reshape(HEAD_PARALLEL * N, K)
weights = WEIGHTS[head].reshape(HEAD_PARALLEL * N, K)
`:'';
      stage('reorder','Reorder',choice?`${choiceOrder}
batch = x[tokens[order]]
row_weights = weights[tokens, flat_ids][order]
counts = torch.bincount(flat_ids, minlength=EXPERTS)`:`${router}# Sorted slots point straight to the input tokens.
order = ids.flatten().argsort(stable=True)
batch = x[order // K]
row_weights = weights.flatten()[order]
counts = torch.bincount(ids.flatten(), minlength=EXPERTS)`);
    } else if (facet || deep) {
      const group=`row, slot = torch.where(all_ids // LOCAL == rank)
local_e = all_ids[row, slot] % LOCAL
perm = local_e.argsort(stable=True)
row, slot = row[perm], slot[perm]
batch = all_x[row]
row_weights = all_w[row, slot]
counts = torch.bincount(local_e, minlength=LOCAL)`;
      if (facet) {
        stage('gather','Dispatch / AllGather',`def gather(t):
    parts = [torch.empty_like(t) for _ in range(EP)]
    dist.all_gather(parts, t)
    return torch.cat(parts)

all_x, all_ids, all_w = gather(x), gather(ids), gather(weights)`);
        stage('expand','Dispatch / Local routing',group);
      } else {
        stage('dispatch','DeepEP dispatch · PyTorch reference',`# One activation per (destination rank, token), even with several hits.
${choice?`selected, selected_ids = torch.where(ids >= 0)
pairs = ((selected_ids // LOCAL) * N + selected).unique(sorted=True)`:
'pairs = ((ids // LOCAL) * N + torch.arange(N)[:, None]).unique(sorted=True)'}
tokens = pairs % N
sizes = torch.bincount(pairs // N, minlength=EP)
incoming = torch.empty_like(sizes)
dist.all_to_all_single(incoming, sizes)
send, recv = sizes.tolist(), incoming.tolist()

def exchange(t, src_sizes, dst_sizes):
    out = t.new_empty((sum(dst_sizes), t.size(1)))
    dist.all_to_all_single(out, t.contiguous(), output_split_sizes=dst_sizes,
                           input_split_sizes=src_sizes)
    return out

# Route metadata travels separately in this reference implementation.
all_x = exchange(x[tokens], send, recv)
all_ids = exchange(ids[tokens], send, recv)
all_w = exchange(weights[tokens], send, recv)
${group}`);
      }
    } else {
      const order=choice?`${choiceOrder}
send_x = x[tokens[order]]
send_w = weights[tokens, flat_ids][order]`:`# A flat slot i belongs to token i // K. Each destination owns LOCAL experts.
flat_ids = ids.flatten()
order = flat_ids.argsort(stable=True)
send_x = x[order // K]
send_w = weights.flatten()[order]`;
      stage('reorder','Dispatch / Reorder',`${order}
send_counts = torch.bincount(flat_ids, minlength=EXPERTS).view(EP, LOCAL)`);
      stage('send-split','Dispatch / All-to-All',`# Exchange expert counts first. Rows of recv_counts are source ranks.
recv_counts = torch.empty_like(send_counts)
dist.all_to_all_single(recv_counts, send_counts)
send = send_counts.sum(1).tolist()
recv = recv_counts.sum(1).tolist()

# Exchange BF16 rows and FP32 routing weights with identical splits.
recv_x = x.new_empty((sum(recv), D))
recv_w = weights.new_empty(sum(recv))
dist.all_to_all_single(recv_x, send_x, output_split_sizes=recv,
                       input_split_sizes=send)
dist.all_to_all_single(recv_w, send_w, output_split_sizes=recv,
                       input_split_sizes=send)`);
      stage('permute','Dispatch / Permute',`# Rebuild local expert IDs from the source-major counts.
recv_ids = torch.arange(LOCAL).repeat(EP).repeat_interleave(recv_counts.flatten())
perm = recv_ids.argsort(stable=True)
batch = recv_x[perm]
row_weights = recv_w[perm]
counts = recv_counts.sum(0)`);
    }

    stage('experts','Experts',`parts = batch.split(counts.tolist())
expert_y = torch.cat([
    expert(rows, ${multiLatent?'i, head':'rank * LOCAL + i'})
    for i, rows in enumerate(parts)
])
# Apply each routing weight once ${multiLatent?'on the head rank, before restoring token order.':'on the expert rank, before combine.'}
weighted = (expert_y.float() * row_weights[:, None])${bf16Combine?'.to(DTYPE)':''}`);

    if (deep) {
      stage('combine','DeepEP combine · PyTorch reference',`# The expert rows are already weighted. Send one partial sum per token.
partial = torch.zeros_like(all_x, dtype=torch.float32)
partial.index_add_(0, row, weighted.float())
returned = exchange(partial.to(DTYPE), recv, send)
out = torch.zeros(N, D)
out.index_add_(0, tokens, returned.float())
return out.to(DTYPE)`);
    } else if (facet) {
      stage('reduce','Combine / Local sum',`# Sum the weighted expert rows. Unrouted tokens contribute zero.
partial = torch.zeros(EP * N, D)
partial.index_add_(0, row, weighted)`);
      stage('scatter','Combine / ReduceScatter',`out = torch.empty(N, D)
if hasattr(dist, "reduce_scatter_single"):
    dist.reduce_scatter_single(out, partial)
else:
    dist.reduce_scatter_tensor(out, partial)
return out.to(DTYPE)`);
    } else if (!local && !multiLatent) {
      stage('unpermute','Combine / Unpermute',`# Return the weighted rows to source-rank order.
send_y = weighted[perm.argsort()]`);
      stage('return-split','Combine / All-to-All',`# Swap send and receive sizes to return results to the token owners.
returned = x.new_empty((sum(send), D))
dist.all_to_all_single(returned, send_y, output_split_sizes=send,
                       input_split_sizes=recv)`);
    }
    // Explicitly undo the same initial expert sort for all Reorder paths.
    // Only distributed All-to-All needs to receive the weighted rows first.
    if (!deep && !facet) {
      const remote=!local && !multiLatent;
      const prefix=remote?'Combine / ':'';
      const undo=`${remote?'returned':'weighted'}[order.argsort()]`;
      if (choice) {
        stage('restore',prefix+'Un-reorder',`# Restore the original order of selected (token, expert) pairs.
restored = ${undo}`);
        stage('sum',prefix+'Sum',`# Accumulate variable numbers of contributions. Unselected rows stay zero.
out = torch.zeros_like(x, dtype=torch.float32)
out.index_add_(0, tokens, restored.float())
return out.to(DTYPE)`);
      } else {
        const shape=multiLatent?'HEAD_PARALLEL * N, K, HEAD_DIM':'N, K, D';
        stage('restore',prefix+'Un-reorder',`# Undo the initial expert sort to recover [token, Top-k slot, feature].
restored = ${undo}.view(${shape})`);
        stage('sum',prefix+'Sum',`# The expert outputs are already weighted. Sum the Top-k slots in FP32.
return restored.float().sum(dim=1).to(DTYPE)`);
      }
    }
    if (!multiLatent) {
      add(null,null,`def checked_forward(x):
    ids = EXPERT_IDS[0, rank]
    weights = WEIGHTS[0, rank]
    y = moe(x, ids, weights)

    # Direct reference: evaluate each selected expert without any permutations.
    ref = torch.zeros_like(x, dtype=torch.float32)
    for t in range(N):
        for j, e in enumerate(ids[t].tolist()):
${choice?'            if e < 0:\n                continue\n':''}            value = expert(x[t:t + 1], e)[0]
            contribution = weights[t, j] * value.float()
            ref[t] += contribution${bf16Combine?'.to(DTYPE).float()  # BF16 combine input':''}
    ${deep?'# DeepEP also rounds each rank-local partial sum to BF16.\n    ':''}torch.testing.assert_close(y, ref.to(DTYPE), rtol=${deep?'0.02, atol=0.02':'0.01, atol=0.002'})
    return y`);
    }
    add(null,null,`torch.manual_seed(7)
inputs = torch.randn(${parallel}, N, WIDTH).to(DTYPE)[rank]`);
    const target=shared?'routed':'output';
    if (shared) {
      add('shared','Shared expert',`# Use the same weights on every rank, after all routed expert IDs.
# Process each original token once, at full model width.
shared_id = ${multiLatent?'HEADS * EXPERTS':'EXPERTS'}
shared_out = expert(inputs, shared_id)`);
    }
    if (multiLatent) {
      headParallel(add,local,target);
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
ref_shared = torch.cat([expert(inputs[t:t + 1], shared_id) for t in range(N)])
ref_output = (routed.float() + ref_shared.float()).to(DTYPE)
torch.testing.assert_close(output, ref_output, rtol=0.01, atol=0.002)`);
    }
    add(null,null,`assert output.shape == inputs.shape and torch.isfinite(output).all()
print(f"R{rank} | {N} tokens | ${choice?'Capacity {CAPACITY}':'Top-{K}'} | reference passed | y[0, :4] = {output[0, :4].tolist()}")${local?'':'\ndist.destroy_process_group()'}`);

    // Show the helper with each excerpt, but define it only once in the script.
    for (const id of ['experts','shared']) {
      if (stages.has(id)) stages.get(id).source+=`\n\n# Helper defined above moe() in the full script\n${expert}`;
    }
    function group(id,title,children) {
      const source=children.map(key=>{
        const step=stages.get(key);
        return `# ${step.title}\n${step.source}`;
      }).join('\n\n');
      stages.set(id,{title,source});
    }
    if (!multiLatent && !local && !deep) {
      group('dispatch','Dispatch',facet?['gather','expand']:['reorder','send-split','permute']);
      group('combine','Combine',facet?['reduce','scatter']:['unpermute','return-split','restore','sum']);
    }
    return {command,filename,weightStage:'experts',stages,source:blocks.join('\n\n')+'\n'};
  }

  return {splitsForRank,program};
})();

if (typeof module !== 'undefined' && module.exports) module.exports=MoeExchange;
