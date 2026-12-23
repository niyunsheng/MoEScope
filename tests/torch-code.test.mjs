import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import exchange from '../exchange.js';
import model from '../model.js';

const base={type:'standard',ranks:2,tokens:8,experts:8,k:2,backend:'a2a'};
const build=c=>exchange.program(c,Array.from({length:model.headCount(c)},(_,h)=>model.routesFor(c,'random',42,h)));

test('the runnable example is the script exported for seed 42',()=>{
  const file=readFileSync(new URL('../examples/moe_forward.py',import.meta.url),'utf8');
  const {source,command,stages}=build(base);
  assert.equal(source,file);
  assert.match(command,/--nproc-per-node=2 moe_forward.py/);
  assert.match(stages.get('send-split').source,/input_split_sizes=send/);
  assert.match(stages.get('return-split').source,/output_split_sizes=return_recv,\s+input_split_sizes=return_send/);
});

test('split counts follow EP group order and retain zero-length peers',()=>{
  const matrix=[[2,0,3,0],[0,2,0,3],[0,0,4,0],[0,0,0,4]];
  const c={...base,tp:2};
  assert.deepEqual(exchange.splitsForRank(matrix,1,model.routePeers(c,1)),{send:[2,3],receive:[2,0]});
  assert.deepEqual(exchange.splitsForRank(matrix,2,model.routePeers(c,0)),{send:[0,4],receive:[3,4]});
});

test('All-to-All, local and head parallel gather batches and reduce-scatter them before weighting',()=>{
  assert.equal(build({...base,tp:1}).source,build(base).source);
  for (const stage of ['tp-gather','tp-scatter']) assert.equal(build(base).stages.has(stage),false);
  for (const tp of [2,4]) for (const backend of ['local','a2a','hp']) {
    const ranks=backend==='local'?1:2;
    const type=backend==='hp'?'multi-latent':'standard';
    const {source,command,stages}=build({...base,type,backend,ranks,tp,shared:1,tokens:4*ranks*tp});
    assert.ok(command.includes(`--nproc-per-node=${ranks*tp} `));
    assert.ok(source.includes(`= ${ranks}, 8, 4, 2  # N tokens per rank`));
    assert.match(source,/global_rank = dist\.get_rank\(\)/);
    assert.match(source,/rank, tp_rank = divmod\(global_rank, TP\)/);
    assert.ok(source.includes(`R{global_rank} · ${backend==='hp'?'HP':'EP'} {rank} · TP {tp_rank}`));
    assert.match(source,/inputs = torch\.randn\(WORLD, N, WIDTH\)\.to\(DTYPE\)\[global_rank\]/);
    assert.doesNotMatch(source,/all_reduce|AllReduce/);
    const gather=stages.get('tp-gather').source;
    assert.match(gather,/tp_counts = tp_gather\(counts\)/);
    assert.match(gather,/stride = max\(1, int\(sizes\.max\(\)\)\)/);
    assert.match(gather,/tp_gather\(padded\)[\s\S]+batch = gathered\[positions\]/);
    assert.match(gather,/dist\.all_gather\(pieces, rows, group=tp_group\)/);
    const experts=stages.get('experts').source;
    assert.match(experts,/w_gate\.chunk\(TP, dim=1\)\[shard\]/);
    assert.match(experts,/w_up\.chunk\(TP, dim=1\)\[shard\]/);
    assert.match(experts,/w2\.chunk\(TP, dim=0\)\[shard\]/);
    assert.doesNotMatch(experts,/row_weights/);
    const reduce=stages.get('tp-scatter').source;
    assert.match(reduce,/partials\[positions\] = expert_y[\s\S]+tp_scatter\(partials\)\[:row_weights\.numel\(\)\][\s\S]+weighted = /);
    assert.match(reduce,/dist\.reduce_scatter_tensor\(local, partials, group=tp_group\)/);
    assert.match(stages.get('shared').source,/tp_gather\(inputs\)[\s\S]+expert\(shared_x, shared_id, shard=tp_rank\)[\s\S]+tp_scatter\(shared_partial\)/);
    assert.match(source,/batch = [^\n]+\n[\s\S]+# TP AllGather[\s\S]+# Expert shards[\s\S]+# TP ReduceScatter[\s\S]+weighted = [\s\S]+return /);
    if (backend==='a2a') {
      assert.match(source,/all_to_all_single\(recv_x[\s\S]+# TP AllGather[\s\S]+# TP ReduceScatter[\s\S]+all_to_all_single\(returned/);
    }
    if (ranks===1) {
      assert.match(source,/tp_group = dist\.group\.WORLD/);
      assert.doesNotMatch(source,/route_group/);
    } else {
      assert.match(source,/peers = \[r \* TP \+ shard for shard in range\(TP\)\]/);
      assert.match(source,/group=route_group/);
      assert.match(source,/group=tp_group/);
    }
  }
});

test('joint dispatchers send to all expert shards and combine within EP × TP',()=>{
  for (const backend of ['allgather','deepep']) for (const ranks of [1,2]) for (const tp of [2,4])
  for (const type of ['standard','latent','expert-choice']) {
    const c={...base,backend,ranks,tp,type,tokens:4*ranks*tp};
    const {source,stages}=build(c);
    assert.doesNotMatch(source,/route_group|tp_group|dist\.new_group|tp_gather|tp_scatter/);
    assert.equal(stages.has('tp-gather'),false);
    assert.equal(stages.has('tp-scatter'),false);
    const dispatch=stages.get('dispatch').source;
    const combine=stages.get('combine').source;
    assert.match(dispatch,/all_ids \/\/ LOCAL == rank/);
    assert.match(stages.get('experts').source,/shard=tp_rank[\s\S]+weighted = \(expert_y\.float\(\) \* row_weights/);
    if (backend==='allgather') {
      assert.match(dispatch,/range\(WORLD\)[\s\S]+all_gather\(parts, t, group=dist\.group\.WORLD\)/);
      assert.match(combine,/torch\.zeros\(WORLD \* N, D\)[\s\S]+reduce_scatter_tensor\(out, partial, group=dist\.group\.WORLD\)/);
      assert.doesNotMatch(source,/all_to_all/);
    } else {
      assert.match(dispatch,/ep_dest\[:, None\] \* TP \+ torch\.arange\(TP\)/);
      assert.match(dispatch,/destinations \* N \+ selected\[:, None\]\)\.unique\(sorted=True\)/);
      assert.match(dispatch,/minlength=WORLD[\s\S]+input_split_sizes=src_sizes, group=dist\.group\.WORLD/);
      assert.match(combine,/exchange\(partial, recv, send\)[\s\S]+index_add_\(0, tokens, returned/);
      assert.doesNotMatch(dispatch+combine,/all_gather|reduce_scatter/);
    }
    const shared=build({...c,shared:1});
    assert.match(shared.stages.get('shared').source,/tp_gather\(inputs\)[\s\S]+tp_scatter\(shared_partial\)/);
    for (const id of ['dispatch','experts','combine']) assert.deepEqual(shared.stages.get(id),stages.get(id));
  }
});

test('TP/SP uses distinct token owners and gathers Expert Choice scores globally',()=>{
  const c={...base,tp:2,tokens:16};
  const {source,stages}=build(c);
  const router=stages.get('router').source;
  const routes=model.routesFor(c,'random',42);
  for (let rank=0;rank<4;rank++) {
    const ids=routes.slice(rank*4,rank*4+4).map(row=>row.map(slot=>slot.e));
    assert.ok(router.includes(`${JSON.stringify(ids)},  # R${rank}\n`));
  }
  assert.match(source,/ids = EXPERT_IDS\[0, global_rank\]/);
  assert.match(source,/weights = WEIGHTS\[0, global_rank\]/);
  const choice=build({...c,type:'expert-choice'}).stages.get('router').source;
  assert.match(choice,/logits\.view\(WORLD, N, EXPERTS\)\[global_rank\]/);
  assert.match(choice,/dist\.all_gather\(parts, local_scores, group=dist\.group\.WORLD\)/);
  assert.match(choice,/EXPERT_IDS = ids\.view\(1, WORLD, N, EXPERTS\)/);
  const hp=build({...c,type:'multi-latent',backend:'hp',heads:4});
  assert.match(hp.source,/EXPERT_IDS\[h, global_rank, t\]/);
  for (const key of ['EXPERT_IDS','WEIGHTS']) {
    assert.ok(hp.stages.get('permute').source.includes(`${key}[head, tp_rank::TP].reshape(HEAD_PARALLEL * N, K)`));
  }
});

test('All-to-All keeps routing weights aligned and uses the same expert code as DeepEP',()=>{
  const {stages}=build(base);
  const deep=build({...base,backend:'deepep'});
  assert.match(stages.get('reorder').source,/send_w = weights\.flatten\(\)\[order\]/);
  assert.match(stages.get('send-split').source,/all_to_all_single\(recv_w, send_w, output_split_sizes=recv,\s+input_split_sizes=send\)/);
  assert.match(stages.get('permute').source,/row_weights = recv_w\[perm\]/);
  assert.equal(stages.get('experts').source,deep.stages.get('experts').source);
  assert.match(stages.get('experts').source,/expert_y\.float\(\) \* row_weights\[:, None\]/);
  assert.match(stages.get('send-split').source,/all_to_all_single\(recv_tokens, send_tokens/);
  const localSum=stages.get('local-sum').source;
  assert.match(localSum,/row_keys = \(owners \* N \+ recv_tokens\)\[perm\]/);
  assert.match(localSum,/return_keys, group = row_keys\.unique\(sorted=True, return_inverse=True\)/);
  assert.match(localSum,/return_send = torch\.bincount\(return_keys \/\/ N, minlength=EP\)/);
  assert.match(localSum,/return_recv = torch\.bincount\(expected_keys \/\/ N, minlength=EP\)/);
  assert.match(localSum,/partial\.index_add_\(0, group, weighted\.float\(\)\)/);
  assert.match(stages.get('unpermute-sum').source,/out\.index_add_\(0, expected_keys % N, returned\.float\(\)\)/);
  assert.doesNotMatch(stages.get('combine').source,/\bweights\[|row_weights|weighted =/);
});

test('both heads use their own live expert IDs and normalized weights',()=>{
  const c={...base,type:'multi-latent',backend:'hp'};
  const heads=[42,17].map(seed=>model.routesFor(c,'random',seed));
  heads[1][0]=[{e:7,w:3},{e:2,w:1}];
  heads[1]=model.validateRoutes(heads[1],c);
  const {source,stages}=exchange.program(c,heads);
  assert.ok(source.includes(stages.get('router').source));
  assert.match(source,/# Head 1\s+\[\[7,2\]/);
  assert.match(source,/# Head 1\s+\[\[0.75,0.25\]/);
  assert.match(source,/head = rank \* LOCAL_HEADS \+ i/);
  assert.match(stages.get('permute').source,/ids = EXPERT_IDS\[head\]\.reshape\(HEAD_PARALLEL \* N, K\)/);
  assert.match(stages.get('permute').source,/weights = WEIGHTS\[head\]\.reshape\(HEAD_PARALLEL \* N, K\)/);
  assert.match(stages.get('project').source,/\.view\(N, HEADS, HEAD_DIM\)/);
  assert.match(stages.get('experts').source,/seed = 100 \+ e \+ head \* EXPERTS/);
});

test('Head Parallel exports every head in source order and keeps one collective per direction',()=>{
  for (const heads of [2,4,8]) for (const ranks of [1,2,4,8].filter(n=>n<=heads)) {
    const c={...base,type:'multi-latent',backend:'hp',heads,ranks,tokens:4*ranks};
    const {source,stages,command}=build(c);
    assert.ok(source.includes(`HEADS = ${heads}\n`));
    assert.ok(source.includes(`HEAD_PARALLEL, EXPERTS, N, K = ${ranks}, 8, 4, 2`));
    assert.equal(stages.get('router').source.match(/# Head \d+/g).length,2*heads);
    const permute=stages.get('permute');
    assert.equal(permute.title,'Gather by expert');
    assert.match(permute.source,/order = ids\.flatten\(\)\.argsort\(stable=True\)/);
    assert.match(permute.source,/batch = x\[order \/\/ K\]/);
    assert.match(permute.source,/row_weights = weights\.flatten\(\)\[order\]/);
    assert.match(source,/LOCAL_HEADS = HEADS \/\/ HEAD_PARALLEL/);
    assert.match(source,/head = rank \* LOCAL_HEADS \+ i/);
    assert.doesNotMatch(source,/DeepEP|\bEP\b|\bHP\b/);
    assert.equal((source.match(/dist\.all_to_all_single/g)||[]).length,ranks>1?2:0);
    if (ranks>1) {
      assert.ok(command.includes(`--nproc-per-node=${ranks} `));
      assert.match(stages.get('head-send').source,/received\.view\(HEAD_PARALLEL, LOCAL_HEADS, N, HEAD_DIM\)/);
      assert.match(stages.get('head-return').source,/view\(LOCAL_HEADS, HEAD_PARALLEL, N, HEAD_DIM\)/);
    }
  }
  assert.throws(()=>build({...base,type:'multi-latent',heads:4,ranks:3}),/divides/);
});

test('every MoE type applies routing weights only in Experts across all backends',()=>{
  for(const type of ['standard','latent','multi-latent'])
  for(const ranks of [1,2])
  for(const backend of (type==='multi-latent'?['hp']:ranks===1?['local']:['a2a','deepep','allgather'])) {
    const c={...base,type,backend,ranks};
    const {stages,source,command}=build(c);
    const expected=['router','experts'];
    if (type!=='standard') expected.push('project','reconstruct');
    if (backend==='hp') {
      assert.doesNotMatch(source,/\bEP\b|DeepEP|input_split_sizes|recv_counts/);
    }
    if (ranks===1) {
      expected.push('permute','unpermute-sum');
      assert.equal(command,'python moe_forward.py');
      assert.doesNotMatch(source,/dist\.|all_to_all/);
    } else if (backend==='hp') {
      expected.push('permute','unpermute-sum','head-send','head-return');
      assert.equal(source.match(/dist\.all_to_all_single/g).length,2);
      assert.match(stages.get('head-send').source,/dist\.all_to_all_single\(received, parts\)/);
      assert.match(stages.get('head-return').source,/dist\.all_to_all_single\(returned, outgoing\)/);
      assert.match(stages.get('reconstruct').source,/returned\.transpose\(0, 1\)\.reshape\(N, WIDTH\)/);
    } else {
      expected.push('dispatch','combine');
      if (backend==='allgather') expected.push('gather','gather-metadata','permute','unpermute-sum','scatter');
      if (backend==='a2a') expected.push('reorder','send-split','permute','local-sum','return-split','unpermute-sum');
    }
    assert.deepEqual([...stages.keys()].sort(),expected.sort());
    assert.equal(source.match(/^ +weighted = /gm).length,1);
    assert.match(stages.get('experts').source,/weighted = \(expert_y\.float\(\) \* row_weights\[:, None\]\)/);
    for (const key of ['unpermute-sum','combine']) {
      if (stages.has(key)) assert.doesNotMatch(stages.get(key).source,/weighted =|row_weights|\bweights\[|expert_y/);
    }
    if (ranks===1 || backend==='hp') {
      assert.equal(stages.get('permute').title,'Gather by expert');
      assert.match(stages.get('permute').source,/row_weights = weights\.flatten\(\)\[order\]/);
      assert.doesNotMatch(source,/index_add_/);
      const output=stages.get('unpermute-sum');
      assert.equal(output.title,'Gather by token + Sum');
      assert.match(output.source,/# Restore route order\b[\s\S]+restored = weighted\[order\.argsort\(\)\]/);
      assert.match(output.source,backend==='hp'?/\.view\(HEAD_PARALLEL \* N, K, HEAD_DIM\)/:/\.view\(N, K, D\)/);
      assert.match(output.source,/# Sum by token\b[\s\S]+restored\.float\(\)\.sum\(dim=1\)/);
      assert.match(source,/restored = [^\n]+\n[\s\S]*return restored\.float\(\)\.sum\(dim=1\)/);
    }
    if (backend==='a2a') {
      assert.equal(stages.get('reorder').title,'Dispatch / Gather by expert (send)');
      assert.equal(stages.get('permute').title,'Dispatch / Gather by expert (receive)');
      assert.equal(stages.get('local-sum').title,'Gather by token + Sum');
      assert.equal(stages.get('unpermute-sum').title,'Gather by token + Sum');
    }
    if (backend==='allgather') {
      assert.equal(stages.get('permute').title,'Gather by expert');
      assert.equal(stages.get('gather').title,'AllGather');
      assert.equal(stages.get('scatter').title,'ReduceScatter');
      assert.match(stages.get('gather').source,/all_x = gather\(x\)/);
      assert.match(stages.get('gather-metadata').source,/all_ids = gather\(ids\)\s*#[^\n]*\nall_w = gather\(weights\)/);
      assert.match(stages.get('permute').source,/batch = all_x\[row\]/);
      assert.match(stages.get('experts').source,/parts = batch\.split\(counts\.tolist\(\)\)/);
      assert.doesNotMatch(stages.get('experts').source,/dist\.|\bgather\(/);
      assert.equal(stages.get('unpermute-sum').title,'Gather by token + Sum');
      assert.match(stages.get('unpermute-sum').source,/partial\.index_add_\(0, row, weighted\)/);
      const dispatch=stages.get('dispatch').source;
      assert.match(dispatch,/# AllGather\b[\s\S]+# Router \/ Routing metadata AllGather\b[\s\S]+# Gather by expert\b/);
      const combine=stages.get('combine').source;
      assert.match(combine,/# Gather by token \+ Sum\b[\s\S]+# ReduceScatter\b/);
    }
    assert.doesNotMatch(source,/undefined|NaN|^\s*\.\.\.\s*$/m);
  }
});

test('the shared expert runs once at full width outside routing and head parallelism',()=>{
  assert.match(build(base).source,/^# MoE Scope \| All-to-All \|/);
  for (const [type,mode] of [['standard','a2a'],['standard','deepep'],['latent','a2a'],['latent','deepep'],
    ['multi-latent','hp'],['standard','allgather']]) for (const ranks of [1,2]) {
    const hp=mode==='hp', backend=!hp && ranks===1?'local':mode;
    const c={...base,type,backend,ranks,heads:4};
    const plain=build(c);
    const {source,stages}=build({...c,shared:1});
    for (const id of ['router','experts','dispatch','combine','head-send','head-return']) {
      assert.deepEqual(stages.get(id),plain.stages.get(id));
    }
    const bank=stages.get('shared').source;
    assert.match(bank,hp?/shared_id = HEADS \* EXPERTS/:/shared_id = EXPERTS/);
    assert.equal(source.match(/^shared_out = expert\(inputs, shared_id\)$/gm).length,1);
    assert.doesNotMatch(bank,/row_weights|WEIGHTS|projected|dist\./);
    assert.match(stages.get('add').source,/output = \(routed\.float\(\) \+ shared_out\.float\(\)\)\.to\(DTYPE\)/);
    const routed=hp?'joined @ w_out':type==='latent'?'result @ w_out':'checked_forward(inputs)';
    assert.ok(source.includes('routed = '+routed));
    assert.ok(source.indexOf('routed = ')<source.indexOf('output = '));
    assert.equal(source.match(/def expert\(/g).length,1);
  }
});
