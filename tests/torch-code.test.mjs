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
  assert.match(stages.get('return-split').source,/input_split_sizes=recv/);
});

test('All-to-All keeps routing weights aligned and uses the same expert code as DeepEP',()=>{
  const {stages}=build(base);
  const deep=build({...base,backend:'deepep'});
  assert.match(stages.get('reorder').source,/send_w = weights\.flatten\(\)\[order\]/);
  assert.match(stages.get('send-split').source,/all_to_all_single\(recv_w, send_w, output_split_sizes=recv,\s+input_split_sizes=send\)/);
  assert.match(stages.get('permute').source,/row_weights = recv_w\[perm\]/);
  assert.equal(stages.get('experts').source,deep.stages.get('experts').source);
  assert.match(stages.get('experts').source,/expert_y\.float\(\) \* row_weights\[:, None\]/);
  assert.match(stages.get('unpermute').source,/send_y = weighted\[perm\.argsort\(\)\]/);
  assert.match(stages.get('restore').source,/restored = returned\[order\.argsort\(\)\]/);
  assert.match(stages.get('sum').source,/restored\.float\(\)\.sum\(dim=1\)/);
  assert.doesNotMatch(stages.get('combine').source,/\*|\bweights\[|row_weights|weighted =/);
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
  assert.match(stages.get('reorder').source,/ids = EXPERT_IDS\[head\]\.reshape\(HEAD_PARALLEL \* N, K\)/);
  assert.match(stages.get('reorder').source,/weights = WEIGHTS\[head\]\.reshape\(HEAD_PARALLEL \* N, K\)/);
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
    const reorder=stages.get('reorder');
    assert.equal(reorder.title,'Reorder');
    assert.match(reorder.source,/order = ids\.flatten\(\)\.argsort\(stable=True\)/);
    assert.match(reorder.source,/batch = x\[order \/\/ K\]/);
    assert.match(reorder.source,/row_weights = weights\.flatten\(\)\[order\]/);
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
  for(const type of ['standard','latent','multi-latent','facet'])
  for(const ranks of [1,2])
  for(const backend of (type==='multi-latent'?['hp']:ranks===1?['local']:type==='facet'?['facet']:['a2a','deepep'])) {
    const c={...base,type,backend,ranks};
    const {stages,source,command,weightStage}=build(c);
    const expected=['router','experts'];
    if (type!=='standard' && type!=='facet') expected.push('project','reconstruct');
    if (backend==='hp') {
      assert.doesNotMatch(source,/\bEP\b|DeepEP|input_split_sizes|recv_counts/);
    }
    if (ranks===1) {
      expected.push('reorder','restore','sum');
      assert.equal(command,'python moe_forward.py');
      assert.doesNotMatch(source,/dist\.|all_to_all|permute/i);
    } else if (backend==='hp') {
      expected.push('reorder','restore','sum','head-send','head-return');
      assert.equal(source.match(/dist\.all_to_all_single/g).length,2);
      assert.match(stages.get('head-send').source,/dist\.all_to_all_single\(received, parts\)/);
      assert.match(stages.get('head-return').source,/dist\.all_to_all_single\(returned, outgoing\)/);
      assert.match(stages.get('reconstruct').source,/returned\.transpose\(0, 1\)\.reshape\(N, WIDTH\)/);
    } else {
      expected.push('dispatch','combine');
      if (backend==='facet') expected.push('gather','expand','reduce','scatter');
      if (backend==='a2a') expected.push('reorder','send-split','permute','unpermute','return-split','restore','sum');
    }
    assert.deepEqual([...stages.keys()].sort(),expected.sort());
    assert.equal(weightStage,'experts');
    assert.equal(source.match(/^ +weighted = /gm).length,1);
    assert.match(stages.get('experts').source,/weighted = \(expert_y\.float\(\) \* row_weights\[:, None\]\)/);
    for (const key of ['sum','reduce','combine']) {
      if (stages.has(key)) assert.doesNotMatch(stages.get(key).source,/weighted =|row_weights|\bweights\[|expert_y/);
    }
    if (ranks===1 || backend==='hp') {
      assert.match(stages.get('reorder').source,/row_weights = weights\.flatten\(\)\[order\]/);
      assert.equal(stages.get('sum').title,'Sum');
      assert.equal(stages.get('restore').title,'Un-reorder');
      assert.match(stages.get('restore').source,/restored = weighted\[order\.argsort\(\)\]/);
      assert.doesNotMatch(source,/index_add_/);
    }
    if (stages.has('reorder')) {
      const restore=stages.get('restore');
      assert.match(restore.title,/Un-reorder$/);
      assert.match(restore.source,backend==='hp'?/\.view\(HEAD_PARALLEL \* N, K, HEAD_DIM\)/:/\.view\(N, K, D\)/);
      assert.match(stages.get('sum').source,/restored\.float\(\)\.sum\(dim=1\)/);
      assert.match(source,/restored = [^\n]+\n[\s\S]*return restored\.float\(\)\.sum\(dim=1\)/);
    }
    if (backend==='facet') {
      assert.match(stages.get('expand').source,/row_weights = all_w\[row, slot\]/);
      assert.match(stages.get('reduce').source,/partial\.index_add_\(0, row, weighted\)/);
    }
    assert.doesNotMatch(source,/undefined|NaN|^\s*\.\.\.\s*$/m);
  }
});

test('the shared expert runs once at full width outside routing and head parallelism',()=>{
  assert.match(build(base).source,/^# MoE Scope \| All-to-All \|/);
  for (const [type,mode] of [['standard','a2a'],['standard','deepep'],['latent','a2a'],['latent','deepep'],
    ['multi-latent','hp'],['facet','facet']]) for (const ranks of [1,2]) {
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
