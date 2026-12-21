import test from 'node:test';
import assert from 'node:assert/strict';
import model from '../model.js';
import share from '../share.js';

const local='http://127.0.0.1:5173/';
const standard={type:'standard',experts:12,ranks:3,tokens:12,tokensPerRank:4,k:2,backend:'deepep'};
const home={type:'standard',experts:8,ranks:2,tokens:8,tokensPerRank:4,k:2,backend:'a2a'};
const multi={...standard,type:'multi-latent',experts:4,heads:4,ranks:2,tokens:8,backend:'hp'};
const tablesFor=(c,preset,seed)=>Array.from({length:model.headCount(c)},(_,h)=>model.routesFor(c,preset,seed,h));

test('The home page uses seed 42 unless a link supplies a valid seed',()=>{
  assert.equal(share.read(local).seed,42);
  assert.equal(share.read(local+'?preset=hot&experts=12').seed,42);
  assert.equal(share.read(local+'?seed=0').seed,0);
  assert.equal(share.read(local+'?seed=71').seed,71);
});

test('Copy link keeps the current host and path, and drops previous link state',()=>{
  const state={c:standard,preset:'balanced',seed:0,weights:true,pinned:{edge:'d0-1'}};
  for(const root of [local,'https://example.org/MoEScope/']){
    const url=share.link(state,root+'?seed=44&unused=yes#routes=old');
    assert.equal(url,root+'?experts=12&ep=3&backend=deepep&preset=balanced&seed=0&weights=1&edge=d0-1');
    const saved=share.read(url);
    assert.equal(saved.seed,0);
    assert.equal(saved.ep,3);
    assert.equal(saved.backend,'deepep');
    assert.equal(saved.weights,true);
    assert.deepEqual(saved.trace,state.pinned);
    assert.deepEqual(tablesFor(standard,saved.preset,saved.seed),tablesFor(standard,state.preset,state.seed));
  }
});

test('Only changed values appear in the URL, including model-specific defaults',()=>{
  const link=(c,extra={})=>share.link({c,seed:42,preset:'random',head:0,...extra},local+'?old=1#stale');
  assert.equal(link(home),local);
  assert.equal(link({...home,experts:12}),local+'?experts=12');
  assert.equal(link({...home,type:'latent'}),local+'?type=latent');
  const choice={...home,type:'expert-choice'};
  assert.equal(link(choice),local+'?type=expert-choice');
  assert.equal(share.read(link(choice)).k,2);
  assert.equal(share.read(link({...choice,k:1})).k,1);
  assert.equal(link({...home,backend:'allgather'}),local+'?backend=allgather');
  assert.equal(link({...home,type:'latent',backend:'allgather'}),local+'?type=latent&backend=allgather');
  assert.equal(link({...home,ranks:1,backend:'local'}),local+'?ep=1');
  assert.equal(link({...multi,heads:2}),local+'?type=multi-latent');
  assert.equal(link(multi,{head:2}),local+'?type=multi-latent&heads=4&head=2');
  assert.equal(link({...multi,experts:2,ranks:4}),local+'?type=multi-latent&experts=2&heads=4&hp=4');
  assert.equal(link({...home,tokensPerRank:3,k:1},{seed:0}),local+'?tokens=3&topk=1&seed=0');
});

test('Undoing every custom row restores the base preset without a routing fragment',()=>{
  for(const basePreset of ['random','balanced']){
    const tables=tablesFor(home,basePreset,42);
    const url=share.link({c:home,preset:'custom',basePreset,seed:42,head:0,tables},local+'?preset=custom#routes=old');
    assert.equal(url,basePreset==='random'?local:local+'?preset=balanced');
    assert.equal(share.read(url).preset,basePreset);
  }
});

test('Stage links keep the selected operation distinct from an unpinned code panel',()=>{
  const state={c:home,preset:'random',seed:42,panel:{stage:'unpermute-sum',view:'stage'}};
  const pinned=share.link({...state,pinned:{operation:'unpermute-sum'}},local);
  assert.equal(pinned,local+'?code=unpermute-sum');
  assert.deepEqual(share.read(pinned).trace,{operation:'unpermute-sum'});
  const panelOnly=share.read(share.link(state,local));
  assert.equal(panelOnly.trace,null);
  assert.equal(panelOnly.code,'unpermute-sum');
  const allgather=share.read(local+'?backend=allgather&code=experts');
  assert.equal(allgather.type,'standard');
  assert.equal(allgather.backend,'allgather');
  assert.equal(allgather.code,'experts');
  assert.deepEqual(allgather.trace,{operation:'experts'});
});

test('Custom links store only changed rows and replay edits on multiple heads',()=>{
  const c=multi, seed=4294967295, tables=tablesFor(c,'hot',seed);
  tables[0][3][0].e=3;
  const draft=tables[2].slice();
  draft[1]=[{e:2,w:3},{e:1,w:1}];
  tables[2]=model.validateRoutes(draft,c);
  const url=share.link({c,seed,preset:'custom',basePreset:'hot',tables,head:2,draft,
    pinned:{t:1,h:3},panel:{stage:'unpermute-sum',view:'full'}},local);
  const saved=share.read(url);
  assert.equal(saved.head,2);
  assert.equal(saved.hp,2);
  assert.equal(saved.heads,4);
  assert.equal(saved.code,'unpermute-sum');
  assert.equal(saved.view,'full');
  assert.deepEqual(saved.trace,{t:1,h:3});
  assert.equal(saved.edits.split('~').length,2);
  const restored=share.applyEdits(c,tablesFor(c,saved.preset,saved.seed),saved.head,saved.edits);
  assert.deepEqual(restored.tables,tables);
  assert.deepEqual(restored.draft,draft);
});

test('Invalid custom rows are rejected without changing any head',()=>{
  const tables=tablesFor(multi,'hot',3);
  for(const bad of ['1,0,0,1,0,1','2,0,0,0,1,0','0,2,1,1,2,2','0,8,0,1,1,1','4,1,0,1,1,1','0,0,0,1,1,1e999','bad']){
    assert.throws(()=>share.applyEdits(multi,tables,0,'#routes=0,2,0,3,2,1~'+bad));
  }
  assert.deepEqual(tables,tablesFor(multi,'hot',3));
});

test('Only valid model dimensions, head numbers and traces are accepted',()=>{
  const saved=share.read(local+'?type=multi-latent&heads=4&hp=3&head=9&experts=2&topk=4&tokens=0&token=100&seed=4294967296');
  assert.deepEqual([saved.hp,saved.head,saved.k,saved.tokensPerRank,saved.trace,saved.seed],[2,0,2,4,null,model.defaultSeed]);
  assert.equal(share.read(local+'?experts=12&ep=5').ep,2);
  const restored=share.read(share.link({c:standard,preset:'random',seed:1,pinned:{operation:'experts'},panel:null},local));
  assert.equal(restored.trace.operation,'experts');
  assert.equal(restored.code,null);
});

test('the shared expert is opt-in for all views and stage links round trip',()=>{
  assert.equal(share.link({c:{...home,shared:0}},local),local);
  assert.equal(share.link({c:{...home,shared:1}},local),local+'?shared=1');
  assert.equal(share.read(local+'?type=standard&shared=1').shared,1);
  for (const stage of ['shared','add']) for (const type of ['standard','expert-choice','latent','multi-latent']) {
    const c={...(type==='multi-latent'?multi:home),type,shared:1};
    const href=share.link({c,pinned:{operation:stage},panel:{stage,view:'stage'}},local);
    const saved=share.read(href);
    assert.equal(saved.shared,1);
    assert.equal(saved.type,type);
    assert.equal(saved.trace.operation,stage);
    assert.equal(saved.code,stage);
  }
  for (const value of ['-1','1.5','2','invalid']) assert.equal(share.read(local+`?shared=${value}`).shared,0);
});
