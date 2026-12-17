import test from 'node:test';
import assert from 'node:assert/strict';
import model from '../model.js';
import flow from '../flow.js';
import exchange from '../exchange.js';
import share from '../share.js';

const base={type:'expert-choice',backend:'a2a',ranks:2,experts:8,k:1,tokens:8,tokensPerRank:4};
const root='https://example.org/MoEScope/';

test('experts pick globally after a softmax over experts and keep the selected scores',()=>{
  const routes=model.routesFor(base);
  assert.deepEqual(routes.map(row=>row.length),[0,0,1,2,1,1,1,2]);
  assert.deepEqual(routes[7].map(a=>a.e),[0,2]);
  assert.ok(routes[7][0].w+routes[7][1].w<1);
  for (const seed of [0,42,100]) for (const k of [1,2,4]) {
    const c={...base,k};
    const scores=model.choiceLogits(c,seed).map(row=>{
      const z=row.reduce((sum,x)=>sum+Math.exp(x),0);
      return row.map(x=>Math.exp(x)/z);
    });
    const picks=model.editorRows(c,model.routesFor(c,'random',seed));
    for (const [e,row] of picks.entries()) {
      const sorted=scores.map((x,t)=>({t,w:x[e]})).sort((a,b)=>b.w-a.w);
      assert.deepEqual(row,sorted.slice(0,k).map(({t,w})=>({t,w:Number(w.toFixed(6))})));
    }
  }
});

test('fixed expert loads hold with empty tokens, repeated tokens and uneven EP traffic',()=>{
  for (const [backend,ranks] of [['local',1],['a2a',2],['deepep',2],['a2a',3],['deepep',3]])
  for (const preset of ['random','balanced','local','hot']) for (const k of [1,2,4]) {
    const c={...base,backend,ranks,experts:12,k,tokens:ranks*4};
    const routes=model.routesFor(c,preset);
    const f=flow.makeFlow(c,routes), edges=flow.connections(f);
    assert.deepEqual(model.validateEditor(model.editorRows(c,routes),c),routes);
    assert.ok(f.experts.every(expert=>expert.members.length===k));
    assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
    assert.equal(edges.filter(e=>e.kind==='expert-in').length,c.experts*k);
    if (preset==='hot') {
      assert.ok(routes.slice(0,k).every(row=>row.length===c.experts));
      assert.ok(routes.slice(k).every(row=>!row.length));
      assert.equal(f.packets.length,backend==='deepep'?ranks*k:c.experts*k);
    }
    for (const {t,hits} of f.tokens) {
      assert.equal(hits,routes[t].length);
      if (!hits) assert.ok(!f.packets.some(p=>p.t===t));
    }
    if (f.slots) {
      const slots=edges.filter(e=>e.kind==='restore').map(e=>e.y2).sort((a,b)=>a-b);
      assert.equal(slots.length,c.experts*k);
      assert.ok(slots.every((y,i)=>!i || y-slots[i-1]>=20));
    }
  }
});

test('custom picks round trip in expert order, including token IDs beyond the expert count',()=>{
  const c={...base,experts:4,k:2,shared:1};
  const tables=[model.routesFor(c)];
  const picks=model.editorRows(c,tables[0]);
  picks[0]=[{t:7,w:.125},{t:5,w:.25}];
  const edited=model.validateEditor(picks,c);
  const url=share.link({c,preset:'custom',basePreset:'random',head:0,tables:[edited],seed:42},root);
  assert.equal(url,root+'?type=expert-choice&experts=4&shared=1&capacity=2&preset=custom#routes=0,0,7,0.125,5,0.25');
  const state=share.read(url);
  assert.equal(state.k,2);
  assert.deepEqual(share.applyEdits(c,tables,0,state.edits).tables[0],edited);
  assert.equal(share.read(root+'?type=expert-choice&ep=1&tokens=1&capacity=4').k,1);
  for (const value of ['7,0.3,7,0.2','8,0.3,4,0.2','6,1.1,2,0.2']) {
    assert.throws(()=>share.applyEdits(c,tables,0,'#routes=0,0,'+value));
  }
});

test('export selects globally or replays the editor and sums variable numbers of results',()=>{
  const c={...base,seed:71};
  const routes=model.routesFor(c,'random',c.seed);
  const {source,stages}=exchange.program(c,[routes]);
  const router=stages.get('router').source;
  assert.match(router,/softmax\(dim=-1\)/);
  assert.match(router,/dist\.all_gather/);
  assert.match(router,/scores\.T\.topk\(CAPACITY, dim=1\)/);
  assert.doesNotMatch(source,/WEIGHTS\.sum|order \/\/ K|Top-k/);
  assert.match(stages.get('sum').source,/index_add_\(0, tokens,/);
  routes.find(row=>row.length)[0].w=0.012345;
  const replay=exchange.program(c,[routes]).stages.get('router').source;
  assert.match(replay,/0\.012345/);
  assert.doesNotMatch(replay,/topk|softmax|all_gather/);
});
