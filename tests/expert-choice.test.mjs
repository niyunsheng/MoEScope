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
    const scores=model.expertChoices(c,'random',seed).logits.map(row=>{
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
  for (const [backend,ranks] of [['local',1],['a2a',2],['deepep',2],['a2a',3],['deepep',3],['allgather',3]])
  for (const preset of ['random','balanced','local','hot']) for (const k of [1,2,4]) {
    const c={...base,backend,ranks,experts:12,k,tokens:ranks*4};
    const routes=model.routesFor(c,preset);
    const f=flow.makeFlow(c,routes), edges=flow.connections(f);
    assert.deepEqual(model.validateRoutes(model.editorRows(c,routes),c),routes);
    assert.ok(f.experts.every(expert=>expert.members.length===k));
    assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
    assert.equal(edges.filter(e=>e.kind==='expert-in').length,c.experts*k);
    if (backend==='allgather') assert.equal(f.packets.length,ranks*c.tokens);
    if (preset==='hot') {
      assert.ok(routes.slice(0,k).every(row=>row.length===c.experts));
      assert.ok(routes.slice(k).every(row=>!row.length));
      if (backend!=='allgather') assert.equal(f.packets.length,backend==='deepep'?ranks*k:c.experts*k);
    }
    for (const {t,hits} of f.tokens) {
      assert.equal(hits,routes[t].length);
      if (!hits) {
        const packets=f.packets.filter(p=>p.t===t);
        assert.equal(packets.length,backend==='allgather'?ranks:0);
        assert.ok(packets.every(p=>p.branches.length===0));
      }
    }
    if (f.localOnly) {
      const sums=edges.filter(e=>e.kind==='sum');
      assert.equal(sums.length,c.experts*k);
      for (const {branch,from,to,y2} of sums) {
        assert.equal(from,'bo-'+branch.e);
        assert.equal(to,'out-'+branch.t);
        assert.equal(y2,f.tokens[branch.t].y);
      }
    }
  }
});

test('custom picks round trip in expert order, including token IDs beyond the expert count',()=>{
  const c={...base,experts:4,k:2,shared:1};
  const tables=[model.routesFor(c)];
  const picks=model.editorRows(c,tables[0]);
  picks[0]=[{t:7,w:.125},{t:5,w:.25}];
  const edited=model.validateRoutes(picks,c);
  const url=share.link({c,preset:'custom',basePreset:'random',head:0,tables:[edited],seed:42},root);
  assert.equal(url,root+'?type=expert-choice&experts=4&shared=1&preset=custom#routes=0,0,7,0.125,5,0.25');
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
  assert.match(stages.get('reorder').source,/send_tokens = tokens\[order\]/);
  assert.match(stages.get('unpermute-sum').source,/index_add_\(0, expected_keys % N,/);
  routes.find(row=>row.length)[0].w=0.012345;
  const replay=exchange.program(c,[routes]).stages.get('router').source;
  assert.match(replay,/0\.012345/);
  assert.doesNotMatch(replay,/topk|softmax|all_gather/);
});
