import test from 'node:test';
import assert from 'node:assert/strict';
import model from '../model.js';
import flow from '../flow.js';
import exchange from '../exchange.js';
const {rankOptions, routesFor, validateRoutes, defaultSeed} = model;
const {makeFlow, top, columns, gap, connections, curveDistanceSquared, forkX, mergeX, returnX} = flow;
const base={ranks:2,tokens:8,experts:8,k:2,backend:'a2a'};

function peerRows(packets,ranks) {
  const matrix=Array.from({length:ranks},()=>Array(ranks).fill(0));
  for (const {src,dst} of packets) matrix[src][dst]++;
  return matrix;
}
function expertLoads(routes,experts) {
  const counts=Array(experts).fill(0);
  for (const row of routes) for (const {e} of row) counts[e]++;
  return counts;
}
const remoteRows=packets=>packets.filter(p=>p.src!==p.dst).length;

test('EP options include every positive divisor of the selected expert count',()=>{
  assert.deepEqual(rankOptions(4),[1,2,4]);
  assert.deepEqual(rankOptions(8),[1,2,4,8]);
  assert.deepEqual(rankOptions(12),[1,2,3,4,6,12]);
  assert.deepEqual(rankOptions(16),[1,2,4,8,16]);
});
test('TP peers share an expert rank and routing peers share a shard index',()=>{
  assert.deepEqual(model.tpOptions,[1,2,4]);
  assert.throws(()=>model.tensorParallelSize({tp:3}),RangeError);
  const c={...base,tp:2};
  assert.deepEqual([0,1].map(r=>model.tpPeers(c,r)),[[0,1],[2,3]]);
  assert.deepEqual([0,1].map(i=>model.routePeers(c,i)),[[0,2],[1,3]]);
  assert.deepEqual(makeFlow({...base,tp:1},routesFor(base)),makeFlow(base,routesFor(base)));
});

test('All-to-All and Head Parallel route SP tokens at a fixed TP index before TP AllGather',()=>{
  for (const [type,ranks,tp,shared,preset='random'] of [
    ['standard',1,4,1], ['standard',2,2,0], ['latent',2,2,1],
    ['expert-choice',2,4,1,'hot'], // All selected rows come from one SP shard.
    ['expert-choice',2,2,0], ['multi-latent',2,2,1]
  ]) {
    const hp=type==='multi-latent', backend=hp?'hp':'a2a', heads=hp?4:1, n=3;
    const c={...base,type,backend,tp,heads,ranks,shared,experts:hp?4:8,tokens:ranks*tp*n};
    const tables=Array.from({length:heads},(_,h)=>routesFor(c,preset,42,h));
    const f=makeFlow(c,hp?tables:tables[0]), edges=connections(f);
    assert.equal(model.jointDispatch(c),false);
    const lane=y=>Math.floor((y-top)/f.rankHeight);
    const owner=t=>Math.floor(t/n);
    assert.equal(f.ranks.length,ranks*tp);
    assert.equal(f.tokens.length,c.tokens);
    f.ranks.forEach(({rank,mid},i)=>assert.deepEqual([rank,lane(mid)],[i,i]));
    f.tokens.forEach(({t,src,y},i)=>assert.deepEqual([t,src,lane(y)],[i,owner(i),owner(i)]));
    assert.equal(f.routeGroups.length,tp);
    for (const [shard,group] of f.routeGroups.entries()) {
      const peers=model.routePeers(c,shard);
      assert.deepEqual(group.ranks.map(r=>r.rank),peers);
      assert.deepEqual(group.tokens.map(t=>t.t),peers.flatMap(r=>Array.from({length:n},(_,i)=>r*n+i)));
      for (const {t,src,dst,source,partial,branches} of group.packets) {
        assert.deepEqual([src,lane(source),src%tp,dst%tp],[owner(t),owner(t),shard,shard]);
        assert.ok(branches.every(a=>a.t===t && a.src===src && a.dst===dst));
        if (partial) assert.deepEqual([partial.src,partial.dst,partial.t],[dst,src,t]);
      }
      for (const block of [...group.splits,...(group.returnSplits||[]),...(group.blocks||[])]) {
        assert.deepEqual([lane(block.send),lane(block.receive)],[block.src,block.dst]);
      }
    }

    // Each expert gathers its local batches in TP order, even with empty peers.
    const routed=[], sharedRows=[];
    const row=({head,e,t})=>[head,e,t];
    assert.equal(f.experts.length,heads*c.experts*tp);
    for (const {rank,e,head,members,gathered} of f.experts) {
      const parallel=hp?Math.floor(head*ranks/heads):Math.floor(e*ranks/c.experts);
      assert.equal(Math.floor(rank/tp),parallel);
      const selected=tables[head??0].flatMap((picks,t)=>picks.some(a=>a.e===e)?[[head,e,t]]:[]);
      const batches=Array.from({length:tp},(_,s)=>selected.filter(([,,t])=>owner(t)%tp===s));
      const local=batches[rank%tp];
      assert.deepEqual(members.map(row),local);
      assert.deepEqual(gathered.members.map(row),batches.flat());
      if (local.length) for (const peer of model.tpPeers(c,parallel)) routed.push([rank,peer,local]);
    }
    if (shared) for (const {rank} of f.ranks) for (const peer of model.tpPeers(c,Math.floor(rank/tp))) {
      sharedRows.push([rank,peer,Array.from({length:n},(_,i)=>rank*n+i)]);
    }

    // ReduceScatter must return exactly the rows that each AllGather sent.
    assert.equal(new Set(edges.map(edge=>edge.id)).size,edges.length);
    for (const [prefix,expected] of [['tp',routed],['shared',sharedRows]]) {
      for (const phase of ['gather','scatter']) {
        const kind=prefix+'-'+phase;
        const actual=edges.filter(edge=>edge.kind===kind).map(({src,dst,remote,y1,y2,branches,tokens})=>{
          assert.deepEqual([lane(y1),lane(y2),remote],[src,dst,src!==dst]);
          const rows=prefix==='tp'?branches.map(row):tokens.map(token=>token.t);
          return phase==='gather'?[src,dst,rows]:[dst,src,rows];
        });
        assert.deepEqual(actual.sort(),expected.sort(),kind);
      }
    }
  }
});

test('AllGather reaches every global rank while Flex sends one payload per selected shard',()=>{
  const c={...base,tp:2,tokens:16};
  const routes=routesFor(c,'random',42);
  // R0 owns t1. Both selections (E6 and E5) have their two shards on R2 and R3.
  const traffic=backend=>makeFlow({...c,backend},routes).packets.filter(p=>p.t===1)
    .map(p=>[p.src,p.dst,p.branches.map(a=>a.e)]);
  assert.deepEqual(traffic('a2a'),[[0,2,[6]],[0,2,[5]]]);
  assert.deepEqual(traffic('deepep'),[[0,2,[6,5]],[0,3,[6,5]]]);
  assert.deepEqual(traffic('allgather'),[[0,0,[]],[0,1,[]],[0,2,[6,5]],[0,3,[6,5]]]);
});

test('joint dispatchers deliver weighted routes to all expert shards and combine back to the SP owner',()=>{
  for (const backend of ['deepep','allgather'])
  for (const [type,ranks,tp,preset,seed,shared] of [
    ['standard',1,4,'random',0,1], ['standard',2,2,'local',42,0],
    ['standard',4,2,'hot',42,0], ['latent',2,4,'random',123,1],
    ['expert-choice',2,2,'random',17,0], ['expert-choice',3,4,'hot',42,1]
  ]) {
    const world=ranks*tp, n=3;
    const c={...base,type,ranks,tp,backend,shared,tokens:world*n,experts:12};
    const routes=routesFor(c,preset,seed);
    const f=makeFlow(c,routes), edges=connections(f);
    const lane=y=>Math.floor((y-top)/f.rankHeight);
    assert.equal(model.jointDispatch(c),true);
    assert.ok(f.joint && !f.routeGroups && !f.localOnly);
    assert.equal(f.ranks.length,world);
    assert.equal(f.experts.length,c.experts*tp);
    assert.equal(new Set(edges.map(edge=>edge.id)).size,edges.length);
    assert.ok(!edges.some(e=>e.kind==='tp-gather' || e.kind==='tp-scatter'));
    for (const kind of ['shared-gather','shared-scatter']) {
      const links=edges.filter(e=>e.kind===kind);
      assert.equal(links.length,shared*world*tp);
      for (const {src,dst} of links) assert.equal(Math.floor(src/tp),Math.floor(dst/tp));
    }

    // AllGather also carries unselected tokens, whose return contributions are zero.
    const expected=[];
    for (const [t,row] of routes.entries()) for (let dst=0;dst<world;dst++) {
      const picks=row.filter(a=>Math.floor(a.e*ranks/c.experts)===Math.floor(dst/tp));
      if (picks.length || backend==='allgather') expected.push([t,Math.floor(t/n),dst,picks.map(a=>[a.e,a.w])]);
    }
    const actual=f.packets.map(({t,src,dst,branches})=>[t,src,dst,branches.map(a=>[a.e,a.w])]);
    assert.deepEqual(actual.sort(),expected.sort());
    for (const kind of ['dispatch','combine']) {
      const links=edges.filter(e=>e.kind===kind);
      assert.deepEqual(links.map(e=>e.rows[0].key).sort(),f.packets.map(p=>p.key).sort());
      for (const {rows:[p],y1,y2,remote} of links) {
        const lanes=kind==='dispatch'?[lane(y1),lane(y2)]:[lane(y2),lane(y1)];
        assert.deepEqual(lanes,[p.src,p.dst]);
        assert.equal(remote,p.src!==p.dst);
      }
    }
    // Repeated expert IDs across TP shards still need distinct compute nodes.
    const shardKeys=new Map(f.experts.map(x=>[x.e+'@'+x.rank,x.key]));
    assert.equal(new Set(shardKeys.values()).size,c.experts*tp);
    for (const kind of ['expert-in','expert-out']) {
      const links=edges.filter(e=>e.kind===kind);
      assert.equal(links.length,routes.flat().length*tp);
      for (const {branch:a,from,to} of links) {
        assert.equal(kind==='expert-in'?to:from,'expert-'+shardKeys.get(a.e+'@'+a.dst));
      }
    }
    for (const {e,rank,y,members,gathered} of f.experts) {
      assert.equal(gathered,undefined);
      assert.equal(lane(y),rank);
      assert.equal(Math.floor(rank/tp),Math.floor(e*ranks/c.experts));
      const tokens=routes.flatMap((row,t)=>row.some(a=>a.e===e)?[t]:[]);
      assert.deepEqual(members.map(a=>a.t),tokens);
      for (const a of members) assert.deepEqual([a.e,a.src,a.dst,lane(a.batchY)],[e,Math.floor(a.t/n),rank,rank]);
    }
  }
});

test('Multi-head LatentMoE offers two or four experts per head and limits Top-k to the available experts',()=>{
  assert.deepEqual(model.expertOptions('multi-latent'),[2,4]);
  assert.deepEqual(model.topKOptions(2),[1,2]);
  for(const type of ['standard','expert-choice','latent']) assert.deepEqual(model.expertOptions(type),[4,8,12,16]);
  for(const n of [4,8,12,16]) assert.deepEqual(model.topKOptions(n),[1,2,3,4]);
  assert.throws(()=>routesFor({...base,experts:2,k:3}),/Top-k/);
});
// Keep the original hand-worked example solely as a regression fixture.
const reference=[[3,4],[5,7],[2,3],[3,7],[4,2],[6,2],[7,0],[0,1]]
  .map(row=>row.map(e=>({e,w:.5})));
test('the initial preset always samples from the selected seed',()=>{
  for(const seed of [42,0,987]) {
    assert.deepEqual(routesFor(base,undefined,seed),routesFor(base,'random',seed));
  }
  assert.notDeepEqual(routesFor(base),reference);
});
test('random routing can be replayed by seed across backends',()=>{
  const sample=routesFor(base,'random',defaultSeed);
  assert.deepEqual(sample.map(row=>row.map(a=>a.e)),[[4,0],[6,5],[1,4],[2,5],[6,4],[1,7],[5,3],[1,4]]);
  assert.notDeepEqual(sample,routesFor(base,'random',defaultSeed+1));
  assert.deepEqual(sample,routesFor({...base,backend:'deepep'},'random',defaultSeed));
  for (const invalid of [-1,1.5,NaN,2**32]) assert.throws(()=>routesFor(base,'random',invalid),RangeError);
});
test('random rows have distinct experts and positive weights summing to one',()=>{
  for (const seed of [0,1,0xffffffff]) for (const k of [1,2,3,4]) {
    const c={...base,tokens:64,experts:4,k};
    const sample=routesFor(c,'random',seed);
    assert.deepEqual(validateRoutes(sample,c),sample);
    for (const row of sample) {
      assert.equal(new Set(row.map(a=>a.e)).size,k);
      assert.ok(row.every(a=>a.w>0 && a.w<=1));
      assert.equal(row.reduce((sum,a)=>sum+Math.round(a.w*1000),0),1000);
      if (k===1) assert.equal(row[0].w,1);
    }
    if(k>1) assert.ok(sample.some(row=>row.some(a=>a.w!==1/k)));
  }
});
test('one seed replays both expert IDs and routing weights independently of the backend',()=>{
  const weights=routes=>routes.map(row=>row.map(a=>a.w));
  const sample=routesFor(base,'random',42);
  assert.deepEqual(sample[0],[{e:4,w:0.686},{e:0,w:0.314}]);
  assert.notDeepEqual(weights(sample),weights(routesFor(base,'random',43)));
  for (const backend of ['a2a','deepep','allgather','local']) {
    const ranks=backend==='local'?1:2;
    assert.deepEqual(routesFor({...base,backend,ranks},'random',42),sample);
  }
});
test('fixed routing presets change only their weights and share the random preset’s sequence',()=>{
  const ids=routes=>routes.map(row=>row.map(a=>a.e));
  const weights=routes=>routes.map(row=>row.map(a=>a.w));
  for (const k of [1,2,3,4]) for (const preset of ['balanced','local','hot']) {
    const c={...base,k};
    const rows=routesFor(c,preset,42), other=routesFor(c,preset,43);
    assert.deepEqual(ids(rows),ids(other));
    assert.deepEqual(validateRoutes(rows,c),rows);
    assert.deepEqual(weights(rows),weights(routesFor(c,'random',42)));
    assert.deepEqual(weights(other),weights(routesFor(c,'random',43)));
    if (k>1) assert.notDeepEqual(weights(rows),weights(other));
    else assert.ok(rows.every(row=>row[0].w===1));
  }
});
test('EP=1 connects each weighted expert row directly to its token sum',()=>{
  for(const backend of ['a2a','deepep','allgather','local']) for(const experts of [4,8,12,16])
  for(const k of [1,2,3,4]) for(const preset of ['hot','random']) {
    const c={...base,ranks:1,tokens:4,backend,experts,k};
    const routes=routesFor(c,preset,42);
    const f=makeFlow(c,routes), edges=connections(f);
    assert.ok(f.localOnly);
    assert.equal(f.splits.length,0);
    assert.equal(f.packets.length,c.tokens*k);
    assert.ok(f.packets.every(p=>!p.junction && p.send==null && p.receive==null));
    assert.equal(remoteRows(f.packets),0);
    assert.ok(edges.every(e=>!e.remote));
    const kinds=['reorder','expert-in','expert-out','sum'];
    assert.equal(edges.length,kinds.length*c.tokens*k);
    for(const kind of kinds) assert.equal(edges.filter(e=>e.kind===kind).length,c.tokens*k);
    const order=f.experts.flatMap(expert=>expert.members.map(a=>[a.e,a.t]));
    assert.deepEqual(order,routes.flatMap((row,t)=>row.map(a=>[a.e,t])).sort((a,b)=>a[0]-b[0]));
    for(const {t,y} of f.tokens) for(const {e,w} of routes[t]) {
      const reorder=edges.find(edge=>edge.id===`reorder-${t}-${e}`);
      const sum=edges.find(edge=>edge.id===`sum-${t}-${e}`);
      assert.deepEqual([reorder.from,reorder.to,reorder.y1,reorder.y2],['in-'+t,'bi-'+e,y,reorder.branch.batchY]);
      assert.deepEqual([sum.from,sum.to,sum.y1,sum.y2],['bo-'+e,'out-'+t,reorder.branch.batchY,y]);
      assert.deepEqual([sum.x1,sum.x2],[gap(5).left,gap(8).right]);
      assert.equal(sum.branch.w,w);
    }
  }
});

test('Every selected expert contributes exactly one row to its token sum in local MoE and LatentMoE',()=>{
  for (const type of ['standard','latent'])
  for (const k of [1,2,3,4]) for (const n of [1,4,16]) {
    const c={...base,type,ranks:1,k,tokens:n};
    const routes=routesFor(c,'random',42);
    const f=makeFlow(c,routes);
    const edges=connections(f);
    const sums=edges.filter(e=>e.kind==='sum').sort((a,b)=>a.branch.t-b.branch.t || a.branch.j-b.branch.j);
    const expected=routes.flatMap((row,t)=>row.map(({e,w},j)=>[t,j,e,w]));
    assert.equal(sums.length,expected.length);
    for (const [i,sum] of sums.entries()) {
      const a=sum.branch;
      assert.deepEqual([a.t,a.j,a.e,a.w],expected[i]);
      assert.equal(sum.remote,false);
      assert.equal(sum.from,'bo-'+a.e);
      assert.equal(sum.y1,a.batchY);
      assert.equal(sum.to,'out-'+a.t);
      assert.equal(sum.y2,f.tokens[a.t].y);
      assert.equal(Math.floor((sum.y2-top)/f.lane),a.src);
    }
  }
});

test('All-to-All connects the expert rows through local aggregation to the token owners',()=>{
  const f=makeFlow(base,reference);
  const edges=connections(f);
  const phases=['reorder','send-split','permute','expert-in','expert-out','local-sum','return-split','sum'];
  assert.deepEqual(new Set(edges.map(e=>e.kind)),new Set(phases));
  assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
  for(const kind of phases) {
    const matches=edges.filter(e=>e.kind===kind);
    const counts={'send-split':4,'return-split':4,sum:13};
    assert.equal(matches.length,counts[kind]??base.tokens*base.k);
    for(const edge of matches) {
      assert.ok(edge.x1<edge.x2);
      assert.notEqual(edge.from,edge.to);
      if(edge.branch) assert.equal(edge.remote,false);
    }
  }
  const branch=kind=>edges.find(e=>e.kind===kind && e.branch?.id==='1-7');
  assert.equal(branch('reorder').from,'in-1');
  assert.equal(branch('reorder').to,'d0-1-7-before');
  assert.equal(branch('permute').from,'d0-1-7-after');
  assert.equal(branch('permute').to,branch('expert-in').from);
  assert.equal(branch('expert-in').to,'expert-7');
  assert.equal(branch('expert-out').from,'expert-7');
  const sum=branch('local-sum');
  const other=edges.find(e=>e.kind==='local-sum' && e.branch.id==='1-5');
  const partial=sum.rows[0].partial;
  const scatter=edges.find(e=>e.kind==='sum' && e.rows[0]===partial);
  assert.equal(branch('expert-out').to,sum.from);
  assert.deepEqual([other.to,other.x2,other.y2],[sum.to,sum.x2,sum.y2]);
  assert.deepEqual([sum.x2,sum.y2],[returnX.send-returnX.half,partial.send]);
  assert.equal(sum.to,'c1-0-tokens-before');
  assert.deepEqual(partial.branches.map(a=>a.e),[5,7]);
  assert.equal(scatter.from,'c1-0-tokens-after');
  assert.equal(scatter.to,'out-1');
});
test('the communication stages leave equal horizontal wire spans between buffers',()=>{
  const allToAll=[
    [['reorder'],['send-split'],['permute'],['local-sum'],['return-split'],['sum']]
  ];
  const allGather=[
    [['dispatch'],['permute']],
    [['reduce'],['combine']]
  ];
  const headParallel=[
    [['project'],['head-send'],['reorder']],
    [['sum'],['head-return'],['reconstruct']]
  ];
  const localHeads=headParallel.map(group=>group.filter((_,i)=>i!==1));
  for (const [config,groups] of [
    [base,allToAll],
    [{...base,backend:'allgather'},allGather],
    [{...base,type:'multi-latent',heads:2},headParallel],
    [{...base,type:'multi-latent',heads:2,ranks:1},localHeads]
  ]) {
    const routes=config.type==='multi-latent'?
      Array.from({length:config.heads},(_,head)=>routesFor(config,'random',42,head)):routesFor(config,'random');
    const edges=connections(makeFlow(config,routes));
    for (const group of groups) {
      const widths=group.map(([first,last=first])=>
        edges.find(edge=>edge.kind===last).x2-edges.find(edge=>edge.kind===first).x1);
      assert.ok(widths[0]>0);
      for (const width of widths) assert.ok(Math.abs(width-widths[0])<1e-9,JSON.stringify(group));
    }
  }
});

test('an exchange line connects the same whole split in both frames, skipping empty splits',()=>{
  for (const ranks of [2,4]) for (const preset of ['hot','local','random']) {
    const c={...base,ranks};
    const f=makeFlow(c,routesFor(c,preset));
    const links=connections(f).filter(e=>e.splitKey);
    assert.equal(links.length,[...f.splits,...f.returnSplits].filter(s=>s.rows.length).length);
    for(const link of links) {
      const reverse=link.kind==='return-split';
      const split=(reverse?f.returnSplits:f.splits).find(s=>s.rows===link.rows);
      assert.ok(split.rows.length);
      const key=(reverse?'c':'d')+split.key;
      assert.equal(link.from,key+'-before');
      assert.equal(link.to,key+'-after');
      assert.equal(link.remote,split.src!==split.dst);
      assert.equal(link.y1,split.send+split.height/2);
      assert.equal(link.y2,split.receive+split.height/2);
    }
  }
});
test('DeepEP draws one transfer in each direction per token and destination',()=>{
  const c={...base,backend:'deepep'};
  const f=makeFlow(c,reference), edges=connections(f);
  assert.equal(f.splits.length,0);
  assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
  const shared=f.packets.filter(p=>p.branches.length>1);
  assert.equal(edges.length,4*c.tokens*c.k+2*shared.length);
  for (const p of f.packets) {
    const group=edges.filter(edge=>edge.rows[0]===p);
    const byKind=kind=>group.filter(e=>e.kind===kind);
    const [send]=byKind('dispatch'), [back]=byKind('combine');
    assert.equal(byKind('dispatch').length,1);
    assert.equal(byKind('combine').length,1);
    assert.equal(send.from,'in-'+p.t);
    assert.equal(back.to,'out-'+p.t);
    assert.equal(send.y1,f.tokens[p.t].y);
    assert.equal(back.y2,send.y1);
    assert.equal(send.remote,p.src!==p.dst);
    assert.equal(back.remote,send.remote);
    if (p.branches.length===1) {
      const [a]=p.branches;
      assert.equal(p.junction,undefined);
      assert.equal(send.to,'bi-'+a.e);
      assert.equal(back.from,'bo-'+a.e);
      assert.equal(send.y2,a.batchY);
      assert.equal(back.y1,a.batchY);
      continue;
    }
    assert.equal(send.to,'fork-'+p.key);
    assert.equal(back.from,'merge-'+p.key);
    assert.equal(send.y2,p.junction.y);
    assert.equal(back.y1,p.junction.y);
    for (const kind of ['expand','reduce']) {
      const arms=byKind(kind);
      assert.deepEqual(arms.map(e=>e.branch),p.branches);
      for (const arm of arms) {
        assert.equal(arm.remote,false);
        assert.equal(arm.from,kind==='expand'?send.to:'bo-'+arm.branch.e);
        assert.equal(arm.to,kind==='expand'?'bi-'+arm.branch.e:back.from);
        assert.equal(arm.y1,kind==='expand'?send.y2:arm.branch.batchY);
        assert.equal(arm.y2,kind==='expand'?arm.branch.batchY:back.y1);
      }
    }
  }
});
test('one token can send once to each of two separate expert ranks',()=>{
  const c={...base,backend:'deepep',ranks:4,k:4};
  const r=routesFor(c);
  r[0]=[2,4,3,5].map((e,i)=>({e,w:(i+1)/10}));
  const edges=connections(makeFlow(c,r)).filter(e=>e.rows[0].t===0);
  const dispatch=edges.filter(e=>e.kind==='dispatch');
  assert.deepEqual(dispatch.map(e=>e.rows[0].dst),[1,2]);
  assert.deepEqual(dispatch.map(e=>e.rows[0].branches.map(a=>a.e)),[[2,3],[4,5]]);
  assert.equal(edges.filter(e=>e.remote).length,4);
  assert.deepEqual(edges.filter(e=>e.kind==='reduce').map(e=>e.branch.w),[.1,.3,.2,.4]);
});
test('DeepEP junctions stay on the expert rank and line counts match traffic',()=>{
  for (const experts of [4,8,12,16]) for (const ranks of rankOptions(experts))
  for (const k of [1,2,3,4]) for (const perRank of [1,4,8,16])
  for (const preset of ['random','local','hot']) {
    const c={...base,ranks,k,tokens:ranks*perRank,experts,backend:'deepep'};
    const routes=routesFor(c,preset), f=makeFlow(c,routes);
    const edges=connections(f);
    const remote=edges.filter(e=>e.remote);
    // Each token crosses once per distinct remote rank in each direction.
    const expected=routes.reduce((count,row,t)=>{
      const destinations=new Set(row.map(a=>Math.floor(a.e*ranks/experts)));
      destinations.delete(Math.floor(t/perRank));
      return count+destinations.size;
    },0);
    assert.equal(remote.length,expected*2);
    assert.equal(remote.filter(e=>e.kind==='dispatch').length,expected);
    assert.equal(remote.filter(e=>e.kind==='combine').length,expected);
    assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
    for (let rank=0;rank<ranks;rank++) {
      const joints=f.packets.filter(p=>p.dst===rank && p.junction)
        .map(p=>p.junction).sort((a,b)=>a.y-b.y);
      let lower=top+rank*f.lane;
      for (const {y,compact} of joints) {
        const h=compact?4:9;
        assert.ok(y-h>=lower-1e-8);
        lower=y+h;
      }
      assert.ok(lower<top+(rank+1)*f.lane);
    }
  }
});
test('LatentMoE keeps the full EP path between its outer token rows',()=>{
  for(const backend of ['a2a','deepep','allgather']) {
    const c={...base,type:'latent',backend};
    const f=makeFlow(c,reference), edges=connections(f);
    const inner=connections(makeFlow({...base,backend},reference));
    const projection=edges.filter(e=>e.t!=null);
    assert.equal(projection.length,2*c.tokens);
    assert.deepEqual(edges.filter(e=>e.t==null).map(e=>e.id),inner.map(e=>e.id));
    for (const token of f.tokens) {
      const [pre,post]=projection.filter(e=>e.t===token.t);
      assert.equal(pre.from,'raw-in-'+token.t);
      assert.equal(pre.to,'in-'+token.t);
      assert.equal(post.from,'out-'+token.t);
      assert.equal(post.to,'raw-out-'+token.t);
      assert.ok(pre.x1<pre.x2 && post.x1<post.x2);
      assert.equal(pre.y1,token.y);
      assert.equal(post.y2,token.y);
    }
  }
});

test('head count sets the rank options independently of experts and preserves existing random streams',()=>{
  for(const [heads,divisors] of [[2,[1,2]],[4,[1,2,4]],[8,[1,2,4,8]]]) {
    for(const experts of [2,4,8,12,16]) assert.deepEqual(rankOptions(experts,'multi-latent',heads),divisors);
    const c={...base,type:'multi-latent',heads};
    const tables=Array.from({length:heads},(_,h)=>routesFor(c,'random',42,h));
    assert.equal(new Set(tables.map(t=>JSON.stringify(t))).size,heads);
    assert.deepEqual(tables[0],routesFor(base,'random',42));
    assert.deepEqual(tables[1],routesFor(base,'random',(42^0x9e3779b9)>>>0));
    for(const [h,table] of tables.entries()) {
      assert.deepEqual(routesFor({...c,heads:8},'random',42,h),table);
      const fixed=routesFor(c,'hot',42,h);
      assert.deepEqual(fixed.flat().map(a=>a.w),table.flat().map(a=>a.w));
    }
  }
  const invalid={...base,type:'multi-latent',heads:4,ranks:3};
  assert.throws(()=>makeFlow(invalid,Array.from({length:4},()=>reference)),/divides/);
  assert.throws(()=>makeFlow({...invalid,ranks:2},[reference,reference]),/per head/);
});

test('Head Parallel sends equal sub-token blocks before local routing and returns one sum per head',()=>{
  for(const heads of [2,4,8]) for(const experts of [2,4,8,12,16]) {
    for(const ranks of rankOptions(experts,'multi-latent',heads))
    for(const k of model.topKOptions(experts)) for(const preset of ['random','hot','balanced','local']) {
      const c={...base,type:'multi-latent',backend:'hp',experts,ranks,heads,k,tokens:4*ranks};
      const local=heads/ranks;
      const tables=Array.from({length:heads},(_,h)=>validateRoutes(routesFor(c,preset,42,h),c));
      const f=makeFlow(c,tables), edges=connections(f);
      assert.ok(f.hp && !f.deep);
      assert.equal(f.localOnly,ranks===1);
      assert.equal(f.localHeads,local);
      assert.equal(f.blocks.length,heads*ranks);
      assert.equal(f.packets.length,heads*c.tokens);
      assert.equal(f.experts.length,heads*experts);
      assert.equal(f.rankHeight,f.lane*local);
      assert.deepEqual(peerRows(f.packets,ranks),Array.from({length:ranks},()=>Array(ranks).fill(4*local)));
      assert.equal(remoteRows(f.packets),4*(ranks-1)*heads);
      assert.deepEqual(f.experts.map(e=>e.members.length),tables.flatMap(table=>expertLoads(table,experts)));
      assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
      const transfers=edges.filter(e=>['head-send','head-return'].includes(e.kind));
      assert.equal(transfers.length,ranks===1?0:2*heads*ranks);
      assert.ok(edges.filter(e=>e.remote).every(e=>transfers.includes(e)));
      for(const b of f.blocks) {
        assert.deepEqual(b.rows.map(p=>p.t),[0,1,2,3].map(i=>4*b.src+i));
        assert.equal(b.dst,Math.floor(b.head/local));
        assert.equal(Math.floor((b.receive-top)/f.rankHeight),b.dst);
        assert.equal(Math.floor((b.send-top)/f.rankHeight),b.src);
        for(const p of b.rows) {
          assert.equal(p.head,b.head);
          assert.equal(p.dst,b.dst);
          assert.ok(Math.abs((p.send-b.send)-(p.receive-b.receive))<1e-8);
          assert.deepEqual(p.branches.map(({e,w})=>({e,w})),tables[b.head][p.t]);
        }
        if (ranks===1) continue;
        const [send,back]=transfers.filter(e=>e.rows===b.rows);
        assert.equal(send.id,`head-send-${b.src}-${b.head}`);
        assert.equal(back.id,`head-return-${b.src}-${b.head}`);
        assert.equal(send.kind,'head-send');
        assert.equal(back.kind,'head-return');
        assert.equal(send.remote,b.src!==b.dst);
        assert.equal(back.remote,send.remote);
        assert.deepEqual([send.y1,send.y2],[back.y2,back.y1]);
      }
      for(const kind of ['reorder','expert-in','expert-out','sum']) {
        assert.equal(edges.filter(e=>e.kind===kind).length,heads*c.tokens*k);
      }
      assert.ok(edges.every(edge=>edge.kind!=='restore'));
      for (const {branch,rows,from,to,x1,x2,y1,y2,remote} of edges.filter(edge=>edge.kind==='sum')) {
        const [packet]=rows;
        assert.equal(from,`bo-${packet.head}-${branch.e}`);
        assert.equal(to,'out-'+packet.key);
        assert.deepEqual([x1,y1],[gap(5).left,branch.batchY]);
        assert.deepEqual([x2,y2],[f.headX.summed-f.headX.half,packet.receive]);
        assert.equal(remote,false);
      }
      for(const expert of f.experts) {
        assert.equal(expert.rank,Math.floor(expert.head/local));
        assert.equal(Math.floor((expert.y-top)/f.rankHeight),expert.rank);
        for(const a of expert.members) {
          assert.equal(a.head,expert.head);
          assert.equal(a.e,expert.e);
          assert.equal(a.dst,expert.rank);
          assert.equal(Math.floor((a.batchY-top)/f.lane),expert.head);
        }
      }
    }
  }
});

test('AllGather receives every token on every rank and returns a contribution even without a local expert',()=>{
  for (const ranks of rankOptions(12).filter(r=>r>1)) {
    const c={...base,experts:12,ranks,tokens:ranks*4,backend:'allgather'};
    for(const preset of ['hot','local','random']) {
      const routes=routesFor(c,preset), f=makeFlow(c,routes), edges=connections(f);
      assert.equal(f.splits.length,0);
      assert.equal(f.packets.length,ranks*c.tokens);
      assert.equal(edges.filter(e=>e.kind==='dispatch').length,ranks*c.tokens);
      assert.equal(edges.filter(e=>e.kind==='combine').length,ranks*c.tokens);
      const permutations=edges.filter(e=>e.kind==='permute');
      assert.equal(permutations.length,c.tokens*c.k);
      assert.equal(edges.filter(e=>e.kind==='expert-in' || e.kind==='expert-out').length,2*c.tokens*c.k);
      for (const {from,to,branch,rows,x1,x2,y1,y2} of permutations) {
        assert.equal(from,'fork-'+rows[0].key);
        assert.equal(to,'bi-'+branch.e);
        assert.equal(branch.t,rows[0].t);
        assert.deepEqual([x1,y1],[forkX+rows[0].junction.half,rows[0].junction.y]);
        assert.deepEqual([x2,y2],[gap(3).right,branch.batchY]);
      }
      const reductions=edges.filter(e=>e.kind==='reduce');
      assert.equal(reductions.length,c.tokens*c.k);
      for (const {from,to,branch,rows,x1,x2,y1,y2} of reductions) {
        assert.equal(from,'bo-'+branch.e);
        assert.equal(to,'merge-'+rows[0].key);
        assert.deepEqual([x1,y1],[gap(5).left,branch.batchY]);
        assert.deepEqual([x2,y2],[mergeX-rows[0].junction.half,rows[0].junction.y]);
      }
      assert.equal(edges.filter(e=>e.remote).length,2*c.tokens*(ranks-1));
      assert.equal(new Set(edges.map(e=>e.id)).size,edges.length);
      for(const p of f.packets) {
        assert.equal(Math.floor((p.junction.y-top)/f.lane),p.dst);
        assert.equal(p.branches.length,routes[p.t].filter(a=>Math.floor(a.e*ranks/12)===p.dst).length);
      }
    }
  }
});
test('overlapping hit areas resolve to the closest curve',()=>{
  const edge={x1:0,y1:10,x2:100,y2:50};
  const nearby={...edge,y1:13,y2:53};
  assert.equal(curveDistanceSquared(edge,50,30),0);
  assert.ok(curveDistanceSquared(nearby,50,30)>1);
  assert.ok(curveDistanceSquared(edge,0,11)<curveDistanceSquared(nearby,0,11));
  assert.ok(curveDistanceSquared(edge,100,52)>curveDistanceSquared(nearby,100,52));
});
test('permute builds contiguous batches by merging the source splits',()=>{
  for(const backend of ['a2a','deepep']){
    const {experts}=makeFlow({...base,backend},reference);
    assert.deepEqual(experts[2].members.map(a=>[a.t,a.src]),[[2,0],[4,1],[5,1]]);
    assert.deepEqual(experts[7].members.map(a=>a.t),[1,3,6]);
    for(const e of experts){
      assert.ok(e.members.every((a,i)=>a.expertRow===i));
      assert.ok(e.members.every((a,i)=>!i || a.batchY>e.members[i-1].batchY));
    }
  }
});
test('reference diagram: count cross-rank sends once and exclude local rows',()=>{
  const {packets}=makeFlow(base,reference);
  assert.deepEqual(peerRows(packets,base.ranks),[[4,4],[5,3]]);
  assert.equal(remoteRows(packets),9);
});
test('reference splits match source-major concatenation and per-expert ranges',()=>{
  const {splits,packets}=makeFlow(base,reference);
  const matrix=peerRows(packets,base.ranks);
  assert.deepEqual(exchange.splitsForRank(matrix,0),{send:[4,4],receive:[4,5]});
  assert.deepEqual(exchange.splitsForRank(matrix,1),{send:[5,3],receive:[4,3]});
  const toR1=splits.find(s=>s.src===0 && s.dst===1);
  assert.deepEqual(toR1.blocks.map(b=>[b.e,b.rows.map(p=>p.t)]),[
    [4,[0]],[5,[1]],[6,[]],[7,[1,3]]
  ]);
  assert.deepEqual(toR1.blocks[3].rows.map(p=>[p.sendIndex,p.recvIndex]),[[6,2],[7,3]]);
  const received=r=>splits.filter(s=>s.dst===r).flatMap(s=>s.rows.map(p=>[p.t,p.branches[0].e]));
  assert.deepEqual(received(0),[[2,2],[0,3],[2,3],[3,3],[6,0],[7,0],[7,1],[4,2],[5,2]]);
  assert.deepEqual(received(1),[[0,4],[1,5],[1,7],[3,7],[4,4],[5,6],[6,7]]);
});
test('all peer splits are contiguous and keep their shape during exchange',()=>{
  for (const experts of [4,8,12,16]) for (const ranks of rankOptions(experts).filter(r=>r>1))
  for (const tokens of [ranks,4*ranks,16*ranks]) for (const k of [1,2,3,4])
  for (const preset of ['hot','random','local']) {
    const c={...base,ranks,tokens,experts,k};
    const routes=routesFor(c,preset);
    const {splits,returnSplits,packets}=makeFlow(c,routes);
    const matrix=peerRows(packets,ranks);
    const sent=Array(ranks).fill(0),received=Array(ranks).fill(0);
    assert.equal(splits.length,ranks*ranks);
    for (const s of splits) {
      assert.equal(s.rows.length,matrix[s.src][s.dst]);
      assert.equal(s.blocks.length,experts/ranks);
      assert.deepEqual(s.blocks.flatMap(b=>b.rows),s.rows);
      let bottom=0;
      for (const block of s.blocks) {
        assert.ok(block.y>=bottom);
        bottom=block.y+block.height;
        assert.ok(bottom<=s.height);
        for (const p of block.rows) {
          assert.equal(p.sendIndex,sent[s.src]++);
          assert.equal(p.recvIndex,received[s.dst]++);
          assert.ok(Math.abs((p.send-s.send)-(p.receive-s.receive))<1e-8);
          assert.ok(p.send>=s.send+block.y && p.send<=s.send+bottom);
          assert.equal(p.branches[0].e,block.e);
        }
      }
    }
    assert.equal(sent.reduce((n,x)=>n+x,0),packets.length);
    assert.equal(received.reduce((n,x)=>n+x,0),packets.length);
    sent.fill(0);
    received.fill(0);
    assert.equal(returnSplits.length,splits.length);
    for (const {src,dst,rows,send,receive,height} of returnSplits) {
      const forward=splits[dst*ranks+src].rows;
      const tokens=[...new Set(forward.map(p=>p.t))].sort((a,b)=>a-b);
      assert.deepEqual(rows.map(row=>row.t),tokens);
      assert.equal(rows.reduce((n,row)=>n+row.branches.length,0),forward.length);
      for (const row of rows) {
        assert.equal(row.sendIndex,sent[src]++);
        assert.equal(row.recvIndex,received[dst]++);
        assert.ok(row.send>send && row.send<send+height);
        assert.ok(row.receive>receive && row.receive<receive+height);
        assert.ok(row.branches.every(a=>a.t===row.t && a.dst===src && a.src===dst));
      }
    }
  }
});
test('DeepEP teaching model sends each token only once per destination rank',()=>{
  const {packets}=makeFlow({...base,backend:'deepep'},reference);
  assert.deepEqual(peerRows(packets,base.ranks),[[3,3],[4,3]]);
  assert.equal(remoteRows(packets),7);
});
test('Combine returns one remote row per token and expert rank with either backend',()=>{
  for(const [backend,send,back,count] of [['a2a','send-split','return-split',9],['deepep','dispatch','combine',7]]){
    const edges=connections(makeFlow({...base,backend},reference));
    const rows=kind=>edges.filter(e=>e.remote && e.kind===kind).flatMap(e=>e.rows);
    const forward=rows(send), returned=rows(back);
    assert.equal(forward.length,count);
    assert.equal(returned.length,7);
    const expected=[...new Set(forward.map(p=>`${p.t}@${p.dst}`))].sort();
    const actual=returned.map(p=>`${p.t}@${backend==='a2a'?p.src:p.dst}`).sort();
    assert.deepEqual(actual,expected);
  }
  const {returnSplits}=makeFlow(base,reference);
  const matrix=peerRows(returnSplits.flatMap(s=>s.rows),base.ranks);
  assert.deepEqual(matrix,[[3,4],[3,3]]);
  assert.deepEqual(exchange.splitsForRank(matrix,0),{send:[3,4],receive:[3,3]});
});
test('all-local routing has zero EP traffic and all-remote routing returns every token',()=>{
  assert.equal(remoteRows(makeFlow(base,routesFor(base,'local')).packets),0);
  const r=Array.from({length:8},(_,t)=>[0,1].map(j=>({e:(t<4?4:0)+j,w:.5})));
  assert.equal(remoteRows(makeFlow(base,r).packets),16);
  assert.equal(remoteRows(makeFlow({...base,backend:'deepep'},r).packets),8);
});
test('reference t1 crosses once for both experts on R1 in DeepEP and twice in All-to-All',()=>{
  const r=reference;
  const packets=backend=>makeFlow({...base,backend},r).packets.filter(p=>p.t===1);
  assert.deepEqual(packets('a2a').map(p=>p.branches.map(a=>a.e)),[[5],[7]]);
  assert.deepEqual(packets('deepep').map(p=>p.branches.map(a=>a.e)),[[5,7]]);
});

test('expert positions stay fixed, including idle experts, and every route reaches its owner',()=>{
  for(const experts of [4,8,12,16]) for(const ranks of rankOptions(experts))
  for(const perRank of [1,4,16]) for(const k of [1,2,3,4]){
    const c={...base,ranks,tokens:ranks*perRank,experts,k};
    const baseline=makeFlow(c,routesFor(c));
    for(const backend of ['a2a','deepep']) for(const preset of ['balanced','hot','local','random']){
      const config={...c,backend}, routes=routesFor(config,preset);
      const flow=makeFlow(config,routes);
      const laneOf=y=>Math.floor((y-top)/flow.lane);
      assert.deepEqual(flow.experts.map(e=>e.y),baseline.experts.map(e=>e.y));
      const visited=Array.from({length:c.tokens},()=>[]);
      for(const packet of flow.packets){
        const owner=Math.floor(packet.t/perRank);
        assert.equal(laneOf(packet.source),owner);
        if (flow.splits.length) assert.equal(laneOf(packet.send),owner);
        for(const a of packet.branches){
          // Per-rank deduplication can reorder interleaved Top-k choices.
          assert.equal(visited[packet.t][a.j],undefined);
          visited[packet.t][a.j]=a.e;
          const rank=Math.floor(a.e*ranks/experts);
          if(flow.splits.length) assert.equal(laneOf(packet.receive),rank);
          assert.equal(laneOf(flow.experts[a.e].y),rank);
          const expert=flow.experts[a.e];
          assert.equal(laneOf(a.batchY),rank);
          assert.ok(a.batchY>expert.top && a.batchY<expert.top+expert.height);
          assert.equal(expert.members[a.expertRow],a);
        }
      }
      assert.deepEqual(visited,routes.map(row=>row.map(a=>a.e)));
      assert.deepEqual(flow.experts.map(e=>e.members.length),expertLoads(routes,experts));
      for(let r=0;r<ranks;r++){
        const batches=flow.experts.filter(e=>e.rank===r);
        const order=batches.flatMap(e=>e.members.map(a=>e.start+a.expertRow));
        assert.deepEqual(order,Array.from({length:order.length},(_,i)=>i));
        for(let i=1;i<batches.length;i++) assert.ok(batches[i].top>=batches[i-1].top+batches[i-1].height);
      }
    }
  }
});
test('router rejects duplicate experts / invalid weights and normalizes valid rows',()=>{
  const r=routesFor(base);r[0][1].e=r[0][0].e;assert.throws(()=>validateRoutes(r,base),/distinct experts/);
  const a=routesFor(base);a[0][0].w=NaN;assert.throws(()=>validateRoutes(a,base),/invalid/);
  const b=routesFor(base);b[0]=[{e:3,w:1},{e:4,w:3}];assert.deepEqual(validateRoutes(b,base)[0].map(x=>x.w),[.25,.75]);
});

test('one full-width shared expert runs on each original token without changing routed traffic',()=>{
  for (const [type,backend] of [['standard','a2a'],['latent','deepep'],['standard','allgather'],['multi-latent','hp']])
  for (const ranks of [1,2,4]) {
    const hp=backend==='hp', heads=hp?4:1;
    const c={...base,type,backend,ranks,heads,tokens:ranks*4,experts:4};
    const tables=Array.from({length:heads},(_,h)=>routesFor(c,'random',42,h));
    const routes=hp?tables:tables[0];
    const plain=makeFlow(c,routes);
    assert.equal(plain.shared,null);
    const config={...c,shared:1};
    const f=makeFlow(config,routes);
    assert.equal(f.shared.groups.length,ranks);
    assert.deepEqual(peerRows(f.packets,ranks),peerRows(plain.packets,ranks));
    assert.equal(f.experts.length,c.experts*heads);
    const edges=connections(f);
    const branch=edges.filter(edge=>edge.tokens || edge.kind==='add');
    assert.equal(branch.length,2*ranks+c.tokens);
    assert.ok(branch.every(edge=>!edge.remote && !edge.rows.length));
    assert.equal(new Set(edges.map(edge=>edge.id)).size,edges.length);
    const routed=edges.filter(edge=>!branch.includes(edge));
    assert.deepEqual(routed.map(edge=>edge.id),connections(plain).map(edge=>edge.id));
    const height=hp?f.rankHeight:f.lane;
    for (const {rank,y,start,end,tokens} of f.shared.groups) {
      assert.ok(y>top+rank*height && y+15<start && end<top+(rank+1)*height);
      assert.equal(tokens.length,c.tokens/ranks);
      assert.ok(tokens.every(t=>t.src===rank));
      const [input,output]=branch.filter(edge=>edge.rank===rank);
      assert.equal(input.to,output.from);
      assert.equal(input.tokens,tokens);
      assert.equal(output.tokens,tokens);
      assert.equal(curveDistanceSquared(input,(input.x1+input.x2)/2,y),0);
    }
    for (const {t} of f.tokens) {
      const link=edges.find(edge=>edge.id===`add-${t}`);
      assert.equal(link.from,(hp||type==='latent'?'raw-out-':'out-')+t);
      assert.equal(link.to,`result-${t}`);
      assert.ok(routed.some(e=>e.to===link.from));
    }
    for (const b of f.blocks || []) {
      assert.ok(b.send>=top+b.src*height+f.shared.band);
      assert.ok(b.receive>=top+b.dst*height+f.shared.band);
      assert.ok(b.send+b.height<=top+(b.src+1)*height);
      assert.ok(b.receive+b.height<=top+(b.dst+1)*height);
    }
  }
});
