const MoeModel = (() => {
  'use strict';

  const defaultSeed = 42;
  const defaultHeads = 2;
  const defaultSlots = {topk:2,capacity:2};
  const tpOptions = [1,2,4];
  function tensorParallelSize({tp=1}) {
    if (!tpOptions.includes(tp)) throw new RangeError('Choose 1, 2 or 4 TP ranks.');
    return tp;
  }
  // Global ranks are contiguous within a TP group. Routing fixes the
  // shard index and crosses EP (or Head Parallel) ranks.
  function tpPeers(c,parallelRank) {
    const tp=tensorParallelSize(c);
    return Array.from({length:tp},(_,shard)=>parallelRank*tp+shard);
  }
  function routePeers(c,shard) {
    const tp=tensorParallelSize(c);
    return Array.from({length:c.ranks},(_,r)=>r*tp+shard);
  }
  const localStageNames = {
    gather:'Gather by expert',
    gatherSum:'Gather by token + Sum'
  };
  const headCount = c => c.type==='multi-latent' ? (c.heads ?? defaultHeads) : 1;
  function headsPerRank(c) {
    const count=headCount(c);
    if (![2,4,8].includes(count) || !Number.isInteger(c.ranks) || c.ranks<1 || count%c.ranks)
      throw new Error('Choose 2, 4 or 8 heads and a Head Parallel size that divides the head count.');
    return count/c.ranks;
  }
  const headRank = (c,head) => Math.floor(head/headsPerRank(c));
  const headSuffix = head => '⁰¹²³⁴⁵⁶⁷'[head];
  const summedToken = label => `Σ ${label}`;
  // A joint dispatcher addresses every shard of the selected experts directly.
  // All-to-All and HP instead keep the TP coordinate fixed during routing.
  function jointDispatch({type,tp=1,backend}) {
    return tp>1 && type!=='multi-latent' && (backend==='allgather' || backend==='deepep');
  }
  function routingMode(c) {
    const {type,ranks,backend}=c;
    if (type==='multi-latent') return 'hp';
    if (ranks===1 && !jointDispatch(c)) return 'local';
    return backend==='deepep' || backend==='allgather'?backend:'a2a';
  }

  const defaultExperts = type => type==='multi-latent' ? 4 : 8;
  const expertOptions = type => type==='multi-latent' ? [2,4] : [4,8,12,16];
  const topKOptions = experts => [1,2,3,4].filter(k=>k<=experts);

  function rankOptions(experts,type,heads=defaultHeads) {
    const count=type==='multi-latent'?heads:experts;
    return Array.from({length:count},(_,i)=>i+1).filter(n=>count%n===0);
  }

  // A local Mulberry32 stream makes routing independent of diagram rendering.
  function generator(seed) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
      throw new RangeError('Use a seed from 0 to 4294967295.');
    }
    return () => {
      seed = (seed + 0x6d2b79f5) >>> 0;
      let x = Math.imul(seed ^ (seed >>> 15), seed | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  // One editor row per token, or per expert when the selection is reversed.
  function routerShape({type,experts,tokens}) {
    return type==='expert-choice'
      ? {byExpert:true,rows:experts,limit:tokens,id:'t',parameter:'capacity'}
      : {byExpert:false,rows:tokens,limit:experts,id:'e',parameter:'topk'};
  }
  const sameRow=(a,b)=>a.length===b.length && a.every(({e,t,w},j)=>
    e===b[j].e && t===b[j].t && w===b[j].w);

  // Softmax across experts, then select tokens across the full EP group.
  function expertChoices(c,preset='random',seed=defaultSeed) {
    const random=generator(seed);
    const logits=Array.from({length:c.tokens},()=>Array.from({length:c.experts},()=>
      Number((4*random()-2).toFixed(6))));
    const scores=logits.map(row=>{
      const exp=row.map(Math.exp), sum=exp.reduce((a,b)=>a+b,0);
      return exp.map(x=>x/sum);
    });
    const n=c.tokens/c.ranks, local=c.experts/c.ranks;
    const picks=Array.from({length:c.experts},(_,e)=>{
      let ids;
      if (preset==='random') {
        ids=scores.map((_,t)=>t).sort((a,b)=>scores[b][e]-scores[a][e]).slice(0,c.k);
      } else {
        const first=Math.floor(e/local)*n, offset=(e%local)*c.k;
        ids=Array.from({length:c.k},(_,j)=>{
          if (preset==='hot') return j;
          if (preset!=='local') return (e*c.k+j)%c.tokens;
          return j<n ? first+(offset+j)%n : (first+j)%c.tokens;
        });
      }
      return ids.map(t=>({t,w:Number(scores[t][e].toFixed(6))}));
    });
    return {logits,picks};
  }

  // The editor is expert-major. The forward pass uses variable-length
  // token rows, including an empty row if no expert selects that token.
  function editorRows(c,routes) {
    if (c.type!=='expert-choice') return routes;
    const rows=Array.from({length:c.experts},()=>[]);
    routes.forEach((row,t)=>row.forEach(({e,w,pick})=>{rows[e][pick]={t,w};}));
    return rows;
  }

  // Convert the editor to token-major routes. Only token choice normalizes
  // selected weights. Expert Choice keeps each affinity at its original scale.
  function validateRoutes(rows,c) {
    const {byExpert,rows:count,id,limit}=routerShape(c);
    if (rows.length!==count || c.k<1 || c.k>limit) throw new Error('Invalid routing dimensions.');
    const routes=Array.from({length:c.tokens},()=>[]);
    rows.forEach((row,i)=>{
      const owner=(byExpert?'E':'t')+i, target=byExpert?'token':'expert';
      if (row.length!==c.k || new Set(row.map(a=>a[id])).size!==c.k)
        throw new Error(`${owner} must select ${c.k} distinct ${target}s.`);
      for (const a of row) {
        if (!Number.isInteger(a[id]) || a[id]<0 || a[id]>=limit ||
            !Number.isFinite(a.w) || a.w<0 || (byExpert && a.w>1))
          throw new Error(`${owner} has an invalid ${target} ID or weight.`);
      }
      if (byExpert) {
        row.forEach(({t,w},pick)=>routes[t].push({e:i,w,pick}));
        return;
      }
      const sum=row.reduce((s,x)=>s+x.w,0);
      if (!Number.isFinite(sum) || sum<=0) throw new Error(`${owner} must have a positive total routing weight.`);
      // Keep untouched seeded rows stable when editing another token.
      const scale=Math.abs(sum-1)<=row.length*Number.EPSILON ? 1 : sum;
      routes[i]=row.map(({e,w})=>({e,w:w/scale}));
    });
    return routes;
  }

  function routesFor(c, preset = 'random', seed = defaultSeed, head = 0) {
    if (c.type==='expert-choice') return validateRoutes(expertChoices(c,preset,seed).picks,c);
    if (c.k>c.experts) throw new RangeError('Top-k cannot exceed the number of experts.');
    // Give each head a repeatable stream without changing earlier heads when more are added.
    const random = generator(head===0 ? seed : (seed ^ Math.imul(head,0x9e3779b9)) >>> 0);
    const routes = Array.from({length:c.tokens}, (_,t) => {
      const src = Math.floor(t / (c.tokens / c.ranks));
      let ids;
      if (preset==='random') {
        // Partial Fisher–Yates shuffle, sampling without replacement per token.
        const pool = Array.from({length:c.experts}, (_,e)=>e);
        for (let j=0; j<c.k; j++) {
          const i = j + Math.floor(random() * (c.experts-j));
          [pool[j], pool[i]] = [pool[i], pool[j]];
        }
        ids = pool.slice(0,c.k);
      }
      else if (preset === 'local') ids = Array.from({length:c.k}, (_,j)=>(Math.floor(src*c.experts/c.ranks)+j)%c.experts);
      else if (preset === 'hot') ids = Array.from({length:c.k}, (_,j)=>j);
      else ids = Array.from({length:c.k}, (_,j)=>(t*c.k+j)%c.experts);
      return ids.map(e=>({e,w:1/c.k}));
    });
    // Every preset starts its weights at the same point in the seeded stream.
    // Fixed assignments skip the draws that a random shuffle would have used.
    if (preset!=='random') for(let i=0;i<c.tokens*c.k;i++) random();
    // Split 1,000 units at distinct random points to get positive weights
    // that sum to exactly one at the precision shown in the diagram.
    if (c.k>1) for (const row of routes) {
      const cuts=new Set([0,1000]);
      while (cuts.size<c.k+1) cuts.add(1+Math.floor(random()*999));
      const points=[...cuts].sort((a,b)=>a-b);
      row.forEach((slot,j)=>{slot.w=(points[j+1]-points[j])/1000;});
    }
    return routes;
  }

  function assignments(c,routes) {
    if (c.type==='multi-latent') {
      if (routes.length!==headCount(c) || routes.some(table=>table.length!==c.tokens))
        throw new Error('Head Parallel needs one complete routing table per head.');
      return routes.flatMap((table,head)=>table.flatMap((row,t)=>row.map((x,j)=>({
        ...x,head,t,j,id:`${head}-${t}-${x.e}`,src:Math.floor(t*c.ranks/c.tokens),dst:headRank(c,head)
      }))));
    }
    const shards=jointDispatch(c)?c.tp:1;
    const perRank=c.tokens/(c.ranks*shards), local=c.experts/c.ranks;
    return routes.flatMap((row,t)=>row.flatMap((x,j)=>{
      const src=Math.floor(t/perRank), owner=Math.floor(x.e/local);
      return Array.from({length:shards},(_,s)=>({
        ...x,t,j,src,dst:owner*shards+s,id:`${t}-${x.e}`+(shards>1?'-tp'+s:'')
      }));
    }));
  }
  // Each payload is sent once. Its branches share the wire path in DeepEP mode.
  function payloads(c, assignments) {
    const groups = new Map();
    const mode=routingMode(c), hp=mode==='hp';
    // In HP each head receives one sub-token before its local routing decision.
    const grouped=mode==='deepep' || mode==='allgather';
    // AllGather sends the same activation rows regardless of routing decisions.
    // Even a rank with no contributing expert receives the token.
    if (mode==='allgather') {
      const size=c.ranks*(jointDispatch(c)?c.tp:1);
      for (let t=0;t<c.tokens;t++) for(let dst=0;dst<size;dst++){
        const src=Math.floor(t/(c.tokens/size));
        const key=`${t}@${dst}`;
        groups.set(key,{key,t,src,dst,branches:[]});
      }
    }
    for (const a of assignments) {
      const key = hp ? `${a.head}-${a.t}` : grouped ? `${a.t}@${a.dst}` : a.id;
      if (!groups.has(key)) {
        groups.set(key, {key, t:a.t, src:a.src, dst:a.dst, head:a.head, branches:[]});
      }
      groups.get(key).branches.push(a);
    }
    return [...groups.values()];
  }

  return {
    defaultSeed, defaultExperts, defaultSlots, localStageNames, expertOptions, topKOptions, rankOptions,
    tpOptions, tensorParallelSize, tpPeers, routePeers,
    routerShape, expertChoices, editorRows, sameRow,
    headCount, headsPerRank, headRank, headSuffix, summedToken, jointDispatch, routingMode, routesFor, validateRoutes, assignments, payloads
  };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = MoeModel;
