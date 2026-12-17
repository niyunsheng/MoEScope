const MoeModel = (() => {
  'use strict';

  const defaultSeed = 42;
  const defaultHeads = 2;
  const defaultCapacity = 1;
  const headCount = c => c.type==='multi-latent' ? (c.heads ?? defaultHeads) : 1;
  function headsPerRank(c) {
    const count=headCount(c);
    if (![2,4,8].includes(count) || !Number.isInteger(c.ranks) || c.ranks<1 || count%c.ranks)
      throw new Error('Choose 2, 4 or 8 heads and a Head Parallel size that divides the head count.');
    return count/c.ranks;
  }
  const headRank = (c,head) => Math.floor(head/headsPerRank(c));
  const headSuffix = head => '⁰¹²³⁴⁵⁶⁷'[head];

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

  // Compute probabilities across experts first. Each expert then competes
  // for tokens across the full EP group, retaining the original gate values.
  function choiceLogits(c,seed=defaultSeed) {
    const random=generator(seed);
    return Array.from({length:c.tokens},()=>Array.from({length:c.experts},()=>
      Number((4*random()-2).toFixed(6))));
  }

  function expertChoices(c,preset,seed) {
    const scores=choiceLogits(c,seed).map(row=>{
      const exp=row.map(Math.exp), sum=exp.reduce((a,b)=>a+b,0);
      return exp.map(x=>x/sum);
    });
    const n=c.tokens/c.ranks, local=c.experts/c.ranks;
    return Array.from({length:c.experts},(_,e)=>{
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
  }

  // The editor is expert-major. The forward pass uses variable-length
  // token rows, including an empty row if no expert selects that token.
  function editorRows(c,routes) {
    if (c.type!=='expert-choice') return routes;
    const rows=Array.from({length:c.experts},()=>[]);
    routes.forEach((row,t)=>row.forEach(({e,w,pick})=>{rows[e][pick]={t,w};}));
    return rows;
  }

  function validateEditor(rows,c) {
    if (c.type!=='expert-choice') return validateRoutes(rows,c);
    if (rows.length!==c.experts || c.k<1 || c.k>c.tokens) throw new Error('Invalid expert capacity.');
    const routes=Array.from({length:c.tokens},()=>[]);
    rows.forEach((row,e)=>{
      if (row.length!==c.k || new Set(row.map(a=>a.t)).size!==c.k)
        throw new Error(`E${e} must select ${c.k} distinct tokens.`);
      row.forEach(({t,w},pick)=>{
        if (!Number.isInteger(t) || t<0 || t>=c.tokens) throw new Error(`E${e} needs token IDs 0–${c.tokens-1}.`);
        if (!Number.isFinite(w) || w<0 || w>1) throw new Error(`E${e} needs weights between 0 and 1.`);
        routes[t].push({e,w,pick});
      });
    });
    return routes;
  }


  function routesFor(c, preset = 'random', seed = defaultSeed, head = 0) {
    if (c.type==='expert-choice') return validateEditor(expertChoices(c,preset,seed),c);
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
  function validateRoutes(routes,c) {
    if(routes.length !== c.tokens) throw new Error('Token count does not match.');
    return routes.map((row,t)=>{
      if(row.length !== c.k || new Set(row.map(x=>x.e)).size !== c.k) throw new Error(`t${t} must select ${c.k} distinct experts.`);
      if(row.some(x=>!Number.isInteger(x.e)||x.e<0||x.e>=c.experts||!Number.isFinite(x.w)||x.w<0)) throw new Error(`t${t} has an invalid expert ID or weight.`);
      const sum=row.reduce((s,x)=>s+x.w,0);
      if(!Number.isFinite(sum)||sum<=0) throw new Error(`t${t} must have a positive total routing weight.`);
      // Keep untouched seeded rows stable when editing another token.
      const scale=Math.abs(sum-1)<=row.length*Number.EPSILON ? 1 : sum;
      return row.map(x=>({e:x.e,w:x.w/scale}));
    });
  }
  function assignments(c,routes) {
    if (c.type==='multi-latent') {
      if (routes.length!==headCount(c) || routes.some(table=>table.length!==c.tokens))
        throw new Error('Head Parallel needs one complete routing table per head.');
      return routes.flatMap((table,head)=>table.flatMap((row,t)=>row.map((x,j)=>({
        ...x,head,t,j,id:`${head}-${t}-${x.e}`,src:Math.floor(t*c.ranks/c.tokens),dst:headRank(c,head)
      }))));
    }
    return routes.flatMap((row,t)=>row.map((x,j)=>({...x,t,j,id:`${t}-${x.e}`,src:Math.floor(t/(c.tokens/c.ranks)),dst:Math.floor(x.e/(c.experts/c.ranks))})));
  }
  // Each payload is sent once. Its branches share the wire path in DeepEP mode.
  function payloads(c, assignments) {
    const groups = new Map();
    const hp=c.type==='multi-latent';
    // In HP each head receives one sub-token before its local routing decision.
    const grouped=!hp && c.ranks>1 && (c.backend==='deepep' || c.backend==='facet');
    // FacetMoE's logical AllGather is independent of the routing decisions.
    // Even a rank with no contributing expert receives the token.
    if (grouped && c.backend==='facet') {
      for (let t=0;t<c.tokens;t++) for(let dst=0;dst<c.ranks;dst++){
        const src=Math.floor(t/(c.tokens/c.ranks));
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
    defaultSeed, defaultExperts, defaultCapacity, expertOptions, topKOptions, rankOptions,
    choiceLogits, editorRows, validateEditor,
    headCount, headsPerRank, headRank, headSuffix, routesFor, validateRoutes, assignments, payloads
  };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = MoeModel;
