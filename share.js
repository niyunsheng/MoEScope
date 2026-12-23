const MoeShare = (() => {
  'use strict';
  const {defaultSeed, defaultExperts, defaultSlots, expertOptions, headCount, rankOptions, tpOptions,
    routerShape, routesFor, editorRows, validateRoutes, sameRow} =
    typeof module !== 'undefined' && module.exports ? require('./model.js') : MoeModel;
  const presets=['random','balanced','local','hot'];
  const defaults={type:'standard',shared:0,heads:2,ep:2,hp:2,tp:1,head:0,backend:'a2a',
    tokens:4,...defaultSlots,preset:'random',seed:defaultSeed};

  // Keep only edited rows. When resizing the sequence, drop rows that no
  // longer fit and let the new preset supply those rows and any new tokens.
  function routeEdits({c,seed,basePreset,head,tables,draft},target=c) {
    const {id,rows:count,limit}=routerShape(target);
    const edits=[];
    for (let h=0;h<headCount(c);h++) {
      const base=editorRows(c,routesFor(c,basePreset,seed,h));
      const rows=h===head && draft ? draft : editorRows(c,tables[h]);
      rows.forEach((row,i)=>{
        if (i>=count || row.length!==target.k || row.some(a=>a[id]>=limit)) return;
        if (!sameRow(row,base[i])) edits.push([h,i,...row.flatMap(a=>[a[id],a.w])].join(','));
      });
    }
    return edits.length?'#routes='+edits.join('~'):null;
  }

  // Keep the current host and deployment path, rebuilding only shareable state.
  function link({c,seed,preset,basePreset,head,tables,draft,weights,pinned,panel},href=location.href) {
    const url=new URL(href);
    url.search='';
    url.hash='';
    url.username='';
    url.password='';
    const q=url.searchParams;
    function set(key,value,fallback=defaults[key]) {
      if (value!=null && value!==fallback) q.set(key,value);
    }
    set('type',c.type);
    set('experts',c.experts,defaultExperts(c.type));
    set('shared',c.shared);
    if (c.type==='multi-latent') {
      set('heads',c.heads);
      set('hp',c.ranks);
      set('head',head);
    } else {
      set('ep',c.ranks);
      if ((c.ranks>1 || c.tp>1) && c.backend!=='local') set('backend',c.backend);
    }
    set('tp',c.tp);
    set('tokens',c.tokensPerRank);
    const {parameter}=routerShape(c);
    set(parameter,c.k);
    if (preset==='custom') {
      // Fragments stay out of HTTP requests.
      const edits=routeEdits({c,seed,basePreset,head,tables,draft});
      if (edits) url.hash=edits;
      else preset=basePreset;
    }
    set('preset',preset);
    if (preset==='custom') set('base',basePreset,defaults.preset);
    set('seed',seed);
    if (weights) q.set('weights','1');

    // A bare ?code=... opens that stage and pins its operation.
    const stagePinned=panel?.view==='stage' && pinned?.operation===panel.stage;
    if (pinned?.operation && !stagePinned) q.set('op',pinned.operation);
    set('edge',pinned?.edge);
    set('block',pinned?.block);
    set('token',pinned?.t);
    set('expert',pinned?.e);
    set('traceHead',pinned?.h);
    if (panel) {
      q.set('code',panel.stage);
      if (!stagePinned) q.set('view',panel.view);
    }
    return url.href;
  }

  function read(href) {
    const url=new URL(href), q=url.searchParams;
    const choice=(key,options,fallback)=>options.includes(q.get(key))?q.get(key):fallback;
    function number(key,min,max,fallback) {
      const raw=q.get(key);
      const n=Number(raw);
      return /^\d{1,10}$/.test(raw) && n>=min && n<=max?n:fallback;
    }
    const type=choice('type',['standard','expert-choice','latent','multi-latent'],defaults.type);
    const multi=type==='multi-latent';
    const allowed=expertOptions(type);
    const experts=allowed.includes(+q.get('experts'))?+q.get('experts'):defaultExperts(type);
    const heads=[2,4,8].includes(+q.get('heads'))?+q.get('heads'):defaults.heads;
    const parallel=multi?'hp':'ep';
    const requested=number(parallel,1,multi?8:16,defaults[parallel]);
    const ranks=rankOptions(experts,type,heads).includes(requested)?requested:defaults[parallel];
    const hp=multi?ranks:defaults.hp, ep=multi?defaults.ep:ranks;
    const tp=Number(choice('tp',tpOptions.map(String),defaults.tp));
    const tokensPerRank=number('tokens',1,16,defaults.tokens);
    const tokens=tokensPerRank*ranks*tp;
    const {parameter,limit}=routerShape({type,experts,tokens});
    const k=Math.min(limit,number(parameter,1,4,defaults[parameter]));
    const custom=q.get('preset')==='custom';
    const preset=choice(custom?'base':'preset',presets,defaults.preset);
    const code=q.get('code');
    const view=choice('view',['full','stage','router'],'stage');
    // A bare code link opens and pins a stage.
    const operation=q.get('op') || (!q.has('view') && code);
    const h=multi?number('traceHead',0,heads-1,undefined):undefined;
    const t=number('token',0,tokens-1,undefined);
    const e=number('expert',0,experts-1,undefined);
    let trace=null;
    if (operation) trace={operation};
    else if (q.get('edge')) trace={edge:q.get('edge')};
    else if (q.get('block')) trace={block:q.get('block')};
    else if (t!=null) trace={t,h};
    else if (e!=null && (!multi || h!=null)) trace={e,h};
    const shared=number('shared',0,1,defaults.shared);
    return {type,experts,shared,heads,ep,hp,tp,head:multi?number('head',0,heads-1,defaults.head):defaults.head,
      tokensPerRank,k,backend:choice('backend',['a2a','deepep','allgather'],defaults.backend),
      seed:number('seed',0,0xffffffff,defaults.seed),preset,weights:q.get('weights')==='1',
      edits:custom?url.hash:null,trace,code,view};
  }

  // Validate a complete copy before replacing any routing table. Keep the
  // active head's inputs (e.g. 3 and 1) as well as the normalized weights.
  function applyEdits(c,tables,head,fragment) {
    const invalid=()=>{throw new Error('Invalid shared routing.');};
    const {rows:count,id}=routerShape(c);
    if (!fragment.startsWith('#routes=') || fragment.length>8+headCount(c)*count*256) invalid();
    const rows=fragment.slice(8);
    const raw=tables.map(table=>editorRows(c,table).slice());
    const seen=new Set();
    if (rows) for (const record of rows.split('~')) {
      const parts=record.split(',');
      if (parts.length!==2+2*c.k || parts.some(v=>!/^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(v))) invalid();
      const [h,i,...items]=parts.map(Number);
      const key=h+'-'+i;
      if (!Number.isInteger(h) || h>=raw.length || !Number.isInteger(i) || i>=count || seen.has(key)) invalid();
      seen.add(key);
      raw[h][i]=Array.from({length:c.k},(_,j)=>({[id]:items[2*j],w:items[2*j+1]}));
    }
    return {tables:raw.map(table=>validateRoutes(table,c)),draft:raw[head]};
  }

  return {link,read,routeEdits,applyEdits};
})();

if (typeof module !== 'undefined' && module.exports) module.exports=MoeShare;
