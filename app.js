(() => {
  'use strict';
  const {defaultExperts, defaultSlots, expertOptions, topKOptions, rankOptions, tpOptions, routerShape,
    routesFor, editorRows, validateRoutes, headCount, headsPerRank, headRank, tpPeers, jointDispatch} = MoeModel;
  const {drawDiagram, palette} = MoeDiagram;

  const $=id=>document.getElementById(id);
  const tokenCount=$('tokens-per-rank'), routeEditor=$('route-editor');
  let c, routes, diagram, headRoutes;
  let head=0, previousBackend='a2a';
  let pinned=null, trace=null;
  const initial=MoeShare.read(location.href);
  $('moe-type').value=initial.type;
  $('heads').value=initial.heads;
  $('shared-experts').value=initial.shared;
  setOptions('tp',tpOptions,initial.tp);
  tokenCount.value=initial.tokensPerRank;
  $('backend').value=initial.backend;
  $('preset').value=initial.preset;
  $('edit-weights').checked=initial.weights;
  let seed=initial.seed;
  const preferredSlots={...defaultSlots,[routerShape(initial).parameter]:initial.k};
  let basePreset=initial.preset, draft=null;
  const selections={
    ep:{ranks:initial.ep,experts:defaultExperts('standard')},
    hp:{ranks:initial.hp,experts:defaultExperts('multi-latent')}
  };
  selections[initial.type==='multi-latent'?'hp':'ep'].experts=initial.experts;
  function setOptions(id,values,selected) {
    const control=$(id);
    control.replaceChildren(...values.map(n=>new Option(n,n)));
    control.value=selected;
  }
  function updateOptions() {
    const type=$('moe-type').value, hp=type==='multi-latent';
    const selected=selections[hp?'hp':'ep'];
    if (type!==c?.type) setOptions('experts',expertOptions(type),selected.experts);
    const experts=+$('experts').value, heads=+$('heads').value;
    const options=rankOptions(experts,type,heads);
    const ranks=options.includes(selected.ranks)?selected.ranks:hp && selected.ranks>heads?heads:2;
    setOptions('ranks',options,ranks);
  }
  function updateSlots({byExpert:choice,limit,parameter}) {
    setOptions('topk',topKOptions(limit),Math.min(preferredSlots[parameter],limit));
    $('topk-label').textContent=choice?'Capacity':'Top-k';
    $('topk').title=choice?'Tokens selected per expert across all ranks':'Experts selected per token';
    $('hot-preset').textContent=choice?'Hot tokens':'Hot experts';
    $('seed').title=choice?'Replay token scores and picks':'Replay the weights and any random expert IDs';
  }
  function readConfig(){
    const ranks=+$('ranks').value,tp=+$('tp').value,tokensPerRank=tokenCount.valueAsNumber;
    const type=$('moe-type').value;
    const backend=$('backend');
    const hp=type==='multi-latent';
    const experts=+$('experts').value, tokens=ranks*tp*tokensPerRank;
    const router=routerShape({type,experts,tokens});
    updateSlots(router);
    selections[hp?'hp':'ep']={ranks,experts};
    // A single EP rank can still dispatch across its TP shards.
    const local=ranks*tp===1;
    if (!backend.disabled) previousBackend=backend.value;
    backend.disabled=hp || local;
    backend.value=hp?'hp':local?'local':previousBackend;
    // Only example links with explicit tensor parallelism show its control.
    $('tp-field').hidden=tp===1;
    $('backend-field').hidden=hp;
    $('heads-field').hidden=!hp;
    $('rank-label').textContent=hp?'Head Parallel':'EP ranks';
    $('local-preset').textContent=hp?'By source rank':'Prefer local';
    return {ranks,tp,heads:+$('heads').value,tokensPerRank,tokens,experts,router,
      k:+$('topk').value,backend:backend.value,type,shared:+$('shared-experts').value};
  }
  function configure(){
    if (!tokenCount.reportValidity()) return;
    const next=readConfig();
    const first=!c;
    const structure=first || c.router.byExpert!==next.router.byExpert ||
      ['ranks','tp','tokens','experts','k'].some(key=>next[key]!==c[key]);
    const viewChanged=c?.type!==next.type || c?.heads!==next.heads;
    const resize=!first && !viewChanged && c.tp!==next.tp && $('preset').value==='custom';
    const edits=resize?MoeShare.routeEdits({c,seed,basePreset,head,tables:headRoutes,draft},next):null;
    c=next;
    if (structure || viewChanged) {
      if (!resize) head=first?initial.head:0;
      pinned=first?initial.trace:null;
      trace=null;
      document.querySelector('.diagram-scroll').scrollTop=0;
      buildHeadNav();
    }
    if (structure) {
      if ($('preset').value==='custom') $('preset').value=resize?basePreset:'random';
      loadPreset(first?initial.edits:edits);
    } else if (viewChanged) {
      // Preserve live edits to existing heads when the head count changes.
      if (c.type==='multi-latent') headRoutes=makeTables(headRoutes);
      routes=headRoutes[head];
      updateHint();
      editor();
    }
    rebuild(first);
  }
  function routeCell(slot,i,j) {
    const {byExpert:choice,limit,id}=c.router;
    const owner=choice?`Expert ${i}`:`Token ${i}`;
    const weight=draft?slot.w:Number(slot.w.toFixed(6));
    return `<td>
      <input type="number" min="0" max="${limit-1}" step="1" value="${slot[id]}"
          data-t="${i}" data-j="${j}" aria-label="${owner}, ${choice?'token':'expert'} ${j+1}">
      <label class="route-weight">${c.k<4?'w':''}<input type="number" min="0" ${choice?'max="1"':''} step="any"
          value="${weight}" data-weight="${i}-${j}" aria-label="${owner}, weight ${j+1}"></label>
    </td>`;
  }
  const rankList=ranks=>ranks.map(rank=>'R'+rank).join(', ');
  const rankNames=r=>rankList(tpPeers(c,r));
  function jointRanks() {
    const size=c.ranks*c.tp;
    return size>8?`R0–R${size-1}`:rankList(Array.from({length:size},(_,i)=>i));
  }
  function editor(inputs=null){
    draft=inputs;
    const hp=c.type==='multi-latent', choice=c.router.byExpert;
    // Sequence-parallel ranks own distinct tokens. Expert Choice lists each
    // logical expert once, even when its weights span multiple ranks.
    const groups=choice?c.ranks:c.ranks*c.tp;
    const rows=draft??editorRows(c,routes), n=rows.length/groups;
    const name=choice?'Expert':'Token', id=name.toLowerCase();
    $('route-size').textContent=`${rows.length} × ${c.k}`;
    const headers=Array.from({length:c.k},(_,j)=>`<th scope="col">${choice?'Pick':'Top'} ${j+1}</th>`).join('');
    const label=choice?'Expert × selected token IDs':'Token × Top-k expert IDs';
    let html=`<table class="routing-table" aria-label="${label}">
      <thead><tr><th scope="col">${name}</th>${headers}</tr></thead>`;
    for(let r=0;r<groups;r++){
      let owners=`${hp?'Source rank':'Rank'} ${r}`;
      if (c.tp>1) owners=choice?`EP ${r} · ${rankNames(r)}`:
        `Rank ${r} · ${hp?'HP':'EP'} ${Math.floor(r/c.tp)} · TP ${r%c.tp}`;
      html+=`<tbody data-rank="${r}"><tr class="rank-heading">
        <th colspan="${c.k+1}" scope="rowgroup">${owners} · ${n} ${id}${n===1?'':'s'}</th>
      </tr>`;
      for(let i=r*n;i<(r+1)*n;i++){
        html+=`<tr class="route-row">
          <th scope="row"><button data-${id}="${i}" data-h="${hp?head:''}"
            aria-label="Trace ${id} ${i}" aria-pressed="false">${choice?'E':'t'}${i}</button></th>
          ${rows[i].map((slot,j)=>routeCell(slot,i,j)).join('')}
        </tr>`;
      }
      html+='</tbody>';
    }
    routeEditor.innerHTML=html+'</table>';
    routeEditor.classList.toggle('show-weights',$('edit-weights').checked);
    syncEditorColors();
    const range=`${choice?'Token':'Expert'} IDs 0–${c.router.limit-1}`;
    $('route-status').textContent=range+' · Edits apply instantly';
    $('route-status').dataset.state='valid';
  }

  function tokenCoverage() {
    const panel=$('token-coverage');
    panel.hidden=!c.router.byExpert;
    if (panel.hidden) return panel.replaceChildren();
    const picks=routes.map(({length:n},t)=>
      `<button data-token="${t}" data-count="${n}" aria-pressed="false"
        aria-label="Trace token ${t}, selected by ${n} expert${n===1?'':'s'}">
        t${t}<span>×${n}</span>
      </button>`);
    panel.innerHTML=`<p>Experts per token</p><div>${picks.join('')}</div>`;
  }
  routeEditor.addEventListener('input',applyRoutingEdit);
  $('edit-weights').addEventListener('change',()=>{
    routeEditor.classList.toggle('show-weights',$('edit-weights').checked);
    syncUrl();
  });
  function applyRoutingEdit(){
    syncEditorColors();
    try{
      const {byExpert:choice,id}=c.router;
      const proposed=Array.from(routeEditor.querySelectorAll('.route-row'),row=>
        Array.from(row.querySelectorAll('td'),cell=>({
          [id]:cell.querySelector('[data-t]').valueAsNumber,
          w:cell.querySelector('[data-weight]').valueAsNumber
        })));
      routes=validateRoutes(proposed,c);
      draft=proposed;
      headRoutes[head]=routes;
      $('preset').value='custom';
      updateHint();
      $('route-status').textContent=choice?'Live picks · Weights used as entered':'Live routing · Weights normalized per token';
      $('route-status').dataset.state='valid';
    }catch(e){
      $('route-status').textContent=`${e.message} Showing the last valid routing.`;
      $('route-status').dataset.state='invalid';
      return;
    }
    rebuild();
  }
  function updateHint(){
    const choice=c.router.byExpert;
    const hints=choice?{
      random:'Each expert picks its highest-scoring tokens across all ranks.',
      balanced:'Cyclic token IDs · Seed controls weights.',
      local:c.tp>1?'Prefer tokens in the same TP group · Seed controls weights.':'Prefer tokens on the same rank · Seed controls weights.',
      hot:'Every expert picks the same tokens.',
      custom:'Use distinct token IDs within each expert.'
    }:{
      random:'One seed controls both routes and weights.',
      balanced:'Cyclic expert IDs · Seed controls weights.',
      local:c.type==='multi-latent'?'IDs by source · Seed controls weights.':'Local expert IDs · Seed controls weights.',
      hot:'Fixed experts · Seed controls weights.',
      custom:'Use distinct expert IDs for each token.'
    };
    const preset=$('preset').value;
    $('route-hint').textContent=hints[preset]+(c.tp>1?' Each rank starts with a distinct sequence shard.':'');
    $('random-routes').title=['random','custom'].includes(preset)?
      'Generate new routes and weights':'Change the seed and weights, keeping IDs fixed';
  }
  function makeTables(existing=[]) {
    return Array.from({length:headCount(c)},(_,h)=>existing[h] ?? routesFor(c,basePreset,seed,h));
  }
  function loadPreset(edits=null){
    $('link-warning').hidden=true;
    if ($('seed').valueAsNumber!==seed) $('seed').value=seed;
    basePreset=$('preset').value;
    headRoutes=makeTables();
    let inputs=null;
    if (edits!=null) {
      try {
        const restored=MoeShare.applyEdits(c,headRoutes,head,edits);
        headRoutes=restored.tables;
        inputs=restored.draft;
        $('preset').value='custom';
      } catch {
        $('link-warning').hidden=false;
      }
    }
    routes=headRoutes[head];
    updateHint();
    editor(inputs);
  }
  function buildHeadNav() {
    const nav=$('head-nav');
    nav.hidden=c.type!=='multi-latent';
    nav.replaceChildren();
    if (nav.hidden) return;
    const n=headsPerRank(c);
    for(let h=0;h<c.heads;h++) {
      const button=document.createElement('button');
      button.type='button';
      button.dataset.head=h;
      button.textContent=c.heads===8?'H'+h:'Head '+h;
      button.setAttribute('aria-controls','route-editor');
      const owner=headRank(c,h);
      button.title=`Edit routing for head ${h} on ${c.tp>1?rankNames(owner):'rank '+owner}`;
      button.setAttribute('aria-label',button.title);
      if (h && h%n===0) button.classList.add('new-rank');
      nav.append(button);
    }
  }
  $('head-nav').addEventListener('click',event=>{
    const button=event.target.closest('[data-head]');
    if (!button || +button.dataset.head===head) return;
    head=+button.dataset.head;
    routes=headRoutes[head];
    pinned=null;
    editor();
    refresh();
  });
  function viewInfo() {
    $('line-legend').hidden=c.ranks*c.tp===1;
    const multiLatent=c.type==='multi-latent';
    $('head-nav').querySelectorAll('[data-head]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.head===head));
    const perRank=multiLatent?headsPerRank(c):0;
    $('expert-label').textContent=multiLatent?'Experts / head':'Routed experts';
    const notes={
      latent:c.ranks*c.tp===1?'Down-project before gathering · Up-project after scatter-add':
        'Down-project before dispatch · Up-project after combine',
      'multi-latent':`${perRank} head${perRank===1?'':'s'} per rank`
    };
    if (c.router.byExpert) {
      const hits=routes.filter(row=>row.length).length;
      notes[c.type]=`${c.k} token${c.k===1?'':'s'} per expert · ${hits}/${c.tokens} tokens selected`;
    }
    if (multiLatent && c.shared) notes[c.type]+=' · Optional shared branch at model width';
    const note=c.backend==='allgather'?'All ranks receive all tokens':
      c.backend==='deepep'?'One copy per token and destination rank':notes[c.type];
    const layout=c.tp>1?`${multiLatent?'HP':'EP'} ${c.ranks} × TP ${c.tp} = ${c.ranks*c.tp} ranks · ${c.tokens} tokens`:'';
    $('view-note').textContent=[layout,note].filter(Boolean).join(' · ');
    $('view-note').hidden=!layout && !note;
  }
  function applyPreset(){
    loadPreset();
    rebuild();
  }
  function reseed(next) {
    seed=next;
    if ($('preset').value==='custom') $('preset').value='random';
    applyPreset();
  }
  $('preset').addEventListener('change',applyPreset);
  $('random-routes').addEventListener('click',()=>{
    const next=crypto.getRandomValues(new Uint32Array(1))[0];
    reseed(next===seed ? (seed+1)>>>0 : next);
  });
  $('seed').addEventListener('input',event=>{
    if(!event.target.validity.valid) return;
    reseed(event.target.valueAsNumber);
  });
  $('seed').addEventListener('blur',()=>{$('seed').value=seed;});
  function syncEditorColors() {
    routeEditor.querySelectorAll('[data-t]').forEach(el => {
      const e=c.router.byExpert?+el.dataset.t:el.valueAsNumber;
      el.style.setProperty('--expert', palette[e] || '#94a3b8');
    });
  }

  function traceHead(item) {
    return item?.h ?? diagram.edges.get(item?.edge)?.rows[0]?.head ?? diagram.details.get(item?.block)?.head;
  }

  function traceText() {
    if (trace?.operation) return diagram.operations.get(trace.operation).description;
    if (trace?.block || trace?.edge) {
      const info=trace.edge ? diagram.edges.get(trace.edge).info : diagram.details.get(trace.block);
      const {title,range,local}=info;
      return range ? `${title} · ${range} · ${local?'Local':'Cross-rank'}` : title;
    }
    if (trace?.t != null) {
      const t = trace.t;
      const src=Math.floor(t/c.tokensPerRank), source='R'+src;
      // Only the staged dispatcher and the independent shared branch use
      // explicit TP AllGather and ReduceScatter around expert computation.
      function stagedPath(rank) {
        const peers=tpPeers(c,rank), dst='R'+peers[src%c.tp];
        return c.tp===1?dst:`${dst} → AllGather [${rankList(peers)}] → ReduceScatter to ${dst}`;
      }
      const sharedName=c.tp>1?`S0 (${stagedPath(Math.floor(src/c.tp))})`:'S0 (local)';
      const joint=jointDispatch(c), gather=c.backend==='allgather';
      if (!routes[t].length && !gather) return `t${t}${c.tp>1?' · '+source:''} · No routed expert · ${c.shared?sharedName+' only':'Routed output = 0'}`;
      const shared=c.shared?' + '+sharedName:'';
      if (c.type==='multi-latent') {
        const heads=trace.h==null?headRoutes.keys():[trace.h];
        const paths=Array.from(heads,h=>{
          const terms=headRoutes[h][t].map(({e,w})=>`${Number(w.toFixed(3))} × E${e}`);
          return `H${h} on ${stagedPath(headRank(c,h))} → ${terms.join(' + ')}`;
        });
        if (c.shared) paths.push('After concat + projection → Add '+sharedName);
        return `t${t} from ${source} · ${paths.join(' · ')}`;
      }
      const targets=routes[t].map(({e,w})=>{
        const owner=Math.floor(e*c.ranks/c.experts);
        return `E${e} (${joint?rankNames(owner):stagedPath(owner)}) × ${Number(w.toFixed(3))}`;
      }).join(' + ');
      if (joint || gather) {
        const dispatch=gather?`AllGather [${jointRanks()}]`:'Flex dispatch';
        const combine=gather?'ReduceScatter':'Flex combine';
        const path=`${dispatch} → ${targets || 'No routed expert · Zero contribution'} → ${combine}`;
        return `t${t} · ${source} → ${c.type==='latent'?'Down → '+path+' → Up':path} → ${source}${shared}`;
      }
      const routed=c.type==='latent'?`Up(${targets})`:targets;
      return `t${t} · ${source} → ${routed}${shared}`;
    }
    if (trace?.e != null) {
      const e = trace.e;
      const h=trace.h;
      const table=h==null?routes:headRoutes[h];
      const tokens=table.flatMap((row,t)=>row.some(x=>x.e===e)?[`t${t}`]:[]);
      const rank=h==null?Math.floor(e*c.ranks/c.experts):headRank(c,h);
      const owners=c.tp>1?`Expert shards on ${rankNames(rank)}`:`Rank ${rank}`;
      return `${h==null?'':'Head '+h+' · '}E${e} · ${owners} · ${tokens.length ? tokens.join(', ') : 'No tokens'}`;
    }
    return 'Select an operation to see its lines and PyTorch code, a line to highlight both ends, or a token to trace its path.';
  }

  function showTrace(next) {
    trace=next;
    diagram.highlight(trace,pinned);
    $('clear-trace').hidden=!pinned;
    const edge=diagram.edges.get(trace?.edge);
    const active=(traceHead(trace)??head)===head;
    const focusedToken=active?(edge?.t ?? trace?.t):null;
    const rows=active?(edge?.rows || diagram.details.get(trace?.block)?.rows || []):[];
    const tokens=new Set(rows.map(p=>p.t));
    if (focusedToken!=null) tokens.add(focusedToken);
    if (active && c.tp>1 && edge?.tokens) for (const {t} of edge.tokens) tokens.add(t);
    const branches=edge?.branches ?? (edge?.branch ? [edge.branch] : rows.flatMap(p=>p.branches));
    const matches=(t,e)=>branches.some(a=>(t==null || a.t===t) && a.e===e);
    const choice=c.router.byExpert;
    routeEditor.querySelectorAll('.route-row').forEach((row,i)=>{
      const focused=choice?trace?.e===i:tokens.has(i);
      row.classList.toggle('highlight',focused);
      row.querySelector('button').setAttribute('aria-pressed',active && (choice?pinned?.e:pinned?.t)===i);
      row.querySelectorAll('[data-t]').forEach((input,j)=>{
        const t=choice?input.valueAsNumber:i, e=choice?i:routes[i][j].e;
        input.classList.toggle('highlight',active && (focusedToken===t || trace?.e===e || matches(t,e)));
      });
    });
    if (choice) $('token-coverage').querySelectorAll('button').forEach((button,t)=>{
      button.classList.toggle('highlight',tokens.has(t) || routes[t].some(a=>a.e===trace?.e));
      button.setAttribute('aria-pressed',pinned?.t===t);
    });
    $('trace-info').textContent=traceText();
  }

  function targetOf(event) {
    const item=event.target?.closest?.('[data-operation], [data-edge], [data-info], [data-expert], [data-token][role=button], button[data-token]');
    if (!item) return null;
    if (item.dataset.operation) return {operation:item.dataset.operation};
    if (item.dataset.edge) return {edge:diagram.edgeAt(event,item.dataset.edge)};
    if (item.dataset.info) return {block:item.dataset.info};
    const h=item.dataset.h ? +item.dataset.h : undefined;
    return item.hasAttribute('data-expert') ? {e:+item.dataset.expert,h} : {t:+item.dataset.token,h};
  }
  const traceKeys=['h','e','t','block','edge','operation'];
  const sameTarget=(a,b)=>traceKeys.every(key=>a?.[key]===b?.[key]);
  function toggleTrace(next) {
    pinned=sameTarget(pinned,next) ? null : next;
    showTrace(pinned);
    MoeInspector.select(pinned);
    syncUrl();
  }
  for (const id of ['diagram','diagram-heading','route-editor','token-coverage']) {
    const root=$(id);
    root.addEventListener('click',event=>{
      const next=targetOf(event);
      if (next || id.startsWith('diagram')) toggleTrace(next);
    });
    root.addEventListener('pointermove',event=>{
      if (pinned || event.pointerType!=='mouse') return;
      const next=targetOf(event);
      if (!sameTarget(next,trace)) showTrace(next);
    });
    root.addEventListener('pointerleave',()=>{if (!pinned && trace) showTrace(null);});
  }
  document.querySelector('.diagram-inner').addEventListener('keydown',event=>{
    if (!['Enter',' '].includes(event.key)) return;
    const next=targetOf(event);
    if (next) {
      event.preventDefault();
      toggleTrace(next);
    }
  });
  $('clear-trace').addEventListener('click',()=>toggleTrace(null));

  function syncUrl() {
    const preset=$('preset').value;
    const url=MoeShare.link({c,seed,preset,basePreset,head,tables:headRoutes,
      draft,weights:$('edit-weights').checked,pinned,panel:MoeInspector.snapshot()});
    // Undoing the final routing edit restores the original preset.
    if (preset==='custom' && !url.includes('#routes=')) {
      $('preset').value=basePreset;
      updateHint();
    }
    if (url!==location.href) history.replaceState(history.state,'',url);
  }

  function rebuild(first=false) {
    diagram=drawDiagram($('diagram'),$('diagram-heading'),c,c.type==='multi-latent'?headRoutes:routes);
    if ((pinned?.block && !diagram.details.has(pinned.block)) ||
        (pinned?.edge && !diagram.edges.has(pinned.edge)) ||
        (pinned?.operation && !diagram.operations.has(pinned.operation))) pinned=null;
    tokenCoverage();
    refresh(first);
  }
  function refresh(first=false) {
    viewInfo();
    showTrace(pinned);
    MoeInspector.update({...c,head,seed},headRoutes,diagram,pinned);
    if (first && initial.code) MoeInspector.open(initial.code,initial.view);
    syncUrl();
  }

  document.querySelector('.configuration').addEventListener('change',({target})=>{
    if (target===tokenCount && target.valueAsNumber===c.tokensPerRank) return;
    if (['moe-type','heads','experts'].includes(target.id)) updateOptions();
    if (target.id==='topk') preferredSlots[c.router.parameter]=+target.value;
    configure();
  });
  tokenCount.addEventListener('input',()=>{
    if (tokenCount.validity.valid && tokenCount.valueAsNumber!==c.tokensPerRank) configure();
  });
  // Two custom links may differ only in the fragment. Opening the second in
  // this tab then skips page initialization. replaceState never fires hashchange.
  window.addEventListener('hashchange',()=>{
    const next=MoeShare.read(location.href);
    if (next.edits==null) return;
    $('preset').value=next.preset;
    loadPreset(next.edits);
    rebuild();
  });
  $('code-panel').addEventListener('viewchange',syncUrl);
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape' && pinned) toggleTrace(null);
  });
  updateOptions();
  configure();

  const copyLink=$('copy-link');
  let resetLabel;
  copyLink.addEventListener('click',async()=>{
    const url=location.href;
    try {
      await navigator.clipboard.writeText(url);
      $('copy-label').textContent='Copied!';
      clearTimeout(resetLabel);
      resetLabel=setTimeout(()=>{$('copy-label').textContent='Copy link';},1800);
    } catch {
      window.prompt('Copy this link to share the current configuration',url);
    }
  });
})();
