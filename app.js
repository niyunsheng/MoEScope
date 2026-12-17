(() => {
  'use strict';
  const {defaultExperts, defaultCapacity, expertOptions, topKOptions, rankOptions, routesFor, editorRows, validateEditor,
    headCount, headsPerRank, headRank} = MoeModel;
  const {drawDiagram, palette} = MoeDiagram;

  const $=id=>document.getElementById(id);
  let c, routes, diagram, headRoutes;
  let head=0, previousBackend='a2a';
  let pinned=null, trace=null;
  const initial=MoeShare.read(location.href);
  $('moe-type').value=initial.type;
  $('heads').value=initial.heads;
  $('shared-experts').value=initial.shared;
  $('tokens-per-rank').value=initial.tokensPerRank;
  $('backend').value=initial.backend;
  $('preset').value=initial.preset;
  $('edit-weights').checked=initial.weights;
  let seed=initial.seed;
  const initialChoice=initial.type==='expert-choice';
  let preferredK=initialChoice?2:initial.k, capacity=initialChoice?initial.k:defaultCapacity;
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
  function updateSlots() {
    const choice=$('moe-type').value==='expert-choice';
    const limit=choice?+$('ranks').value*tokenCount.valueAsNumber:+$('experts').value;
    setOptions('topk',topKOptions(limit),Math.min(choice?capacity:preferredK,limit));
    $('topk-label').textContent=choice?'Capacity':'Top-k';
    $('topk').title=choice?'Tokens selected per expert across all ranks':'Experts selected per token';
    $('hot-preset').textContent=choice?'Hot tokens':'Hot experts';
    $('seed').title=choice?'Replay token scores and picks':'Replay the weights and any random expert IDs';
  }
  function readConfig(){
    const ranks=+$('ranks').value,tokensPerRank=+$('tokens-per-rank').value;
    const type=$('moe-type').value;
    const backend=$('backend');
    const hp=type==='multi-latent';
    const experts=+$('experts').value;
    selections[hp?'hp':'ep']={ranks,experts};
    // Remember EP settings while the model fixes or hides its backend.
    if (!backend.disabled) previousBackend=backend.value;
    backend.disabled=hp || ranks===1 || type==='facet';
    backend.value=hp?'hp':ranks===1?'local':type==='facet'?'facet':previousBackend;
    $('backend-field').hidden=hp;
    $('heads-field').hidden=!hp;
    $('rank-label').textContent=hp?'Head Parallel':'EP ranks';
    $('local-preset').textContent=hp?'By source rank':'Prefer local';
    return {ranks,heads:+$('heads').value,tokensPerRank,tokens:ranks*tokensPerRank,experts,
      k:+$('topk').value,backend:backend.value,type,shared:+$('shared-experts').value};
  }
  function configure(){
    if (!tokenCount.reportValidity()) return;
    updateSlots();
    const next=readConfig();
    const first=!c;
    const directionChanged=(c?.type==='expert-choice')!==(next.type==='expert-choice');
    const structure=first || directionChanged || ['ranks','tokens','experts','k'].some(k=>next[k]!==c[k]);
    const viewChanged=c?.type!==next.type || c?.heads!==next.heads;
    c=next;
    if (structure || viewChanged) {
      head=first?initial.head:0;
      pinned=first?initial.trace:null;
      trace=null;
      document.querySelector('.diagram-scroll').scrollTop=0;
      buildHeadNav();
    }
    if (structure) {
      if ($('preset').value==='custom') $('preset').value='random';
      loadPreset(first?initial.edits:null);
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
    const choice=c.type==='expert-choice';
    const owner=choice?`Expert ${i}`:`Token ${i}`;
    const weight=draft?.[i][j].w ?? Number(slot.w.toFixed(6));
    return `<td>
      <input type="number" min="0" max="${(choice?c.tokens:c.experts)-1}" step="1" value="${choice?slot.t:slot.e}"
          data-t="${i}" data-j="${j}" aria-label="${owner}, ${choice?'token':'expert'} ${j+1}">
      <label class="route-weight">${c.k<4?'w':''}<input type="number" min="0" ${choice?'max="1"':''} step="any"
          value="${weight}" data-weight="${i}-${j}" aria-label="${owner}, weight ${j+1}"></label>
    </td>`;
  }
  function editor(inputs=null){
    draft=inputs;
    const rows=editorRows(c,routes), n=rows.length/c.ranks;
    const hp=c.type==='multi-latent', choice=c.type==='expert-choice';
    const name=choice?'Expert':'Token', id=choice?'expert':'token';
    $('route-size').textContent=`${rows.length} × ${c.k}`;
    const headers=Array.from({length:c.k},(_,j)=>`<th scope="col">${choice?'Pick':'Top'} ${j+1}</th>`).join('');
    const label=choice?'Expert × selected token IDs':'Token × Top-k expert IDs';
    let html=`<table class="routing-table" aria-label="${label}">
      <thead><tr><th scope="col">${name}</th>${headers}</tr></thead>`;
    for(let r=0;r<c.ranks;r++){
      html+=`<tbody data-rank="${r}"><tr class="rank-heading">
        <th colspan="${c.k+1}" scope="rowgroup">${hp?'Source rank':'Rank'} ${r} · ${n} ${id}${n===1?'':'s'}</th>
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
    $('route-editor').innerHTML=html+'</table>';
    $('route-editor').classList.toggle('show-weights',$('edit-weights').checked);
    syncEditorColors();
    const range=choice?`Token IDs 0–${c.tokens-1}`:`Expert IDs 0–${c.experts-1}`;
    $('route-status').textContent=range+' · Edits apply instantly';
    $('route-status').dataset.state='valid';
  }

  function tokenCoverage() {
    const panel=$('token-coverage');
    panel.hidden=c.type!=='expert-choice';
    if (panel.hidden) {
      panel.replaceChildren();
      return;
    }
    const picks=routes.map(({length:n},t)=>
      `<button data-token="${t}" data-count="${n}" aria-pressed="false"
        aria-label="Trace token ${t}, selected by ${n} expert${n===1?'':'s'}">
        t${t}<span>×${n}</span>
      </button>`);
    panel.innerHTML=`<p>Experts per token</p><div>${picks.join('')}</div>`;
  }
  $('route-editor').addEventListener('input',applyRoutingEdit);
  $('edit-weights').addEventListener('change',()=>{
    $('route-editor').classList.toggle('show-weights',$('edit-weights').checked);
    syncUrl();
  });
  function applyRoutingEdit(){
    syncEditorColors();
    try{
      const experts=$('route-editor').querySelectorAll('[data-t]');
      const weights=$('route-editor').querySelectorAll('[data-weight]');
      const choice=c.type==='expert-choice';
      const count=choice?c.experts:c.tokens;
      const proposed=Array.from({length:count},(_,row)=>Array.from({length:c.k},(_,j)=>{
        const i=row*c.k+j;
        return {[choice?'t':'e']:experts[i].valueAsNumber,w:weights[i].valueAsNumber};
      }));
      routes=validateEditor(proposed,c);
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
    const choice=c.type==='expert-choice';
    const hints=choice?{
      random:'Each expert picks its highest-scoring tokens across all ranks.',
      balanced:'Cyclic token IDs · Seed controls weights.',
      local:'Prefer tokens on the same rank · Seed controls weights.',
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
    $('route-hint').textContent=hints[preset];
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
      button.title=`Edit routing for head ${h} on rank ${headRank(c,h)}`;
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
    viewInfo();
    showTrace(null);
    MoeInspector.update({...c,head,seed},headRoutes,diagram,pinned);
    syncUrl();
  });
  function viewInfo() {
    $('line-legend').hidden=c.ranks===1;
    const multiLatent=c.type==='multi-latent';
    $('head-nav').querySelectorAll('[data-head]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.head===head));
    const perRank=multiLatent?headsPerRank(c):0;
    $('expert-label').textContent=multiLatent?'Experts / head':'Routed experts';
    const notes={
      latent:c.ranks===1?'Down-project before reorder · Up-project after the sum':
        'Down-project before dispatch · Up-project after combine',
      'multi-latent':`${perRank} head${perRank===1?'':'s'} per rank`,
      facet:c.ranks===1?'':'Logical collectives · All tokens reach every rank'
    };
    if (c.type==='expert-choice') {
      const hits=routes.filter(row=>row.length).length;
      notes[c.type]=`${c.k} token${c.k===1?'':'s'} per expert · ${hits}/${c.tokens} tokens selected`;
    }
    if (multiLatent && c.shared) notes[c.type]+=' · Optional shared branch at model width';
    $('view-note').textContent=notes[c.type] || '';
    $('view-note').hidden=!notes[c.type];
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
    $('route-editor').querySelectorAll('[data-t]').forEach(el => {
      const e=c.type==='expert-choice'?+el.dataset.t:el.valueAsNumber;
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
      if (!routes[t].length) return `t${t} · No routed expert · ${c.shared?'S0 (local) only':'Routed output = 0'}`;
      const shared=c.shared?' + S0 (local)':'';
      if (c.type==='multi-latent') {
        const heads=trace.h==null?headRoutes.keys():[trace.h];
        const paths=Array.from(heads,h=>{
          const terms=headRoutes[h][t].map(({e,w})=>`${Number(w.toFixed(3))} × E${e}`);
          return `H${h} on R${headRank(c,h)} → ${terms.join(' + ')}`;
        });
        if (c.shared) paths.push('After concat + projection → Add S0 (local)');
        return `t${t} from R${Math.floor(t/c.tokensPerRank)} · ${paths.join(' · ')}`;
      }
      const targets = routes[t].map(({e,w}) =>
        `E${e} (R${Math.floor(e*c.ranks/c.experts)}) × ${Number(w.toFixed(3))}`).join(' + ');
      const routed=c.type==='latent'?`Up(${targets})`:targets;
      return `t${t} · R${Math.floor(t/c.tokensPerRank)} → ${routed}${shared}`;
    }
    if (trace?.e != null) {
      const e = trace.e;
      const h=trace.h;
      const table=h==null?routes:headRoutes[h];
      const tokens=table.flatMap((row,t)=>row.some(x=>x.e===e)?[`t${t}`]:[]);
      const rank=h==null?Math.floor(e*c.ranks/c.experts):headRank(c,h);
      return `${h==null?'':'Head '+h+' · '}E${e} · Rank ${rank} · ${tokens.length ? tokens.join(', ') : 'No tokens'}`;
    }
    return 'Select an operation to see its lines and PyTorch code, a line to highlight both ends, or a token to trace its path.';
  }

  function highlight() {
    diagram.highlight(trace,pinned);
    $('clear-trace').hidden=!pinned;
    const edge=diagram.edges.get(trace?.edge);
    const active=(traceHead(trace)??head)===head;
    const focusedToken=active?(edge?.t ?? trace?.t):null;
    const rows=active?(edge?.rows || diagram.details.get(trace?.block)?.rows || []):[];
    const branches=edge?.branch ? [edge.branch] : rows.flatMap(p=>p.branches);
    const matches=(t,e)=>branches.some(a=>(t==null || a.t===t) && a.e===e);
    const choice=c.type==='expert-choice';
    $('route-editor').querySelectorAll('.route-row').forEach((row,i)=>{
      const focused=choice?trace?.e===i:focusedToken===i || rows.some(p=>p.t===i);
      row.classList.toggle('highlight',focused);
      row.querySelector('button').setAttribute('aria-pressed',active && (choice?pinned?.e:pinned?.t)===i);
      row.querySelectorAll('[data-t]').forEach((input,j)=>{
        const t=choice?input.valueAsNumber:i, e=choice?i:routes[i][j].e;
        input.classList.toggle('highlight',active && (focusedToken===t || trace?.e===e || matches(t,e)));
      });
    });
    if (choice) $('token-coverage').querySelectorAll('button').forEach((button,t)=>{
      button.classList.toggle('highlight',focusedToken===t || rows.some(p=>p.t===t) || routes[t].some(a=>a.e===trace?.e));
      button.setAttribute('aria-pressed',pinned?.t===t);
    });
    $('trace-info').textContent=traceText();
  }

  function showTrace(next) {
    trace = next;
    highlight();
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
    viewInfo();
    tokenCoverage();
    diagram=drawDiagram($('diagram'),$('diagram-heading'),c,c.type==='multi-latent'?headRoutes:routes);
    if ((pinned?.block && !diagram.details.has(pinned.block)) ||
        (pinned?.edge && !diagram.edges.has(pinned.edge)) ||
        (pinned?.operation && !diagram.operations.has(pinned.operation))) pinned=null;
    showTrace(pinned);
    MoeInspector.update({...c,head,seed},headRoutes,diagram,pinned);
    if (first && initial.code) MoeInspector.open(initial.code,initial.view);
    syncUrl();
  }

  for(const id of ['moe-type','heads','experts']) $(id).addEventListener('change',updateOptions);
  $('topk').addEventListener('change',()=>{
    if (c.type==='expert-choice') capacity=+$('topk').value;
    else preferredK=+$('topk').value;
  });
  const tokenCount=$('tokens-per-rank');
  tokenCount.addEventListener('input',()=>{
    if (tokenCount.validity.valid && tokenCount.valueAsNumber!==c.tokensPerRank) configure();
  });
  tokenCount.addEventListener('change',()=>{
    if (tokenCount.valueAsNumber!==c.tokensPerRank) configure();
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
  for(const id of ['moe-type','heads','ranks','experts','shared-experts','topk','backend']) {
    $(id).addEventListener('change',configure);
  }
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
