(() => {
  'use strict';
  const {expertOptions, topKOptions, rankOptions, routesFor, validateRoutes, headCount, headsPerRank, headRank} = MoeModel;
  const {drawDiagram, palette} = MoeDiagram;

  const $=id=>document.getElementById(id);
  let c, routes, diagram, headRoutes;
  let head=0, previousBackend='a2a';
  let pinned=null, trace=null;
  const initial=MoeShare.read(location.href);
  $('moe-type').value=initial.type;
  $('heads').value=initial.heads;
  $('tokens-per-rank').value=initial.tokensPerRank;
  $('backend').value=initial.backend;
  $('preset').value=initial.preset;
  $('edit-weights').checked=initial.weights;
  let seed=initial.seed;
  let preferredK=initial.k;
  let basePreset=initial.preset, draft=null;
  const selections={
    ep:{ranks:initial.ep,experts:8},
    hp:{ranks:initial.hp,experts:4}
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
    setOptions('topk',topKOptions(experts),Math.min(preferredK,experts));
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
      k:+$('topk').value,backend:backend.value,type};
  }
  function configure(){
    const next=readConfig();
    if(!Number.isInteger(next.tokensPerRank)||next.tokensPerRank<1||next.tokensPerRank>16){$('tokens-per-rank').setCustomValidity('Enter an integer from 1 to 16.');$('tokens-per-rank').reportValidity();return;}
    $('tokens-per-rank').setCustomValidity('');
    const first=!c;
    const structure=first||['ranks','tokens','experts','k'].some(k=>next[k]!==c[k]);
    const typeChanged=c?.type!==next.type;
    const changedHeads=c?.heads!==next.heads;
    c=next;
    if (structure || typeChanged || changedHeads) {
      head=first?initial.head:0;
      pinned=first?initial.trace:null;
      trace=null;
      document.querySelector('.diagram-scroll').scrollTop=0;
      buildHeadNav();
    }
    if (structure) {
      if ($('preset').value==='custom') $('preset').value='random';
      loadPreset(first?initial.edits:null);
    } else if (typeChanged || changedHeads) {
      // Preserve live edits to existing heads when the head count changes.
      if (c.type==='multi-latent') headRoutes=makeTables(headRoutes);
      routes=headRoutes[head];
      updateHint();
      editor();
    }
    rebuild(first);
  }
  function editor(inputs=null){
    draft=inputs;
    $('route-size').textContent=`${c.tokens} × ${c.k}`;
    let html=`<table class="routing-table" aria-label="Token × Top-k expert IDs"><thead><tr><th scope="col">Token</th>${Array.from({length:c.k},(_,j)=>`<th scope="col">Top ${j+1}</th>`).join('')}</tr></thead>`;
    for(let r=0;r<c.ranks;r++){
      html+=`<tbody data-rank="${r}"><tr class="rank-heading"><th colspan="${c.k+1}" scope="rowgroup">${c.type==='multi-latent'?'Source rank':'Rank'} ${r} · ${c.tokensPerRank} ${c.tokensPerRank===1?'token':'tokens'}</th></tr>`;
      for(let i=0;i<c.tokensPerRank;i++){
        const t=r*c.tokensPerRank+i;
        html+=`<tr class="route-row"><th scope="row"><button data-token="${t}" data-h="${c.type==='multi-latent'?head:''}" aria-label="Trace token ${t}" aria-pressed="false">t${t}</button></th>${routes[t].map((x,j)=>`<td><input type="number" min="0" max="${c.experts-1}" step="1" value="${x.e}" data-t="${t}" data-j="${j}" aria-label="Token ${t}, expert ${j+1}"><label class="route-weight">${c.k<4?'w':''}<input type="number" min="0" step="any" value="${draft?.[t][j].w ?? Number(x.w.toFixed(6))}" data-weight="${t}-${j}" aria-label="Token ${t}, weight ${j+1}"></label></td>`).join('')}</tr>`;
      }
      html+='</tbody>';
    }
    $('route-editor').innerHTML=html+'</table>';
    $('route-editor').classList.toggle('show-weights',$('edit-weights').checked);
    syncEditorColors();
    $('route-status').textContent=`Expert IDs 0–${c.experts-1} · Edits apply instantly`;
    $('route-status').dataset.state='valid';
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
      const proposed=routes.map((row,t)=>row.map((_,j)=>{
        const i=t*c.k+j;
        return {e:experts[i].valueAsNumber,w:weights[i].valueAsNumber};
      }));
      routes=validateRoutes(proposed,c);
      draft=proposed;
      headRoutes[head]=routes;
      $('preset').value='custom';
      updateHint();
      $('route-status').textContent='Live routing · Weights normalized per token';
      $('route-status').dataset.state='valid';
    }catch(e){
      $('route-status').textContent=`${e.message} Showing the last valid routing.`;
      $('route-status').dataset.state='invalid';
      return;
    }
    rebuild();
  }
  function updateHint(){
    const hints={
      random:'One seed controls both routes and weights.',
      balanced:'Cyclic expert IDs · Seed controls weights.',
      local:c.type==='multi-latent'?'IDs by source · Seed controls weights.':'Local expert IDs · Seed controls weights.',
      hot:'Fixed experts · Seed controls weights.',
      custom:'Use distinct expert IDs for each token.'
    };
    const preset=$('preset').value;
    $('route-hint').textContent=hints[preset];
    $('random-routes').title=['random','custom'].includes(preset)?
      'Generate new routes and weights':'Change the seed and weights, keeping expert IDs fixed';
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
    MoeInspector.update({...c,head},headRoutes,diagram,pinned);
    syncUrl();
  });
  function viewInfo() {
    $('line-legend').hidden=c.ranks===1;
    const multiLatent=c.type==='multi-latent';
    $('head-nav').querySelectorAll('[data-head]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.head===head));
    const perRank=multiLatent?headsPerRank(c):0;
    $('expert-label').textContent=multiLatent?'Experts / head':'Experts';
    const notes={
      latent:c.ranks===1?'Down-project before reorder · Up-project after the sum':
        'Down-project before dispatch · Up-project after combine',
      'multi-latent':`${perRank} head${perRank===1?'':'s'} per rank`,
      facet:c.ranks===1?'':'Logical collectives · All tokens reach every rank'
    };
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
      el.style.setProperty('--expert', palette[el.valueAsNumber] || '#94a3b8');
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
      if (c.type==='multi-latent') {
        const heads=trace.h==null?headRoutes.keys():[trace.h];
        const paths=Array.from(heads,h=>{
          const terms=headRoutes[h][t].map(({e,w})=>`${Number(w.toFixed(3))} × E${e}`);
          return `H${h} on R${MoeModel.headRank(c,h)} → ${terms.join(' + ')}`;
        });
        return `t${t} from R${Math.floor(t/c.tokensPerRank)} · ${paths.join(' · ')}`;
      }
      const targets = routes[t].map(({e,w}) =>
        `E${e} (R${Math.floor(e*c.ranks/c.experts)}) × ${Number(w.toFixed(3))}`);
      return `t${t} · R${Math.floor(t/c.tokensPerRank)} → ${targets.join(' + ')}`;
    }
    if (trace?.e != null) {
      const e = trace.e;
      const h=trace.h;
      const table=h==null?routes:headRoutes[h];
      const tokens=table.flatMap((row,t)=>row.some(x=>x.e===e)?[`t${t}`]:[]);
      const rank=h==null?Math.floor(e*c.ranks/c.experts):MoeModel.headRank(c,h);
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
    $('route-editor').querySelectorAll('.route-row').forEach((row,t)=>{
      row.classList.toggle('highlight',focusedToken===t || rows.some(p=>p.t===t));
      row.querySelector('button').setAttribute('aria-pressed',active && pinned?.t===t);
      row.querySelectorAll('[data-t]').forEach((input,j)=>{
        input.classList.toggle('highlight',active && (focusedToken===t || trace?.e===routes[t][j].e || matches(t,routes[t][j].e)));
      });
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
  const sameTarget=(a,b)=>a?.h===b?.h && a?.e===b?.e && a?.t===b?.t && a?.block===b?.block && a?.edge===b?.edge && a?.operation===b?.operation;
  function toggleTrace(next) {
    pinned=sameTarget(pinned,next) ? null : next;
    showTrace(pinned);
    MoeInspector.select(pinned);
    syncUrl();
  }
  for (const id of ['diagram','diagram-heading','route-editor']) {
    const root=$(id);
    root.addEventListener('click',event=>{
      const next=targetOf(event);
      if (next || id!=='route-editor') toggleTrace(next);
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
    diagram=drawDiagram($('diagram'),$('diagram-heading'),c,c.type==='multi-latent'?headRoutes:routes);
    if ((pinned?.block && !diagram.details.has(pinned.block)) ||
        (pinned?.edge && !diagram.edges.has(pinned.edge)) ||
        (pinned?.operation && !diagram.operations.has(pinned.operation))) pinned=null;
    trace=pinned;
    highlight();
    MoeInspector.update({...c,head},headRoutes,diagram,pinned);
    if (first && initial.code) MoeInspector.open(initial.code,initial.view);
    syncUrl();
  }

  for(const id of ['moe-type','heads','experts']) $(id).addEventListener('change',updateOptions);
  $('topk').addEventListener('change',()=>{preferredK=+$('topk').value;});
  const tokenCount=$('tokens-per-rank');
  tokenCount.addEventListener('input',()=>{
    tokenCount.setCustomValidity('');
    if (tokenCount.value && tokenCount.validity.valid && tokenCount.valueAsNumber!==c.tokensPerRank) configure();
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
  for(const id of ['moe-type','heads','ranks','experts','topk','backend']) {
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
