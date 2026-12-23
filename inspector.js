const MoeInspector = (() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const panel=$('code-panel');
  let example, diagram, config, tables, active, focus;
  let view='stage', dismissed=false;
  const rankList=peers=>`[R${peers.join(', R')}]`;

  function show(open) {
    panel.hidden=!open;
    $('toggle-code').setAttribute('aria-expanded',open);
    if (open) render();
  }

  // Only color Python tokens. Route values and comments stay plain text.
  function highlight(source) {
    const fragment=document.createDocumentFragment();
    const token=/#.*|f?"[^"]*"|\b(?:def|for|in|import|as|return|if|else|from|raise|assert|True|False|None)\b|\b\d+(?:\.\d+)?\b|\b\w+(?=\()/g;
    source.split('\n').forEach((line,i)=>{
      if (i) fragment.append('\n');
      const row=document.createElement('span');
      row.className='py-line';
      if (line.trimStart().startsWith('weighted =')) row.classList.add('py-weight');
      let cursor=0;
      for (const match of line.matchAll(token)) {
        const word=match[0];
        const part=document.createElement('span');
        part.className=word[0]==='#'?'py-comment':word.includes('"')?'py-string':
          /^\d/.test(word)?'py-number':line[match.index+word.length]==='('?'py-call':'py-key';
        part.textContent=word;
        row.append(line.slice(cursor,match.index),part);
        cursor=match.index+word.length;
      }
      row.append(line.slice(cursor));
      fragment.append(row);
    });
    $('code-source').replaceChildren(fragment);
  }

  function details() {
    const edge=diagram.edges.get(focus?.edge);
    const packet=(edge?.rows || diagram.details.get(focus?.block)?.rows)?.[0];
    // Inspect the traced head without changing which table the Router edits.
    const h=focus?.h ?? packet?.head ?? config.head;
    const routes=tables[h];
    const head=config.type==='multi-latent'?`Head ${h} · `:'';
    if (view==='router' && config.type==='expert-choice') {
      return 'Each expert selects across all ranks. Fixed or edited picks replay directly. Selected scores keep their original scale.';
    }
    if (view==='router') return 'The full script uses these expert IDs and normalized weights from the last valid edit.';
    const deep=config.backend==='deepep', joint=MoeModel.jointDispatch(config);
    const note=deep?'Gloo simulates Flex routing on CPU without DeepEP kernels.':'';
    const expertRank=edge?.rank ?? edge?.src ?? packet?.dst;
    const tpGroup=view==='stage' && expertRank!=null && config.tp>1?
      rankList(MoeModel.tpPeers(config,Math.floor(expertRank/config.tp))):'';
    const separate=config.tp>1?`TP AllGather collects inputs${tpGroup?' on '+tpGroup:''}. ReduceScatter sums partial outputs and restores the sequence shards.`:'';
    const scope=`EP × TP group (${config.ranks*config.tp} ranks)`;
    const tp=joint?(deep?
      `${scope} · Flex dispatch targets all shards of each selected expert. Combine sums their weighted outputs at the token owner.`:
      `${scope} · AllGather collects all tokens. ReduceScatter sums weighted outputs from every expert shard.`):separate;
    if (view==='full') return [tp,joint && config.shared?'S0 uses separate TP collectives.':'',note].filter(Boolean).join(' ');
    if (active==='tp-gather' || active==='tp-scatter') {
      const group=tpGroup?`TP group ${tpGroup}`:`Each TP group (${config.tp} ranks)`;
      const wire=edge?.branches?` · R${edge.src} → R${edge.dst} · ${edge.branches.length} rows`:'';
      const help=active==='tp-gather'?'Gather variable-length expert batches in TP rank order. Padding is omitted from the diagram.':
        'Sum matching partial outputs and restore local rows before applying routing weights.';
      return `${group}${wire} · ${help}`;
    }
    if (active==='shared') {
      const n=config.tokensPerRank;
      return `S0 · ${n} full-width token${n===1?'':'s'} per rank · ${separate || 'No Top-k weights or cross-rank transfers'}`;
    }
    if (active==='add') {
      if (config.type==='multi-latent') return 'Add S0 once per original token after concatenating and projecting all heads.';
      if (config.backend==='allgather') return 'Add S0 on the original rank after ReduceScatter to avoid counting it once per rank.';
      if (config.type==='latent') return 'Add S0 after the routed result is projected back to model width.';
      return 'Add the routed and shared outputs for each token on its original rank.';
    }
    if (active==='head-send' || active==='head-return') {
      const localHeads=MoeModel.headsPerRank(config);
      const n=config.tokensPerRank*localHeads;
      const back=active==='head-return';
      const source=packet?`R${packet.src}`:'Source ranks';
      const target=packet?`Head ${packet.head} on R${packet.dst}`:'Head ranks';
      const direction=back?`${target} → ${source}`:`${source} → ${target}`;
      const size=localHeads===1?String(n):`${localHeads} heads × ${config.tokensPerRank} tokens = ${n}`;
      const group=config.tp>1 && packet?` · HP group ${rankList(MoeModel.routePeers(config,packet.src%config.tp))}`:'';
      return `${direction}${group} · ${size} sub-token${n===1?'':'s'} per peer · Equal splits for every Top-k`;
    }
    if (active==='send-split' || active==='return-split') {
      const back=active==='return-split';
      if (!packet && config.tp>1) {
        return `Each EP group exchanges rows across ${config.ranks} ranks at a fixed TP index. Select a transfer to inspect its split sizes.`;
      }
      const rank=packet?.src ?? 0;
      const peers=MoeModel.routePeers(config,rank%config.tp);
      const group=config.tp>1?` · EP group ${rankList(peers)}`:'';
      const {send,receive}=MoeExchange.splitsForRank(back?diagram.returnSplitSizes:diagram.splitSizes,rank,peers);
      return `${head}Rank ${rank}${group} · send [${send.join(', ')}] → receive [${receive.join(', ')}] · rows per peer`;
    }
    if (active==='experts') {
      const t=focus?.t ?? packet?.t ?? routes.findIndex(row=>row.some(a=>a.e===focus?.e));
      if (t<0 && focus?.e!=null) return `${head}E${focus.e} received no tokens.`;
      const index=t<0?0:t;
      const latent=config.type==='latent';
      const suffix=head?MoeModel.headSuffix(h):'';
      const input=(latent||head?'z':'t')+index+suffix;
      if (!routes[index].length) return `y${index} = ${config.shared?'S0(t'+index+')':'0'} · No routed expert selected this token.`;
      const terms=routes[index].map(a=>`${Number(a.w.toPrecision(4))} × E${a.e}(${input})`).join(' + ');
      if (head) {
        const add=config.shared?' · Add S0 once after concat + projection.':'';
        return `${head}y${index}${suffix} = ${terms}${add}${tp?' · '+tp:''}`;
      }
      const routed=latent?`Up(${terms})`:terms;
      const shared=config.shared?` + S0(t${index})`:'';
      return [`y${index} = ${routed}${shared}`,tp,note].filter(Boolean).join(' · ');
    }
    return [joint?tp:'',note].filter(Boolean).join(' ');
  }

  function render(reset=true) {
    if (panel.hidden) return;
    const full=view==='full';
    const step=full?example:example.stages.get(view==='router'?'router':active);
    $('code-title').textContent=full?example.filename:step.title;
    $('copy-code').title=full?'Copy the runnable script':'Copy the selected excerpt';
    $('code-tabs').querySelectorAll('button').forEach(button=>{
      button.setAttribute('aria-pressed',button.dataset.view===view);
    });
    panel.classList.toggle('full-script',full);
    const note=details();
    $('code-note').textContent=note;
    $('code-note').hidden=!note;
    $('run-mode').textContent=config.ranks*config.tp===1?'CPU · BF16':'CPU · Gloo · BF16';
    $('run-command').textContent=example.command;
    if ($('code-source').textContent!==step.source) highlight(step.source);
    if (reset) $('code-scroll').scrollTo(0,0);
  }

  function stageFor(trace) {
    if (trace?.operation) return trace.operation;
    if (trace?.e!=null || trace?.t!=null) return 'experts';
    if (trace?.block) {
      const key=trace.block;
      const stage=diagram.details.get(key)?.stage;
      if (stage) return stage;
      if (config.type==='multi-latent') return key.startsWith('c')?'head-return':'head-send';
      if (key.startsWith('fork-')) return config.backend==='allgather'?'gather':'dispatch';
      if (key.startsWith('merge-')) return config.backend==='allgather'?'unpermute-sum':'combine';
      return key.startsWith('c')?'return-split':'send-split';
    }
    const kind=diagram.edges.get(trace?.edge)?.kind;
    if (kind?.startsWith('shared-')) return 'shared';
    if (kind==='expert-in' || kind==='expert-out') return 'experts';
    if (kind==='sum') return 'unpermute-sum';
    if (config.backend==='allgather') return ({dispatch:'gather',reduce:'unpermute-sum',combine:'scatter'})[kind] || kind;
    if (kind==='reorder' && (config.ranks===1 || config.type==='multi-latent')) return 'permute';
    if (kind==='expand') return 'dispatch';
    if (kind==='reduce') return 'combine';
    return kind;
  }

  function update(c,headRoutes,flow,pinned) {
    config=c;
    tables=headRoutes;
    diagram=flow;
    example=MoeExchange.program(c,headRoutes);
    focus=pinned;
    const next=stageFor(pinned) ?? active;
    active=example.stages.has(next)?next:'experts';
    render(false);
  }

  function select(trace) {
    focus=trace;
    const stage=stageFor(trace);
    if (!example.stages.has(stage)) return;
    active=stage;
    view='stage';
    // A deliberate close keeps the full canvas available during tracing.
    if (trace.operation && !dismissed) show(true);
    else render();
  }

  function toggle() {
    dismissed=!panel.hidden;
    show(!dismissed);
    panel.dispatchEvent(new Event('viewchange'));
  }
  $('toggle-code').addEventListener('click',toggle);
  $('close-code').addEventListener('click',()=>{
    toggle();
    $('toggle-code').focus({preventScroll:true});
  });
  $('code-tabs').addEventListener('click',event=>{
    if (!event.target.dataset.view) return;
    view=event.target.dataset.view;
    render();
    panel.dispatchEvent(new Event('viewchange'));
  });

  function copyButton(id,target) {
    const button=$(id), label=button.textContent;
    let timer;
    button.addEventListener('click',async()=>{
      try {
        await navigator.clipboard.writeText($(target).textContent);
        button.textContent='Copied';
      } catch {
        // A local file or non-secure origin can lack clipboard permission.
        const range=document.createRange();
        range.selectNodeContents($(target));
        const selection=window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent='Use Ctrl/Cmd + C';
      }
      clearTimeout(timer);
      timer=setTimeout(()=>{button.textContent=label;},1800);
    });
  }
  copyButton('copy-code','code-source');
  copyButton('copy-command','run-command');
  $('save-code').addEventListener('click',()=>{
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob([example.source],{type:'text/x-python;charset=utf-8'}));
    link.download=example.filename;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),10000);
  });
  function snapshot() {
    return panel.hidden?null:{stage:active,view};
  }
  function open(stage,tab) {
    if (!example.stages.has(stage)) return;
    active=stage;
    view=tab;
    show(true);
  }
  return {update,select,snapshot,open};
})();
