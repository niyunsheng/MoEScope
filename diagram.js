const MoeDiagram = (() => {
  'use strict';
  const {columns, halfWidths, expertX, cellRadius, forkX, mergeX, top, gap, makeFlow, connections} = MoeFlow;
  const {localStageNames:{gather,gatherSum},summedToken}=MoeModel;
  const {tokenCell,tokenLabel:tokenName}=MoeBuffers;

  // The router and diagram use the same color for each expert ID.
  const palette = [
    '#2874cf', '#068579', '#8854ca', '#ce6825',
    '#cc4774', '#0082a6', '#698827', '#565ac7',
    '#ac4b2d', '#298951', '#b840ad', '#8a6b1b',
    '#575f74', '#ab3449', '#526c9a', '#895567'
  ];
  const expertName = e => `E${e}`;
  const expertLabel=expert=>expertName(expert.e)+(expert.head==null?'':MoeModel.headSuffix(expert.head));
  const expertTitle = expert => `${expertLabel(expert)} · Rank ${expert.rank} · ${expert.members.map(a=>tokenName(a.t)).join(', ') || 'Idle'}`;

  function describe(edge,details,c) {
    const {kind,rows,branch:a}=edge;
    if (edge.tokens) {
      const names=edge.tokens.map(({t})=>tokenName(t)).join(', ');
      const operation=kind==='shared-in'?'Shared expert · Full-width inputs':'Shared expert · S0 outputs → Add';
      return {title:`${operation} · R${edge.rank} · ${names} · Local`,rows};
    }
    if (kind==='add') return {title:`Add · t${edge.t} · Routed output + shared output`,rows};
    if (edge.t!=null) {
      const token=tokenName(edge.t);
      const title=kind==='project'?`Down-projection · ${token} → latent vector`:
        `Up-projection · Restore ${token} to the model width`;
      return {title,rows};
    }
    if (edge.splitKey) {
      const split=details.get(edge.splitKey);
      return {...split,title:`All-to-All · ${split.title}`};
    }
    const p=rows[0];
    if (kind==='sum' && !a) {
      return {title:`${gatherSum} · R${p.dst} · Add the partial sum from R${p.src} to ${tokenName(p.t)}`,rows};
    }
    if (kind==='sum') {
      const where=p.head==null?`R${p.src}`:`Head ${p.head} · R${p.dst}`;
      const label=tokenName(p.t,false,p.head);
      return {title:`${gatherSum} · ${where} · Add the weighted E${a.e} output to ${summedToken(label)}`,rows};
    }
    if (p.head!=null) {
      const where=`Head ${p.head} · R${p.dst}`;
      const titles={
        project:`Project + split · t${p.t} on R${p.src} → head ${p.head}`,
        reconstruct:`Concat + projection · Head ${p.head} → t${p.t} on R${p.src}`,
        reorder:`${gather} · ${where} · t${p.t} → E${a?.e} row ${a?.expertRow}`
      };
      if (titles[kind]) return {title:titles[kind],rows};
    }
    if (kind==='dispatch' || kind==='combine') {
      const back=kind==='combine';
      const [from,to]=back?[p.dst,p.src]:[p.src,p.dst];
      const group=p.branches.map(b=>back?`E${b.e} (w=${Number(b.w.toFixed(3))})`:`E${b.e}`).join(' + ');
      const allgather=c.backend==='allgather';
      const name=allgather?(back?'ReduceScatter':'AllGather'):`DeepEP ${kind}`;
      const title=`${name} · t${p.t} · R${from} → R${to} · ${group || 'No local expert'}`;
      const range=allgather?(back?(group?'Weighted partial sum':'Zero contribution'):'One copy per rank'):
        back?'1 partial sum':p.junction?`1 payload → ${p.branches.length} expert rows`:'1 payload';
      const info={title,range,local:!edge.remote,rows};
      if (p.junction) details.set(back?edge.from:edge.to,info);
      return info;
    }
    const token=`t${a.t}`, expert=`E${a.e}`;
    const batch=`${a.head==null?'':'H'+a.head+' · '}${expert} row ${a.expertRow}`;
    const send=`send[${p.sendIndex}]`, recv=`recv[${p.recvIndex}]`;
    const branch=`${token} · ${expert}`;
    const weight=Number(a.w.toFixed(3));
    const local={
      expand:`${gather} · R${p.dst} · ${token} → ${batch}`,
      reduce:`${gatherSum} · R${p.dst} · Add the weighted output of ${batch} to ${summedToken(token)}`,
      reorder:c.ranks===1 ? `${gather} · ${token} → ${batch}` :
        `${gather} · R${p.src} · ${token} → ${send} · ${expert} on R${p.dst}`,
      permute:c.backend==='allgather'?`${gather} · R${p.dst} · X[${a.t}] → ${batch}`:
        `${gather} · R${p.dst} · ${branch} · ${recv} → ${batch}`,
      'expert-in':`Expert input · R${p.dst} · ${token} → ${batch}`,
      'expert-out':`Expert output · R${p.dst} · ${weight} × ${batch} → ${token}`,
      'local-sum':`${gatherSum} · R${p.dst} · Add the weighted output of ${batch} to ${summedToken(token)}`
    };
    return {title:local[kind],rows};
  }

  function wirePath(edge) {
    const {kind,x1,y1,x2,y2}=edge;
    const start=`M${x1} ${y1} `;
    if (kind==='shared-in') return start+`V${y2+14} Q${x1} ${y2} ${x1+14} ${y2} H${x2}`;
    if (kind==='shared-out') return start+`H${x2-14} Q${x2} ${y1} ${x2} ${y1+14} V${y2}`;
    return start+(edge.segments || [edge]).map(s=>{
      const mid=(s.x1+s.x2)/2;
      return `C${mid} ${s.y1} ${mid} ${s.y2} ${s.x2} ${s.y2}`;
    }).join(' ');
  }

  function wire(edge) {
    const {id,kind,x2,y2,remote,branch,info}=edge;
    const head=edge.rows[0]?.head;
    let type='';
    if (edge.tokens || kind==='add') type='shared-link';
    else if (edge.splitKey) type='split-link';
    else if (!branch && head!=null) type=`head-link h${head}`;
    else if (!branch && edge.t==null) type='payload-link';
    const color=branch?`style="--wire:${palette[branch.e]}"`:'';
    // The wider, continuous hit path also covers the gaps of a dashed line.
    const d=wirePath(edge);
    return `<g class="edge ${kind} ${remote?'remote':'local'} ${type}"
        data-edge="${id}" data-from="${edge.from}" data-to="${edge.to}" ${color}
        role="button" tabindex="0" aria-pressed="false" aria-label="${info.title}">
      <path class="edge-hit" d="${d}"/>
      <path class="edge-line" d="${d}"/>
      ${kind==='shared-out'?`<polyline points="${x2-3},${y2-7} ${x2},${y2-2} ${x2+3},${y2-7}"/>`:''}
      ${edge.splitKey || kind==='shared-in'?`<polyline points="${x2-7},${y2-3} ${x2-2},${y2} ${x2-7},${y2+3}"/>`:''}
    </g>`;
  }

  function junctions(flow,details) {
    return flow.packets.filter(p=>p.junction).map(p=>{
      const {y,compact,half}=p.junction;
      return [false,true].map(back=>{
        const kind=back?'merge':'fork';
        const id=kind+'-'+p.key;
        const title=details.get(id).title;
        const unused=flow.allgather && !p.branches.length;
        const token=tokenName(p.t,flow.margin);
        const label=unused && back?'0':compact?(back?'Σ':''):back?summedToken(token):token;
        const h=compact?8:18;
        return `<g class="intermediate-token junction ${kind}${unused?' unused':''}${compact?' compact':''}" data-node="${id}" data-info="${id}"
            role="button" tabindex="0" aria-pressed="false" aria-label="Trace ${title}"
            transform="translate(${back?mergeX:forkX} ${y})">
          <title>${title}</title>
          ${tokenCell(label,h,half,compact)}
        </g>`;
      }).join('');
    }).join('');
  }

  function sharedNodes({input,shared}) {
    const {groups,half,addX}=shared;
    return groups.map(({rank,y,start,end,tokens})=>{
      const label=`Shared expert S0 · R${rank} · ${tokens.length} local token${tokens.length===1?'':'s'}`;
      const frame=(key,x,halfWidth)=>`<rect class="shared-frame" data-node="shared-${key}-${rank}"
        x="${x-halfWidth}" y="${start}" width="${halfWidth*2}" height="${end-start}" rx="9"/>`;
      return `${frame('input',input,24)}${frame('add',addX,10)}
        <g class="shared-bank" transform="translate(${expertX} ${y})" data-node="shared-${rank}"
            data-operation="shared" role="button" aria-label="${label}" tabindex="0" aria-pressed="false">
          <title>${label}</title>
          <rect class="op-hit" x="${-half}" y="-15" width="${2*half}" height="30" rx="7"/>
          <text x="-15" y="4">Shared expert</text>
          <rect class="shared-chip" x="${half-33}" y="-10" width="24" height="20" rx="4"/>
          <text class="shared-id" x="${half-21}" y="3.5">S0</text>
        </g>`;
    }).join('');
  }

  function tokenNode(token,output,flow) {
    const {margin,shared}=flow;
    const {y,t,src}=token;
    const x=columns[output?8:0], key=(output?'out-':'in-')+t;
    const label=tokenName(t);
    const missed=token.hits===0;
    const info=missed?' · No routed expert':flow.choice?` · Selected by ${token.hits} expert${token.hits===1?'':'s'}`:'';
    function cell(cx,node,text,intermediate=false) {
      return `<g class="endpoint ${output?'output':'input'}${intermediate?' intermediate-token':''}${missed?' unselected':''}"
          data-token="${t}" data-node="${node}" transform="translate(${cx} ${y})"
          role="button" tabindex="0" aria-label="Trace token ${t} from rank ${src}${info}" aria-pressed="false">
          <title>Trace ${label} · Rank ${src}${info}</title>
          ${intermediate?tokenCell(text,18,19):`<rect x="-19" y="-12" width="38" height="24" rx="7"/><text y="4">${text}</text>`}
        </g>`;
    }
    const node=flow.prefix+key;
    const display=(name,summed)=>summed?(missed?'0':summedToken(name)):name;
    const projected=margin?cell(x,key,display(tokenName(t,true),output),true):'';
    const raw=cell(output?flow.output:flow.input,node,display(label,output && !margin && !flow.hp),output && !!shared);
    if (output && shared) {
      const plus=`<g class="shared-plus" transform="translate(${shared.addX} ${y})"
          data-operation="add" data-node="add-${t}" role="button" tabindex="0"
          aria-label="Add shared and routed outputs for ${label}" aria-pressed="false">
        <rect class="op-hit" x="-9" y="-9" width="18" height="18" rx="6"/>
        <path d="M-5 0 H5 M0 -5 V5"/>
      </g>`;
      return projected+raw+plus+cell(flow.output+shared.extra,'result-'+t,label);
    }
    return raw+projected;
  }

  function batchNode(expert,output,flow) {
    const {e,top,height,members,summary,start}=expert;
    const index=output?4:3;
    const label=output?'Output':'Input';
    const w=halfWidths[index];
    const count=members.length;
    const description=`${label} · ${expertLabel(expert)} · rows [${start}:${start+count}] · ${members.map(({t})=>tokenName(t)).join(', ')||'Idle'}`;
    const rows=!count || summary
      ? `<text y="${height/2+3.5}">${count?'×'+count:'–'}</text>`
      : members.map(a=>`<g class="intermediate-token" data-row="${a.id}" transform="translate(0 ${a.batchY-top})">
          ${tokenCell(tokenName(a.t,flow.margin,expert.head),Math.min(18,height/count-2))}
        </g>`).join('');
    return `<g class="batch ${output?'batch-out':'batch-in'}${count?'':' idle'}" data-expert="${e}"
        data-h="${expert.head??''}" data-node="${output?'bo':'bi'}-${expert.key??e}" style="--expert:${palette[e]}" transform="translate(${columns[index]} ${top})"
        role="button" tabindex="0" aria-pressed="false" aria-label="${description}">
      <title>${description}</title>
      <rect class="batch-frame" x="${-w}" width="${2*w}" height="${height}" rx="4"/>
      ${rows}
    </g>`;
  }

  function expertNode(expert,flow) {
    const {e,y,members}=expert;
    return `${batchNode(expert,false,flow)}
      <g class="expert${members.length?'':' idle'}" data-node="expert-${expert.key??e}" data-expert="${e}" data-h="${expert.head??''}" transform="translate(${expertX} ${y})"
          style="--expert:${palette[e]}" role="button" tabindex="0" aria-pressed="false" aria-label="${expertTitle(expert)}">
        <title>${expertTitle(expert)}</title>
        <rect class="card" x="${-cellRadius}" width="${cellRadius*2}" y="-16" height="32" rx="6"/>
        <text class="expert-id" y="4">${expertLabel(expert)}</text>
      </g>
      ${batchNode(expert,true,flow)}`;
  }

  function phaseSpans({hp},body=false) {
    if (hp) return [[62,expertX-46],[expertX+46,1056]];
    const inset=body?6:0;
    return [[gap(1).left+inset,gap(3).right-inset],[gap(5).left+inset,gap(8).right-inset]];
  }

  function boundaries(flow,body=false) {
    const {deep,allgather,height,shared,ranks,routedHeight,splits}=flow;
    if (body && !deep && !allgather && !splits.length) return '';
    const spans=phaseSpans(flow,body);
    const bands=!body?[{y:5,h:54}]:shared
      ?ranks.map(({routedTop})=>({y:routedTop+2,h:routedHeight-4}))
      :[{y:top+2,h:height-top-9}];
    return `<g class="boundaries" aria-hidden="true">${bands.flatMap(({y,h})=>spans.map(([x,end],i)=>{
      const selection=body && !deep?` data-phase-boundary="${i===0?'dispatch':'combine'}" hidden`:'';
      return `<rect class="${body?'api':'phase'}-boundary" x="${x}" y="${y}" width="${end-x}"
        height="${h}" rx="7"${selection}/>`;
    })).join('')}</g>`;
  }

  function heading(flow,operations,edges) {
    function button(id,name,x,y,w,kinds,description,note='',qualifier='') {
      operations.set(id,{kinds:new Set(kinds),description});
      const h=note?46:21;
      const direction={'send-split':'dispatch','return-split':'combine','head-send':'to heads','head-return':'to sources'}[id];
      const context=qualifier || direction;
      return `<g role="button" tabindex="0" data-operation="${id}" aria-pressed="false"
          aria-label="${name}${context?` (${context})`:''}"
          transform="translate(${x} ${y})">
        <rect class="op-hit" x="${-w/2}" y="-11" width="${w}" height="${h}" rx="5"/>
        <text y="4">${name}</text>
        ${note?`<text y="26" class="operations">${note}</text>`:''}
      </g>`;
    }
    const rowY=flow.localOnly?top/2:45;
    const stage=(key,name,x,width,help,qualifier)=>button(key,name,x,rowY,width,[key],help,'',qualifier);
    const [sendSpan,returnSpan]=phaseSpans(flow);
    const dispatchX=(sendSpan[0]+sendSpan[1])/2;
    const combineX=(returnSpan[0]+returnSpan[1])/2;
    const wireByKind=new Map();
    for (const edge of edges.values()) {
      if (!wireByKind.has(edge.kind)) wireByKind.set(edge.kind,edge);
    }
    const wireMid=kind=>{
      const {x1,x2}=wireByKind.get(kind);
      return (x1+x2)/2;
    };
    const experts=button('experts','Experts',expertX,21,74,['expert-in','expert-out'],
      'Experts · Multiply each expert output row by its routing weight before summing.', '× weight');
    let add='';
    if (flow.shared) {
      operations.set('shared',{kinds:new Set(['shared-in','shared-out']),
        description:'Shared expert · S0 processes each full-width token once on its original rank, independently of routing.'});
      add=button('add','Add',flow.shared.addX,31,48,['shared-out','add'],
        'Add · Sum the routed result and S0 output for each token on its original rank.');
    }
    const projection=flow.margin ? [
      button('project','Down-proj',columns[0]-flow.margin/2,rowY,92,['project'],
        'Down-projection · Project each token to a smaller latent space before routing to experts.'),
      button('reconstruct','Up-proj',columns[8]+flow.margin/2,rowY,92,['reconstruct'],
        'Up-projection · Project the combined latent result back to the model width.')
    ].join('') : '';
    function render(main,stages=[]) {
      return `<g class="heading">${main}<g class="operations">${projection}${add}${stages.join('')}</g></g>`;
    }
    function renderPhases(dispatch,combine,stages) {
      const phase=(id,label,x,{kinds,description,note='',width=84})=>
        button(id,label,x,20,width,kinds,description,note);
      return render(phase('dispatch','Dispatch',dispatchX,dispatch)+experts+
        phase('combine','Combine',combineX,combine),stages);
    }
    if (flow.hp) {
      const y=flow.localOnly?top/2:21;
      const stages=[
        button('project','Project + split',wireMid('project'),y,112,['project'],
          `Project + split · Split each projected token into ${flow.heads} equal head vectors on its source rank.`),
        flow.localOnly?'':button('head-send','All-to-All',wireMid('head-send'),y,102,['head-send'],
          'To heads · Each line carries one head block. Blocks for the same peer travel together in one All-to-All.', 'To heads'),
        button('permute',gather,wireMid('reorder'),y,116,['reorder'],
          'Gather one sub-token row per selected expert and group the rows and weights by expert.'),
        experts,
        button('unpermute-sum',gatherSum,wireMid('sum'),y,144,['sum'],
          'Gather each head’s weighted expert rows by token and sum them into one row per token.'),
        flow.localOnly?'':button('head-return','All-to-All',wireMid('head-return'),y,98,['head-return'],
          'To sources · Return one sum per token and head to its source rank in equal blocks.', 'To sources'),
        button('reconstruct','Concat + proj.',wireMid('reconstruct'),y,100,['reconstruct'],
          `Concat + projection · Join all ${flow.heads} head outputs on the original rank and project back to model width.`)
      ];
      return render(stages.join(''));
    }
    if (flow.localOnly) {
      const permute=button('permute',gather,(gap(1).left+gap(3).right)/2,rowY,116,['reorder'],
        'Gather one token row into the batch of each selected expert.');
      const output=button('unpermute-sum',gatherSum,wireMid('sum'),rowY,144,['sum'],
        'Add each weighted expert row to the output at its original token position.');
      return render(permute+experts+output);
    }
    if (flow.allgather) {
      const stages=[
        button('gather','AllGather',wireMid('dispatch'),rowY,92,['dispatch'],
          'AllGather · Every rank receives the token activations in global token order.'),
        stage('permute',gather,wireMid('permute'),116,
          'Gather the selected activation rows into batches for the local experts.'),
        button('unpermute-sum',gatherSum,wireMid('reduce'),rowY,144,['reduce'],
          'Add each weighted expert row to the partial sum at its original token position.'),
        button('scatter','ReduceScatter',wireMid('combine'),rowY,120,['combine'],
          'ReduceScatter · Sum contributions across ranks and deliver each token to its owner.')
      ];
      return renderPhases({
        kinds:['dispatch','permute'],
        description:'Dispatch · AllGather token activations and gather rows into local expert batches.'
      },{
        kinds:['reduce','combine'],
        description:'Combine · Sum weighted expert rows by token locally, then ReduceScatter the partial sums to their owners.'
      },stages);
    }
    if (flow.deep) {
      return renderPhases({
        kinds:['dispatch','expand'],width:234,note:'Send once per rank → Gather by expert',
        description:'DeepEP dispatch · Send each token once per destination rank, then gather rows for the selected local experts.'
      },{
        kinds:['reduce','combine'],width:218,note:'Sum locally → Return once',
        description:'DeepEP combine · Sum the preweighted rows on each expert rank and return one partial sum per token.'
      });
    }
    const stages=[
      stage('reorder',gather,wireMid('reorder'),116,'Gather one row per routing assignment and group the rows and weights by destination expert.','send'),
      stage('send-split','All-to-All',wireMid('send-split'),78,'Dispatch · All-to-All · Send token rows and their weights to the expert ranks using the same splits.'),
      stage('permute',gather,wireMid('permute'),116,'Group the received rows and weights by local expert.','receive'),
      stage('local-sum',gatherSum,wireMid('local-sum'),144,
        'Add the weighted expert rows by original token and rank to produce one partial sum per token.','before return'),
      stage('return-split','All-to-All',wireMid('return-split'),78,
        'Combine · All-to-All · Return one partial sum per token and contributing rank.'),
      button('unpermute-sum',gatherSum,wireMid('sum'),rowY,144,['sum'],
        'Add the returned partial sums at each original token position.','', 'after return')
    ];
    return renderPhases({
      kinds:['reorder','send-split','permute'],
      description:'Dispatch · Gather a row per routing assignment, send it with its routing weight, then group the received rows by local expert.'
    },{
      kinds:['local-sum','return-split','sum'],
      description:'Combine · Sum weighted expert rows by token, return the partial sums and add them on the original rank.'
    },stages);
  }

  function background(c,flow) {
    const {hp,width,ranks,rankHeight,margin,shared}=flow;
    const per=hp?flow.localHeads:c.experts/c.ranks;
    const labels=hp?[36,width-34]:[shared?30:36];
    const unit=hp?'H':'E';
    const lanes=ranks.map(({rank,y,mid})=>{
      const first=rank*per, last=first+per-1;
      const range=unit+first+(per>1?'–'+unit+last:'');
      const color=rank%2 ? (hp?'#f5f8fc':'#f6f8fc') : '#fbfcfe';
      return `<g class="lane" transform="translate(${-margin} 0)" data-rank="${rank}">
        <rect x="7" y="${y+2}" width="${width-14}" height="${rankHeight-4}" rx="8" fill="${color}"/>
        ${labels.map(x=>`<text x="${x}" y="${mid-4}">Rank ${rank}</text>
          <text class="sub" x="${x}" y="${mid+(hp?12:13)}">${range}</text>`).join('')}
      </g>`;
    });
    if (hp) flow.headTops.forEach((y,h)=>{
      lanes.push(`<text class="head-id h${h}" x="${expertX}" y="${y+15.5}">Head ${h} · R${MoeModel.headRank(c,h)}</text>`);
    });
    return lanes.join('');
  }

  function drawDiagram(svg, header, c, routes) {
    const flow=makeFlow(c,routes);
    const {html,details}=flow.hp ? MoeBuffers.makeHeadBuffers(flow) : flow.splits.length ? MoeBuffers.makeBuffers(flow,palette) : {html:'',details:new Map()};
    const edges=new Map();
    for(const edge of connections(flow)) {
      edge.info=describe(edge,details,c);
      edges.set(edge.id,edge);
    }
    // Local wire density follows the number of assignments in a rank.
    const pairs=(flow.choice?c.experts:c.tokens)*c.k;
    const density=flow.splits.length ? 2*pairs/c.ranks : pairs;
    const strength=Math.max(.16,Math.min(.62,10/density));
    const splitStrength=Math.min(.92,4.5/c.ranks);
    const headStrength=flow.hp?Math.max(.16,Math.min(.75,7/(flow.heads*c.tokens/c.ranks))):1;
    const operations=new Map();
    const {width}=flow;
    svg.parentElement.classList.toggle('extended',!!flow.margin);
    header.setAttribute('viewBox', `${-flow.margin} 0 ${width} ${top}`);
    header.innerHTML=boundaries(flow)+heading(flow,operations,edges);
    svg.setAttribute('viewBox', `${-flow.margin} ${top} ${width} ${flow.height-top}`);
    svg.innerHTML = `${background(c,flow)}
      ${boundaries(flow,true)}
      <g class="wires" style="--strength:${strength};--split-strength:${splitStrength};--head-strength:${headStrength}">${[...edges.values()].map(wire).join('')}</g>
      ${html}
      ${flow.shared?sharedNodes(flow):''}
      ${junctions(flow,details)}
      ${flow.tokens.map(t=>tokenNode(t,false,flow)+tokenNode(t,true,flow)).join('')}
      ${flow.experts.map(expert=>expertNode(expert,flow)).join('')}`;
    const controls=svg.parentElement.querySelectorAll('[data-operation]');
    const phaseFrames=svg.querySelectorAll('[data-phase-boundary]');
    const lines=svg.querySelectorAll('[data-edge]');
    const nodes=svg.querySelectorAll('[data-node]');
    const titles=svg.querySelectorAll('.split-title[data-info]');
    const rowLabels=svg.querySelectorAll('[data-row]');

    function highlight(trace,pinned) {
      const operation=operations.get(trace?.operation);
      phaseFrames.forEach(frame=>{
        frame.toggleAttribute('hidden',trace?.operation!==frame.dataset.phaseBoundary);
      });
      controls.forEach(el=>{
        el.classList.toggle('matched',trace?.operation===el.dataset.operation);
        el.setAttribute('aria-pressed',pinned?.operation===el.dataset.operation);
      });
      const single=edges.get(trace?.edge);
      const block=details.get(trace?.block);
      const selected=new Set(block?.rows || []);
      const selectedBranches=new Set(block?.rows.flatMap(p=>p.branches.map(a=>a.id)) || []);
      const inBlock=p=>selected.has(p) || p.branches.some(a=>selectedBranches.has(a.id));
      const matches=a=>(trace?.h==null || trace.h===a.head) && (trace?.t===a.t || trace?.e===a.e);
      const pathTokens=new Set();
      if (trace?.t!=null) pathTokens.add(trace.t);
      if (trace && (flow.margin || flow.shared)) for(const p of flow.packets) {
        if (block?inBlock(p):p.branches.some(matches)) pathTokens.add(p.t);
      }
      const ends=new Set(), rows=new Set();
      svg.classList.toggle('tracing',!!trace);
      lines.forEach(line=>{
        const edge=edges.get(line.dataset.edge);
        const {branch}=edge;
        let match=false;
        if (operation) match=operation.kinds.has(edge.kind);
        else if (single) match=edge===single;
        else if (edge.tokens) match=edge.tokens.some(token=>token.t===trace?.t);
        else if (edge.t!=null) match=pathTokens.has(edge.t);
        else if (block) match=edge.rows.some(inBlock);
        else if (trace) match=branch ? matches(branch) :
          edge.rows.some(p=>(p.t===trace.t && (trace.h==null || trace.h===p.head)) || p.branches.some(matches));
        line.classList.toggle('matched',match);
        line.setAttribute('aria-pressed',pinned?.edge===edge.id);
        // A whole-path trace colors the relevant sub-blocks within each
        // rank split. Selecting a transfer highlights both complete frames.
        if(!match || (edge.splitKey && !single && !operation && !(flow.hp && block))) return;
        ends.add(edge.from);
        ends.add(edge.to);
        if (edge.kind==='add') ends.add(edge.id);
        if (edge.tokens && (operation || single)) {
          const prefix=edge.kind==='shared-in'?'in-':'out-';
          for (const {t} of edge.tokens) ends.add(flow.prefix+prefix+t);
        }
        if(branch) rows.add(branch.id);
        else if (edge.kind==='sum') rows.add(edge.rows[0].key);
        if(edge.kind==='local-sum') rows.add(edge.rows[0].partial.key);
      });
      nodes.forEach(node=>{
        const {node:key,token,expert,info}=node.dataset;
        const sameHead=trace?.h==null || +node.dataset.h===trace.h;
        const missed=flow.choice && token!=null && +token===trace?.t && flow.tokens[+token].hits===0;
        const rowMatched=node.classList.contains('sum-row') && rows.has(node.dataset.row);
        const matched=missed || rowMatched || ends.has(key) || (expert!=null && sameHead && +expert===trace?.e);
        node.classList.toggle('matched',matched);
        if (token!=null) node.setAttribute('aria-pressed',sameHead && +token===pinned?.t);
        if (expert!=null) node.setAttribute('aria-pressed',sameHead && +expert===pinned?.e);
        if (info) node.setAttribute('aria-pressed',info===pinned?.block);
      });
      rowLabels.forEach(label=>label.classList.toggle('selected-row',rows.has(label.dataset.row)));
      titles.forEach(title=>{
        const key=title.dataset.info;
        const match=!!trace && !single && details.get(key).rows.some(p=>inBlock(p) || p.branches.some(matches));
        title.classList.toggle('matched',match);
        title.setAttribute('aria-pressed',key===pinned?.block);
      });
    }
    function edgeAt(event,fallback) {
      if (event.type==='keydown' || (event.type==='click' && !event.detail)) return fallback;
      const {clientX:x,clientY:y}=event;
      const hits=document.elementsFromPoint(x,y).filter(el=>el.classList.contains('edge-hit'));
      if(hits.length<2) return fallback;
      const pt=new DOMPoint(x,y).matrixTransform(svg.getScreenCTM().inverse());
      let closest=fallback, best=Infinity;
      for (const hit of hits) {
        const id=hit.parentNode.dataset.edge;
        const d=MoeFlow.curveDistanceSquared(edges.get(id),pt.x,pt.y);
        if(d<best) { closest=id; best=d; }
      }
      return closest;
    }
    // The code inspector uses exactly the peer counts rendered by the diagram.
    const sizes=splits=>{
      const matrix=Array.from({length:c.ranks},()=>[]);
      for(const {src,dst,rows} of splits) matrix[src][dst]=rows.length;
      return matrix;
    };
    return {highlight,details,edges,edgeAt,operations,
      splitSizes:sizes(flow.splits),returnSplitSizes:sizes(flow.returnSplits || [])};

  }

  return { drawDiagram, palette };
})();
