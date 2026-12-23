const MoeFlow = (() => {
  'use strict';
  const {assignments, payloads, headCount, headsPerRank, headRank, routingMode, jointDispatch, tensorParallelSize, tpPeers, routePeers} = typeof module !== 'undefined' && module.exports
    ? require('./model.js') : MoeModel;

  // The diagram has one lane per rank. Its size depends only on configuration,
  // never on a route edit, preset or backend change.
  const WIDTH = 1120;
  // Checkpoints are buffers. Each operation spans the gap between checkpoints.
  const halfWidths = [19, 37, 37, 22, 22, 37, 37, 24, 19];
  const inputX=78, outputX=1084;
  // Center the expert columns between the token columns so both phases have
  // the same width and the same wire length with matching buffer widths.
  const expertX=(inputX+outputX)/2;
  const expertInputX=expertX-71, expertOutputX=expertX+71;
  // Move the EP phases apart to leave two channels for TP communication.
  const tpGap=154;
  const epX=(flow,x)=>x+(flow.tp>1 && !flow.joint?(x<expertX?-tpGap:tpGap):0);
  const cellRadius = 20;
  const top = 64;
  const center = (i, n) => (i + 0.5) / n;
  function gap(stage) {
    return {left:columns[stage-1]+halfWidths[stage-1],right:columns[stage]-halfWidths[stage]};
  }

  // Space the visible edges of intermediate boxes evenly between two ports.
  function bufferCenters(left,right,halves) {
    const spacing=(right-left-2*halves.reduce((sum,half)=>sum+half,0))/(halves.length+1);
    let x=left;
    return halves.map(half=>{
      x+=spacing+2*half;
      return x-half;
    });
  }
  const dispatchLeft=inputX+halfWidths[0], dispatchRight=expertInputX-halfWidths[3];
  const combineLeft=expertOutputX+halfWidths[4], combineRight=outputX-halfWidths[8];
  const [dispatchSend,dispatchReceive]=bufferCenters(dispatchLeft,dispatchRight,halfWidths.slice(1,3));
  const forkX=(dispatchLeft+dispatchRight)/2, mergeX=(combineLeft+combineRight)/2;
  const returnHalf=halfWidths[5];
  const [send,receive]=bufferCenters(combineLeft,combineRight,[returnHalf,returnHalf]);
  const returnX={send,receive,half:returnHalf};
  const columns=[inputX,dispatchSend,dispatchReceive,expertInputX,expertOutputX,send,receive,mergeX,outputX];

  // Packets arrive in token order. Bucketing once preserves that order
  // within every expert or head, including empty destinations.
  function groupPackets(packets,ranks,count,index) {
    const groups=Array.from({length:ranks},()=>Array.from({length:count},()=>[]));
    for (const p of packets) groups[p.src][index(p)].push(p);
    return groups;
  }

  function splitBuffers(c,packets) {
    const localCount=c.experts/c.ranks;
    const byExpert=groupPackets(packets,c.ranks,c.experts,p=>p.branches[0].e);
    const received=Array(c.ranks).fill(0), splits=[];
    for (let src=0;src<c.ranks;src++) {
      let sent=0;
      for (let dst=0;dst<c.ranks;dst++) {
        const key=`${src}-${dst}`;
        const blocks=Array.from({length:localCount},(_,i)=>{
          const e=dst*localCount+i, rows=byExpert[src][e];
          const block=`${key}-${e}`;
          for (const p of rows) {
            p.block=block;
            p.sendIndex=sent++;
            p.recvIndex=received[dst]++;
          }
          return {key:block,e,rows};
        });
        splits.push({src,dst,key,blocks,rows:blocks.flatMap(b=>b.rows)});
      }
    }
    return splits;
  }

  function returnSplitBuffers(c,splits) {
    const byRank=Array.from({length:c.ranks},()=>[]);
    for (const {src:dst,dst:src,rows} of splits) {
      const tokens=new Map();
      for (const packet of rows) {
        const {t}=packet;
        if (!tokens.has(t)) tokens.set(t,{key:`${t}@${src}`,t,src,dst,branches:[]});
        const partial=tokens.get(t);
        partial.branches.push(...packet.branches);
        packet.partial=partial;
      }
      const key=`${src}-${dst}`;
      const partials=[...tokens.values()].sort((a,b)=>a.t-b.t);
      byRank[src].push({src,dst,key,rows:partials,blocks:[{key:key+'-tokens',rows:partials}]});
    }
    const sent=Array(c.ranks).fill(0), received=Array(c.ranks).fill(0);
    return byRank.flat().map(split=>{
      for (const row of split.rows) {
        row.sendIndex=sent[split.src]++;
        row.recvIndex=received[split.dst]++;
      }
      return split;
    });
  }

  // A collapsed block still needs distinct ports for its unlabeled rows.
  const compactLines=n=>Math.max(1,n/3);
  function fitRows(groups,count,space,minHeight,lines) {
    // Collapse the largest groups first without dropping any buffer rows.
    for (const group of [...groups].sort((a,b)=>count(b)-count(a))) {
      const size=count(group);
      if (lines*minHeight<=space || size<=1) break;
      group.summary=true;
      lines-=size-compactLines(size);
    }
    return lines;
  }

  function positionSplit(split, {ranks,routedHeight}) {
    const {src,dst} = split;
    const slot = (routedHeight-8)/ranks.length;
    split.height = slot-8;
    split.send = ranks[src].routedTop+8+dst*slot;
    split.receive = ranks[dst].routedTop+8+src*slot;
    // A peer's segment has the same layout on both sides of the exchange.
    const budget = split.height-20;
    const blocks=split.blocks;
    const empty=blocks.filter(b=>!b.rows.length).length;
    const space=budget-2*blocks.length-empty*10;
    const lines=fitRows(blocks,b=>b.rows.length,space,11.5,split.rows.length);
    const line=Math.min(19,space/Math.max(1,lines));
    let y=17+(space-lines*line)/2;
    for (const b of blocks) {
      b.y=y;
      b.height=b.rows.length ? (b.summary ? compactLines(b.rows.length) : b.rows.length)*line : 10;
      b.rows.forEach((p,i)=>{
        const offset=y+center(i,b.rows.length)*b.height;
        p.send=split.send+offset;
        p.receive=split.receive+offset;
      });
      y+=b.height+2;
    }
  }

  // The permutation joins each expert's rows from all sources. Keep expert
  // cells fixed and let adjacent batches share free vertical space.
  function positionBatches(experts, startY, height) {
    const first=startY+10, bottom=startY+height-10;
    const space=bottom-first-5*(experts.length-1);
    const initialLines=experts.reduce((n,e)=>n+Math.max(1,e.members.length),0);
    const lines=fitRows(experts,e=>e.members.length,space,13,initialLines);
    const line=Math.min(17,space/lines);
    let cursor=first, start=0, remaining=space-lines*line;
    for(const expert of experts){
      const count=expert.members.length;
      expert.height=(expert.summary?compactLines(count):Math.max(1,count))*line;
      const margin=Math.max(0,Math.min(remaining,expert.y-expert.height/2-cursor));
      expert.top=cursor+margin;
      remaining-=margin;
      expert.start=start;
      start+=count;
      expert.members.forEach((a,j)=>{
        a.expertRow=j;
        a.batchY=expert.top+center(j,count)*expert.height;
      });
      cursor=expert.top+expert.height+5;
    }
  }

  // Reserve space in the expert rank for both junctions and through lines.
  // A line to a single expert stays one clickable curve, clear of other tokens.
  function positionJunctions(packets,{rank,routedTop},height) {
    const incoming=packets.filter(p=>p.dst===rank);
    if (!incoming.length) return;
    const slots=incoming.map(p=>{
      const mean=p.branches.reduce((sum,a)=>sum+a.batchY,0)/p.branches.length;
      return {p,mean,height:p.branches.length>1?28:12};
    }).sort((a,b)=>a.mean-b.mean || a.p.t-b.p.t);
    const total=slots.reduce((sum,s)=>sum+s.height,0);
    const scale=Math.min(1,(height-20)/total);
    const compact=28*scale<21;
    let cursor=routedTop+10;
    let slack=Math.max(0,height-20-total*scale);
    for(const {p,mean,height} of slots){
      const h=height*scale;
      const extra=Math.min(slack,Math.max(0,mean-cursor-h/2));
      const y=cursor+extra+h/2;
      cursor+=h+extra;
      slack-=extra;
      if (p.branches.length>1) p.junction={y,compact,half:compact?4:20};
      else p.throughY=y;
    }
  }

  // Head Parallel transposes [source, head] blocks before routing. Columns are
  // grouped into equal blocks of N sub-tokens on both exchanges.
  const headInput=82, headOutput=1036, headHalf=29;
  function headColumns(localOnly) {
    const halves=localOnly?[headHalf]:[headHalf,headHalf];
    const [split,received=split]=bufferCenters(headInput+halfWidths[0],dispatchRight,halves);
    const [summed,returned=summed]=bufferCenters(combineLeft,headOutput-halfWidths[8],halves);
    return {split,received,summed,returned,half:headHalf};
  }

  // One full-width token layout per rank, independent of routing and head count.
  // S0 sits above the routed rows and never enters their communication buffers.
  function rankLayout(c,routedHeight,loads=null) {
    // A routing group spans either a single TP coordinate or the entire mesh.
    const tp=tensorParallelSize(c), joint=jointDispatch(c);
    const size=joint?c.ranks*tp:c.ranks;
    const hp=c.type==='multi-latent', margin=c.type==='latent'?92:0;
    const band=c.shared===1?46:0;
    const n=c.tokens/size;
    // Expert Choice can return zero to E results per token. Reserve one slot
    // per returned row, while keeping unselected tokens visible.
    const sizes=loads?.map(count=>Math.max(34,count*21));
    const occupied=Array.from({length:size},(_,r)=>
      sizes?sizes.slice(r*n,(r+1)*n).reduce((sum,h)=>sum+h,0):0);
    routedHeight=Math.max(routedHeight,Math.max(...occupied)+20,c.minHeight||0);
    const rankHeight=routedHeight+band, tokens=[];
    const ranks=Array.from({length:size},(_,rank)=>{
      const globalRank=joint?rank:rank*tp+c.shard;
      const y=top+globalRank*rankHeight, routedTop=y+band;
      const slack=(routedHeight-20-occupied[rank])/n;
      let cursor=routedTop+10;
      for (let i=0;i<n;i++) {
        const t=rank*n+i, height=slack+(sizes?.[t]||0);
        tokens.push({t,key:t,src:rank,y:cursor+height/2,hits:loads?.[t]});
        cursor+=height;
      }
      const lane={rank,y,routedTop,mid:routedTop+routedHeight/2};
      if (joint) Object.assign(lane,{parallelRank:Math.floor(rank/tp),shard:rank%tp});
      return lane;
    });
    const input=hp?headInput:columns[0]-margin, output=hp?headOutput:columns[8]+margin;
    const prefix=hp||margin?'raw-':'';
    let shared=null;
    if (band) {
      const groups=ranks.map(({rank,y})=>{
        const local=tokens.slice(rank*n,(rank+1)*n);
        return {rank,y:y+band/2+1,start:local[0].y-17,end:local.at(-1).y+17,tokens:local};
      });
      shared={groups,band,extra:64,addX:output+32,half:72};
    }
    const width=WIDTH+2*margin+(shared?.extra||0);
    return {ranks,tp,joint,rankHeight,routedHeight,tokens,shared,input,output,prefix,margin,width,height:top+c.ranks*tp*rankHeight+6};
  }

  function makeHeadFlow(c,packets) {
    const heads=headCount(c), localHeads=headsPerRank(c);
    const n=c.tokens/c.ranks, localOnly=c.ranks===1;
    // Leave room for every source block's header, even at one token per rank.
    const lane=Math.max(40*c.experts+20,c.ranks*(32+Math.max(22,17*c.k)*n));
    const layout=rankLayout(c,lane*localHeads);
    const headTops=layout.ranks.flatMap(({routedTop})=>
      Array.from({length:localHeads},(_,i)=>routedTop+i*lane));
    const experts=Array.from({length:heads*c.experts},(_,index)=>{
      const head=Math.floor(index/c.experts), e=index%c.experts;
      return {e,head,key:head+'-'+e,rank:headRank(c,head),members:[],
        y:headTops[head]+22+center(e,c.experts)*(lane-32)};
    });
    for(const p of packets) {
      p.source=layout.tokens[p.t].y;
      for(const a of p.branches) experts[p.head*c.experts+a.e].members.push(a);
    }
    for(let h=0;h<heads;h++) {
      positionBatches(experts.slice(h*c.experts,(h+1)*c.experts),headTops[h],lane);
    }

    const blocks=[], byHead=groupPackets(packets,c.ranks,heads,p=>p.head);
    const stride=lane/c.ranks, height=stride-10;
    for(let src=0;src<c.ranks;src++) for(let h=0;h<heads;h++) {
      const send=layout.ranks[src].routedTop+h*stride+5;
      const receive=headTops[h]+src*stride+5;
      const rows=byHead[src][h];
      const key=src+'-'+h;
      rows.forEach((p,i)=>{
        const offset=18+center(i,n)*(height-21);
        p.send=send+offset;
        p.receive=receive+offset;
      });
      blocks.push({key,src,head:h,dst:headRank(c,h),rows,send,receive,height});
    }
    const headX=headColumns(localOnly);
    return {...layout,hp:true,localOnly,heads,localHeads,headTops,blocks,packets,experts,lane,headX,perHead:c.experts,splits:[]};
  }

  function connectExpert(connect,packet,branch,expert,input,output) {
    const {left,right}=gap(4);
    const cell='expert-'+(expert.key??expert.e);
    connect('expert-in',input,cell,left,branch.batchY,expertX-cellRadius,expert.y,[packet],branch);
    connect('expert-out',cell,output,expertX+cellRadius,expert.y,right,branch.batchY,[packet],branch);
  }

  function headConnections(flow,connect) {
    const x=flow.headX, half=x.half, local=flow.localOnly;
    if (!local) for(const b of flow.blocks) {
      const srcY=b.send+b.height/2, dstY=b.receive+b.height/2;
      const other=b.src!==b.dst;
      connect('head-send','d'+b.key+'-before','d'+b.key+'-after',
        x.split+half,srcY,x.received-half,dstY,b.rows,null,other,'d'+b.key);
      connect('head-return','c'+b.key+'-before','c'+b.key+'-after',
        x.summed+half,dstY,x.returned-half,srcY,b.rows,null,other,'c'+b.key);
    }
    for (const p of flow.packets) {
      const start='in-'+p.key, end='out-'+p.key;
      connect('project','raw-in-'+p.t,local?start:'split-'+p.key,
        flow.input+halfWidths[0],p.source,x.split-half,p.send,[p]);
      connect('reconstruct',local?end:'returned-'+p.key,'raw-out-'+p.t,
        x.returned+half,p.send,flow.output-halfWidths[8],p.source,[p]);
      for(const a of p.branches) {
        const expert=flow.experts[p.head*flow.perHead+a.e], key=expert.key;
        const input='bi-'+key, output='bo-'+key;
        connect('reorder',start,input,x.received+half,p.receive,gap(3).right,a.batchY,[p],a);
        if (flow.tp===1) connectExpert(connect,p,a,expert,input,output);
        connect('sum',output,end,combineLeft,a.batchY,x.summed-half,p.receive,[p],a);
      }
    }
  }

  // The shared expert stays on the source TP group for every dispatcher.
  function sharedConnections(flow,edges) {
    const {input,output,prefix,shared,tp}=flow;
    const left=expertInputX-tpGap, right=expertOutputX+tpGap;
    const {addX,extra,groups,half}=shared;
    for (const {rank,y,start,tokens} of groups) {
      const batch={rank,rows:[],remote:false,tokens};
      edges.push({...batch,id:`shared-in-${rank}`,kind:'shared-in',
        from:`shared-input-${rank}`,to:tp>1?`shared-local-in-${rank}`:`shared-${rank}`,
        x1:epX(flow,input),y1:start,x2:tp>1?left-20:expertX-half,y2:y});
      edges.push({...batch,id:`shared-out-${rank}`,kind:'shared-out',
        from:tp>1?`shared-local-out-${rank}`:`shared-${rank}`,to:`shared-add-${rank}`,
        x1:tp>1?right+20:expertX+half,y1:y,x2:epX(flow,addX),y2:start});
      for (const {t,key,y:cy} of tokens) {
        edges.push({id:`add-${key}`,kind:'add',t,rank,rows:[],remote:false,
          from:prefix+'out-'+key,to:`result-${key}`,
          x1:epX(flow,output+19),y1:cy,x2:epX(flow,output+extra-19),y2:cy});
      }
    }
    if (tp===1) return;
    const banks=new Map(groups.map(bank=>[bank.rank,bank]));
    for (const {rank:src,tokens,y} of groups) {
      for (const dst of tpPeers(flow,Math.floor(src/tp))) {
        const computeY=banks.get(dst).y;
        const batch={tokens,rows:[],remote:src!==dst};
        edges.push({...batch,id:`shared-gather-${src}-${dst}`,kind:'shared-gather',src,dst,
          from:'shared-local-in-'+src,to:'shared-'+dst,
          x1:left+20,y1:y,x2:expertX-half,y2:computeY});
        edges.push({...batch,id:`shared-scatter-${dst}-${src}`,kind:'shared-scatter',src:dst,dst:src,
          from:'shared-'+dst,to:'shared-local-out-'+src,
          x1:expertX+half,y1:computeY,x2:right-20,y2:y});
      }
    }
  }

  function makeRouteFlow(c, routes) {
    const packets=payloads(c,assignments(c,routes));
    const mode=routingMode(c);
    if (mode==='hp') return makeHeadFlow(c,packets);
    const localOnly=mode==='local', deep=mode==='deepep', allgather=mode==='allgather';
    const packed=mode==='a2a';
    const localCount = c.experts / c.ranks;
    const perRank = c.tokens / (c.ranks*(jointDispatch(c)?c.tp:1));
    // With two or more experts per rank, even every token can fan out on
    // the same rank. Allow 8px per compact junction and a small gutter.
    const choice=c.type==='expert-choice';
    const junctionSpace=allgather || (localCount>1 && (choice || c.k>1)) ? c.tokens*10 : 0;
    const minSpace=Math.max(108,localCount*60,perRank*30,choice?0:perRank*c.k*21,
      c.experts*16+c.ranks*28,junctionSpace);
    // Keep the same lanes across backends, with room for one clickable
    // All-to-All return row per token and peer.
    const returnHeight=localOnly?0:8+c.ranks*(30+14*perRank);
    const layout=rankLayout(c,Math.max(minSpace+20,returnHeight),choice?routes.map(row=>row.length):null);
    const space=layout.routedHeight-20;
    const y=(rank,i,count)=>layout.ranks[rank].routedTop+10+center(i,count)*space;
    const experts=layout.ranks.flatMap(({rank,parallelRank=rank,shard})=>
      Array.from({length:localCount},(_,i)=>{
        const e=parallelRank*localCount+i;
        const expert={e,rank,members:[],y:y(rank,i,localCount)};
        if (layout.joint) expert.key=e+'-tp'+shard;
        return expert;
      }));
    // Only All-to-All exposes the packed send and receive buffers.
    const splits=packed ? splitBuffers(c,packets) : [];
    const returnSplits=packed ? returnSplitBuffers(c,splits) : [];
    for(const split of splits) positionSplit(split,layout);
    for(const split of returnSplits) positionSplit(split,layout);
    for (const p of packets) {
      const token=layout.tokens[p.t];
      p.source=token.y;
      for(const a of p.branches) {
        const index=p.dst*localCount+a.e%localCount;
        if (layout.joint) a.expertIndex=index;
        experts[index].members.push(a);
      }
    }
    const fanOut=deep && packets.some(p=>p.branches.length>1);
    for (const row of layout.ranks) {
      const r=row.rank;
      positionBatches(experts.slice(r*localCount,(r+1)*localCount),row.routedTop,layout.routedHeight);
      if (fanOut) positionJunctions(packets,row,layout.routedHeight);
    }
    if (allgather) {
      const stride=space/c.tokens;
      const compact=stride<(layout.joint?14:21);
      const height=compact?8:Math.min(18,stride-2);
      for (const p of packets) p.junction={y:y(p.dst,p.t,c.tokens),compact,height,half:compact?4:20};
    }
    return {...layout,packets,splits,returnSplits,experts,localOnly,deep,allgather,choice,lane:layout.rankHeight};
  }

  // Routing buffers are packed in group-local order. Convert their peer IDs
  // after packing, retaining each group's original send/receive offsets.
  function globalRanks(group,peers,shard,tokenIds) {
    const key=id=>`${id}-tp${shard}`;
    function endpoints(row) {
      row.src=peers[row.src];
      row.dst=peers[row.dst];
    }
    for (const lane of group.ranks) {
      lane.parallelRank=lane.rank;
      lane.shard=shard;
      lane.rank=peers[lane.rank];
    }
    for (const token of group.tokens) {
      token.src=peers[token.src];
      token.t=token.key=tokenIds[token.t];
    }
    for (const bank of group.shared?.groups || []) bank.rank=peers[bank.rank];
    for (const expert of group.experts) {
      expert.rank=peers[expert.rank];
      expert.key=key(expert.key??expert.e);
    }
    for (const packet of group.packets) {
      endpoints(packet);
      packet.t=tokenIds[packet.t];
      packet.key=key(packet.key);
      for (const branch of packet.branches) {
        endpoints(branch);
        branch.t=packet.t;
        branch.id=key(branch.id);
      }
    }
    for (const block of group.blocks || []) {
      endpoints(block);
      block.key=block.src+'-'+block.head;
    }
    for (const split of [...group.splits,...(group.returnSplits || [])]) {
      endpoints(split);
      split.key=split.src+'-'+split.dst;
      for (const block of split.blocks) {
        block.key=split.key+'-'+(block.e??'tokens');
        for (const row of block.rows) {
          if (block.e!=null) row.block=block.key;
          else {
            endpoints(row);
            row.sourceY=group.tokens[row.t].y;
            row.t=tokenIds[row.t];
            row.key=key(row.key);
          }
        }
      }
    }
    return group;
  }

  function makeFlow(c,routes) {
    const tp=tensorParallelSize(c);
    if (tp===1) return makeRouteFlow({...c,shard:0},routes);
    const n=c.tokens/(c.ranks*tp);
    if (!Number.isInteger(n) || n<1) throw new RangeError('Each global rank needs an equal sequence shard.');
    if (jointDispatch(c)) return makeRouteFlow(c,routes);
    // In Expert Choice, even a single hot SP shard can set the lane height.
    const minHeight=c.type==='expert-choice'?20+Math.max(...Array.from({length:c.ranks*tp},(_,r)=>
      routes.slice(r*n,(r+1)*n).reduce((h,row)=>h+Math.max(34,row.length*21),0))):0;
    const routeGroups=Array.from({length:tp},(_,shard)=>{
      const peers=routePeers(c,shard);
      const tokenIds=peers.flatMap(rank=>Array.from({length:n},(_,i)=>rank*n+i));
      const select=table=>tokenIds.map(t=>table[t]);
      const local=c.type==='multi-latent'?routes.map(select):select(routes);
      const group=makeRouteFlow({...c,shard,tokens:tokenIds.length,minHeight},local);
      return globalRanks(group,peers,shard,tokenIds);
    });
    const first=routeGroups[0];
    const flow={...first,routeGroups};
    for (const field of ['ranks','tokens','experts','packets','splits','returnSplits','blocks']) {
      if (first[field]) flow[field]=routeGroups.flatMap(group=>group[field]);
    }
    flow.ranks.sort((a,b)=>a.rank-b.rank);
    flow.tokens.sort((a,b)=>a.t-b.t);
    flow.width+=2*tpGap;
    if (first.shared) flow.shared={...first.shared,groups:routeGroups.flatMap(g=>g.shared.groups)};
    // AllGather concatenates each expert's rows in TP rank order. Preserve
    // the pre-gather batches to address the matching ReduceScatter slices.
    for (const group of routeGroups) {
      const gathered=group.experts.map((expert,i)=>{
        const {e,rank,head,key,y}=expert;
        const members=routeGroups.flatMap(g=>g.experts[i].members.map(a=>({...a})));
        expert.gathered={e,rank,head,key,y,members};
        return expert.gathered;
      });
      const count=flow.hp?flow.perHead:c.experts/c.ranks;
      const tops=flow.hp?group.headTops:group.ranks.map(r=>r.routedTop);
      tops.forEach((y,i)=>positionBatches(gathered.slice(i*count,(i+1)*count),y,flow.hp?flow.lane:flow.routedHeight));
    }
    return flow;
  }

  function sequenceConnections(flow) {
    const edges=flow.routeGroups.flatMap(routingConnections);
    const left=expertInputX-tpGap, right=expertOutputX+tpGap;
    // Preserve the geometry of each EP exchange on either side of TP.
    for (const edge of edges) {
      for (const line of [edge,...(edge.segments||[])]) {
        line.x1=epX(flow,line.x1);
        line.x2=epX(flow,line.x2);
      }
    }

    // One wire per (expert, source shard, compute shard). Reverse the
    // exact same slices for ReduceScatter, including the local contribution.
    const packets=new Map();
    for (const p of flow.packets) for (const a of p.branches) packets.set(a,p);
    const half=halfWidths[3];
    for (const group of flow.routeGroups) group.experts.forEach(({gathered:target},i)=>{
      let offset=0;
      for (const origin of flow.routeGroups) {
        const source=origin.experts[i], branches=source.members;
        const n=branches.length;
        if (!n) continue;
        const src=source.rank, dst=target.rank;
        const rows=branches.map(a=>packets.get(a));
        const batch={branches,rows,src,dst,remote:src!==dst};
        const key=source.key+'-r'+dst;
        const y=source.top+source.height/2;
        const slice=target.top+target.height*(offset+n/2)/target.members.length;
        offset+=n;
        edges.push({...batch,id:'tp-gather-'+key,kind:'tp-gather',
          from:'bi-'+source.key,to:'ti-'+target.key,
          x1:left+half,y1:y,x2:expertInputX-half,y2:slice});
        edges.push({...batch,id:'tp-scatter-'+key,kind:'tp-scatter',src:dst,dst:src,
          from:'to-'+target.key,to:'bo-'+source.key,
          x1:expertOutputX+half,y1:slice,x2:right-half,y2:y});
        const compute={branches,rows,rank:dst,remote:false};
        edges.push({...compute,id:'expert-in-'+key,kind:'expert-in',
          from:'ti-'+target.key,to:'expert-'+target.key,
          x1:expertInputX+half,y1:slice,x2:expertX-cellRadius,y2:target.y});
        edges.push({...compute,id:'expert-out-'+key,kind:'expert-out',
          from:'expert-'+target.key,to:'to-'+target.key,
          x1:expertX+cellRadius,y1:target.y,x2:expertOutputX-half,y2:slice});
      }
    });
    return edges;
  }

  // Each connection knows both its endpoints and its logical rows. Several
  // expert branches in the expanded view can reference the same payload.
  function connections(flow) {
    const edges=flow.routeGroups?sequenceConnections(flow):routingConnections(flow);
    if (flow.shared) sharedConnections(flow,edges);
    return edges;
  }

  function routingConnections(flow) {
    const edges=[];
    function connect(kind,from,to,x1,y1,x2,y2,rows,branch,remote=false,splitKey) {
      // The frame key names a source and a head (or an expert rank in EP).
      // Different heads may share the same destination rank.
      const key=splitKey ? splitKey.slice(1) : branch?.id ?? rows[0].key;
      const id=`${kind}-${key}`;
      const edge={id,kind,from,to,x1,y1,x2,y2,rows,branch,remote,splitKey};
      const throughY=rows[0].throughY;
      if (throughY!=null && (kind==='dispatch' || kind==='combine')) {
        const x=kind==='dispatch'?forkX:mergeX;
        edge.segments=[{x1,y1,x2:x,y2:throughY},{x1:x,y1:throughY,x2,y2}];
      }
      edges.push(edge);
    }
    if (flow.hp) {
      headConnections(flow,connect);
      return edges;
    }
    if (flow.margin) for(const token of flow.tokens) {
      const {t,key,y,src}=token;
      const left=columns[0], right=columns[8], half=halfWidths[0];
      const before={id:`project-${key}`,kind:'project',from:`raw-in-${key}`,to:`in-${key}`,
        x1:flow.input+half,x2:left-half};
      const after={id:`reconstruct-${key}`,kind:'reconstruct',from:`out-${key}`,to:`raw-out-${key}`,
        x1:right+half,x2:flow.output-half};
      for(const segment of [before,after]) {
        edges.push({...segment,t,rank:src,y1:y,y2:y,remote:false,rows:[]});
      }
    }
    for(const s of flow.splits) {
      if(!s.rows.length) continue;
      const send=s.send+s.height/2, receive=s.receive+s.height/2;
      const {left,right}=gap(2), key='d'+s.key;
      connect('send-split',key+'-before',key+'-after',left,send,right,receive,s.rows,null,s.src!==s.dst,key);
    }
    for(const s of flow.returnSplits) {
      if(!s.rows.length) continue;
      const key='c'+s.key, block='c'+s.blocks[0].key;
      const {send,receive,half}=returnX;
      connect('return-split',key+'-before',key+'-after',
        send+half,s.send+s.height/2,receive-half,s.receive+s.height/2,s.rows,null,s.src!==s.dst,key);
      for (const row of s.rows) {
        connect('sum',block+'-after','out-'+row.t,
          receive+half,row.receive,gap(8).right,row.sourceY??flow.tokens[row.t].y,[row]);
      }
    }
    for (const p of flow.packets) {
      const start='in-'+p.t, end='out-'+p.t;
      const fork='fork-'+p.key, merge='merge-'+p.key;
      const remote=p.src!==p.dst;
      const joint=p.junction;
      // Both shared transfers belong to the payload, not to an expert.
      if (joint) {
        connect('dispatch',start,fork,gap(1).left,p.source,forkX-joint.half,joint.y,[p],null,remote);
        connect('combine',merge,end,mergeX+joint.half,joint.y,gap(8).right,p.source,[p],null,remote);
      }
      for (const a of p.branches) {
        const expert=flow.experts[a.expertIndex??a.e], key=expert.key??a.e;
        const input='bi-'+key, output='bo-'+key;
        const batch=a.batchY;
        if (joint) {
          connect(flow.allgather?'permute':'expand',fork,input,forkX+joint.half,joint.y,gap(3).right,batch,[p],a);
          connect('reduce',output,merge,gap(5).left,batch,mergeX-joint.half,joint.y,[p],a);
        } else if (flow.localOnly) {
          connect('reorder',start,input,gap(1).left,p.source,gap(3).right,batch,[p],a);
          connect('sum',output,end,combineLeft,batch,combineRight,p.source,[p],a);
        } else if (flow.deep) {
          connect('dispatch',start,input,gap(1).left,p.source,gap(3).right,batch,[p],a,remote);
          connect('combine',output,end,gap(5).left,batch,gap(8).right,p.source,[p],a,remote);
        } else {
          const through=(i,kind,from,sourceY,to,destY)=>{
            const ports=gap(i);
            connect(kind,from,to,ports.left,sourceY,ports.right,destY,[p],a);
          };
          through(1,'reorder',start,p.source,'d'+p.block+'-before',p.send);
          through(3,'permute','d'+p.block+'-after',p.receive,input,batch);
          const partial=p.partial;
          connect('local-sum',output,`c${partial.src}-${partial.dst}-tokens-before`,gap(5).left,batch,
            returnX.send-returnX.half,partial.send,[p],a);
        }
        if (flow.tp===1 || flow.joint) connectExpert(connect,p,a,expert,input,output);
      }
    }
    return edges;
  }

  // When wide hit areas overlap, compare distances to the curves themselves.
  // Sample the cubic with horizontal control points used in diagram.js.
  function curveDistanceSquared(edge,x,y) {
    if (edge.segments) return Math.min(...edge.segments.map(s=>curveDistanceSquared(s,x,y)));
    const {x1,y1,x2,y2}=edge;
    // Shared branches can cross the routed curves along their horizontal leg.
    if (edge.kind==='shared-in' || edge.kind==='shared-out') {
      const input=edge.kind==='shared-in';
      const dx=x-(input?x1:x2), dy=y-(input?y2:y1);
      return Math.min(dx*dx,dy*dy);
    }
    let min=Infinity, px=x1, py=y1;
    for(let i=1;i<=64;i++) {
      const t=i/64;
      const nx=x1+(x2-x1)*t*(1.5-1.5*t+t*t);
      const ny=y1+(y2-y1)*t*t*(3-2*t);
      const dx=nx-px, dy=ny-py;
      const projection=((x-px)*dx+(y-py)*dy)/(dx*dx+dy*dy);
      const u=Math.max(0,Math.min(1,projection));
      min=Math.min(min,(px+u*dx-x)**2+(py+u*dy-y)**2);
      px=nx;
      py=ny;
    }
    return min;
  }

  return { columns, returnX, halfWidths, expertX, cellRadius, forkX, mergeX, top, gap, epX, tpGap, makeFlow, connections, curveDistanceSquared };

})();

if (typeof module !== 'undefined' && module.exports) module.exports = MoeFlow;
