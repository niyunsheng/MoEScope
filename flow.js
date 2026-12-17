const MoeFlow = (() => {
  'use strict';
  const {assignments, payloads, headCount, headsPerRank, headRank} = typeof module !== 'undefined' && module.exports
    ? require('./model.js') : MoeModel;

  // The diagram has one lane per rank. Its size depends only on configuration,
  // never on a route edit, preset or backend change.
  const WIDTH = 1120;
  // Checkpoints are buffers. Each operation spans the gap between checkpoints.
  const columns = [78, 188, 360, 470, 612, 722, 894, 998, 1084];
  const halfWidths = [19, 37, 37, 22, 22, 37, 37, 24, 19];
  const expertX = (columns[3]+columns[4])/2;
  const cellRadius = 20;
  const forkX = 316, mergeX = 790;
  const top = 64;
  const center = (i, n) => (i + 0.5) / n;
  function gap(stage) {
    const left=columns[stage-1]+halfWidths[stage-1];
    const right=columns[stage]-halfWidths[stage];
    return {left,right,mid:(left+right)/2};
  }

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

  // A collapsed block still needs distinct ports for its unlabeled rows.
  const compactLines=n=>Math.max(1,n/3);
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
    let lines=split.rows.length;
    // Reserve separate token labels whenever possible. Collapse only the
    // largest blocks in a crowded split, without dropping any buffer rows.
    for (const b of [...blocks].sort((a,b)=>b.rows.length-a.rows.length)) {
      if (lines*11.5<=space || b.rows.length<=1) break;
      b.summary=true;
      lines-=b.rows.length-compactLines(b.rows.length);
    }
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
    let lines=experts.reduce((n,e)=>n+Math.max(1,e.members.length),0);
    for(const expert of [...experts].sort((a,b)=>b.members.length-a.members.length)){
      if(lines*13<=space || expert.members.length<2) break;
      lines-=expert.members.length-compactLines(expert.members.length);
      expert.summary=true;
    }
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

  // Un-reorder scatters weighted rows to (token, Top-k slot). Sum consumes
  // those slots in the router's original order, including within each head.
  function slotLayout(left,right,x=(left+right)/2) {
    const half=halfWidths[7];
    return {left,right,x,half,undoMid:(left+x-half)/2,sumMid:(x+half+right)/2};
  }
  function positionSlots(packet,k,cy,height) {
    for (const a of packet.branches) a.slotY=cy+(center(a.j,k)-.5)*height;
  }
  function connectSlots(flow,connect,p,a,from,y1,to,y2) {
    const {left,x,half,right}=flow.slots;
    const slot='restore-'+a.id;
    connect('restore',from,slot,left,y1,x-half,a.slotY,[p],a);
    connect('sum',slot,to,x+half,a.slotY,right,y2,[p],a);
  }

  // Head Parallel transposes [source, head] blocks before routing. Columns are
  // grouped into equal blocks of N sub-tokens on both exchanges.
  const headX={input:82,split:186,received:312,slots:734,summed:834,returned:944,output:1036,half:29};

  // One full-width token layout per rank, independent of routing and head count.
  // S0 sits above the routed rows and never enters their communication buffers.
  function rankLayout(c,routedHeight,loads=null) {
    const hp=c.type==='multi-latent', margin=c.type==='latent'?92:0;
    const band=c.shared===1?46:0;
    const n=c.tokens/c.ranks;
    // Expert Choice can return zero to E results per token. Reserve one slot
    // per returned row, while keeping unselected tokens visible.
    const sizes=loads?.map(count=>Math.max(34,count*21));
    const occupied=Array.from({length:c.ranks},(_,r)=>
      sizes?sizes.slice(r*n,(r+1)*n).reduce((sum,h)=>sum+h,0):0);
    routedHeight=Math.max(routedHeight,Math.max(...occupied)+20);
    const rankHeight=routedHeight+band, tokens=[];
    const ranks=Array.from({length:c.ranks},(_,rank)=>{
      const y=top+rank*rankHeight, routedTop=y+band;
      const slack=(routedHeight-20-occupied[rank])/n;
      let cursor=routedTop+10;
      for (let i=0;i<n;i++) {
        const t=rank*n+i, height=slack+(sizes?.[t]||0);
        tokens.push({t,src:rank,y:cursor+height/2,height,hits:loads?.[t]});
        cursor+=height;
      }
      return {rank,y,routedTop,mid:routedTop+routedHeight/2};
    });
    const input=hp?headX.input:columns[0]-margin, output=hp?headX.output:columns[8]+margin;
    const prefix=hp||margin?'raw-':'';
    let shared=null;
    if (band) {
      const groups=ranks.map(({rank,y})=>{
        const local=tokens.slice(rank*n,(rank+1)*n);
        return {rank,y:y+band/2+1,start:local[0].y-17,end:local.at(-1).y+17,tokens:local};
      });
      shared={groups,band,extra:64,half:72};
    }
    const width=WIDTH+2*margin+(shared?.extra||0);
    return {ranks,rankHeight,routedHeight,tokens,shared,input,output,prefix,margin,width,height:top+c.ranks*rankHeight+6};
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
        positionSlots(p,c.k,p.receive,(height-21)/n);
      });
      blocks.push({key,src,head:h,dst:headRank(c,h),rows,send,receive,height});
    }
    const slots=slotLayout(gap(5).left,headX.summed-headX.half,headX.slots);
    return {...layout,hp:true,localOnly,heads,localHeads,headTops,blocks,packets,experts,lane,slots,perHead:c.experts,splits:[]};
  }

  function headConnections(flow,connect) {
    const x=headX, half=x.half, local=flow.localOnly;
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
        x.input+19,p.source,(local?x.received:x.split)-half,p.send,[p]);
      connect('reconstruct',local?end:'returned-'+p.key,'raw-out-'+p.t,
        (local?x.summed:x.returned)+half,p.send,x.output-19,p.source,[p]);
      for(const a of p.branches) {
        const expert=flow.experts[p.head*flow.perHead+a.e], key=expert.key;
        const input='bi-'+key, output='bo-'+key, cell='expert-'+key;
        connect('reorder',start,input,x.received+half,p.receive,gap(3).right,a.batchY,[p],a);
        connect('expert-in',input,cell,gap(4).left,a.batchY,expertX-cellRadius,expert.y,[p],a);
        connect('expert-out',cell,output,expertX+cellRadius,expert.y,gap(4).right,a.batchY,[p],a);
        connectSlots(flow,connect,p,a,output,a.batchY,end,p.receive);
      }
    }
  }

  function sharedConnections({input,output,prefix,shared},edges) {
    const {extra,groups,half}=shared;
    for (const {rank,y,start,tokens} of groups) {
      const batch={rank,rows:[],remote:false,tokens};
      edges.push({...batch,id:`shared-in-${rank}`,kind:'shared-in',
        from:`shared-input-${rank}`,to:`shared-${rank}`,
        x1:input,y1:start,x2:expertX-half,y2:y});
      edges.push({...batch,id:`shared-out-${rank}`,kind:'shared-out',
        from:`shared-${rank}`,to:`shared-add-${rank}`,
        x1:expertX+half,y1:y,x2:output,y2:start});
      for (const {t,y:cy} of tokens) {
        edges.push({id:`add-${t}`,kind:'add',t,rows:[],remote:false,
          from:prefix+'out-'+t,to:`result-${t}`,
          x1:output+19,y1:cy,x2:output+extra-19,y2:cy});
      }
    }
  }

  function makeFlow(c, routes) {
    const packets=payloads(c,assignments(c,routes));
    if (c.type==='multi-latent') return makeHeadFlow(c,packets);
    const localOnly=c.ranks===1;
    const deep=!localOnly && c.backend==='deepep', facet=!localOnly && c.backend==='facet';
    const packed=!localOnly && !deep && !facet;
    const localCount = c.experts / c.ranks;
    const perRank = c.tokens / c.ranks;
    // With two or more experts per rank, even every token can fan out on
    // the same rank. Allow 8px per compact junction and a small gutter.
    const choice=c.type==='expert-choice';
    const junctionSpace=facet || (localCount>1 && (choice || c.k>1)) ? c.tokens*10 : 0;
    const minSpace=Math.max(108,localCount*60,perRank*30,choice?0:perRank*c.k*21,
      c.experts*16+c.ranks*28,junctionSpace);
    const layout=rankLayout(c,minSpace+20,choice?routes.map(row=>row.length):null);
    const space=layout.routedHeight-20;
    const y=(rank,i,count)=>layout.ranks[rank].routedTop+10+center(i,count)*space;
    const experts = Array.from({length: c.experts}, (_, e) => ({
      e, rank: Math.floor(e / localCount), members: [],
      y: y(Math.floor(e / localCount), e % localCount, localCount)
    }));
    // Only All-to-All exposes the packed send and receive buffers.
    const slots=packed?slotLayout(gap(7).left,gap(8).right,columns[7])
      :localOnly?slotLayout(gap(5).left,gap(8).right):null;
    const splits=packed ? splitBuffers(c,packets) : [];
    for(const split of splits) positionSplit(split,layout);
    for (const p of packets) {
      const token=layout.tokens[p.t];
      p.source=token.y;
      if (slots) positionSlots(p,token.hits??c.k,p.source,token.height);
      for(const a of p.branches) experts[a.e].members.push(a);
    }
    const fanOut=deep && packets.some(p=>p.branches.length>1);
    for (const row of layout.ranks) {
      const r=row.rank;
      positionBatches(experts.slice(r*localCount,(r+1)*localCount),row.routedTop,layout.routedHeight);
      if (fanOut) positionJunctions(packets,row,layout.routedHeight);
      if (facet) {
        const compact=space/c.tokens<21;
        for(const p of packets) if (p.dst===r) {
          p.junction={y:y(r,p.t,c.tokens),compact,half:compact?4:20};
        }
      }
    }
    return {...layout,packets,splits,slots,experts,localOnly,deep,facet,choice,lane:layout.rankHeight};
  }

  // Each connection knows both its endpoints and its logical rows. Several
  // expert branches in the expanded view can reference the same payload.
  function connections(flow) {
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
    if (flow.shared) sharedConnections(flow,edges);
    if (flow.hp) {
      headConnections(flow,connect);
      return edges;
    }
    if (flow.margin) for(const token of flow.tokens) {
      const {t,y}=token;
      const left=columns[0], right=columns[8], half=halfWidths[0];
      const before={id:`project-${t}`,kind:'project',from:`raw-in-${t}`,to:`in-${t}`,
        x1:flow.input+half,x2:left-half};
      const after={id:`reconstruct-${t}`,kind:'reconstruct',from:`out-${t}`,to:`raw-out-${t}`,
        x1:right+half,x2:flow.output-half};
      for(const segment of [before,after]) {
        edges.push({...segment,t,y1:y,y2:y,remote:false,rows:[]});
      }
    }
    for(const s of flow.splits) {
      if(!s.rows.length) continue;
      const send=s.send+s.height/2, receive=s.receive+s.height/2;
      for(const reverse of [false,true]) {
        const {left,right}=gap(reverse?6:2);
        const key=(reverse?'c':'d')+s.key;
        connect(reverse?'return-split':'send-split',key+'-before',key+'-after',
          left,reverse?receive:send,right,reverse?send:receive,s.rows,null,s.src!==s.dst,key);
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
        const input='bi-'+a.e, output='bo-'+a.e, expert='expert-'+a.e;
        const y=flow.experts[a.e].y;
        const batch=a.batchY;
        const {left,right}=gap(4);
        if (joint) {
          connect('expand',fork,input,forkX+joint.half,joint.y,gap(3).right,batch,[p],a);
          connect('reduce',output,merge,gap(5).left,batch,mergeX-joint.half,joint.y,[p],a);
        } else if (flow.localOnly) {
          connect('reorder',start,input,gap(1).left,p.source,gap(3).right,batch,[p],a);
          connectSlots(flow,connect,p,a,output,batch,end,p.source);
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
          through(5,'unpermute',output,batch,'c'+p.block+'-before',p.receive);
          connectSlots(flow,connect,p,a,'c'+p.block+'-after',p.send,end,p.source);
        }
        connect('expert-in',input,expert,left,batch,expertX-cellRadius,y,[p],a);
        connect('expert-out',expert,output,expertX+cellRadius,y,right,batch,[p],a);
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
    if (edge.tokens) {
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

  return { WIDTH, columns, headX, halfWidths, expertX, cellRadius, forkX, mergeX, top, gap, makeFlow, connections, curveDistanceSquared };

})();

if (typeof module !== 'undefined' && module.exports) module.exports = MoeFlow;
