const MoeBuffers = (() => {
  'use strict';
  const {columns,returnX,epX} = MoeFlow;
  const {headSuffix,summedToken}=MoeModel;
  const tokenLabel=(t,latent=false,head)=>`${latent?'z':'t'}${t}${head==null?'':headSuffix(head)}`;
  function tokenCell(label,height=18,half=20,compact=false) {
    const baseline=compact?2.5:Math.min(3.6,height*.23);
    const fontSize=!compact && height<14?` font-size="${height*.72}px"`:'';
    return `<rect class="token-card" x="${-half}" y="${-height/2}" width="${half*2}" height="${height}" rx="${height/2}"/>
      <text class="token-caption" y="${baseline}"${fontSize}>${label}</text>`;
  }

  function rack({key,side,x,y,half,height,radius,classes,title,content}) {
    return `<g class="rack ${classes}" data-node="${key}-${side}" transform="translate(${x} ${y})">
      <rect class="split-frame" x="${-half}" width="${2*half}" height="${height}" rx="${radius}"/>
      ${title}
      ${content}
    </g>`;
  }

  function rackTitle(half,height,radius,baseline,label,control) {
    return `<g class="split-title" ${control}>
      <rect x="${-half}" width="${2*half}" height="${height}" rx="${radius}" fill="transparent"/>
      <text y="${baseline}">${label}</text>
    </g>`;
  }

  // Use the same ordered block list for the send and receive sides.
  function makeBuffers(flow, palette) {
    const details = new Map();
    const racks = [];
    for (const reverse of [false,true]) for (const split of reverse?flow.returnSplits:flow.splits) {
      const {src:from,dst:to,rows,blocks,height}=split;
      const leg=reverse?'combine':'dispatch';
      const prefix=reverse?'c':'d';
      const key=prefix+split.key;
      const direction=`R${from} → R${to}`;
      const local=from===to;

      const describe=({e,rows})=>reverse?`Token partials (${rows.map(p=>'t'+p.t).join(', ')})`:
        `E${e} (${rows.map(p=>'t'+p.t).join(', ')})`;
      function interactive(id,items,description,stage) {
        if (!items.length) return '';
        const {sendIndex:start,recvIndex:end}=items[0];
        const n=items.length;
        const title=`${reverse?'Combine':'Dispatch'} · ${direction} · ${description}`;
        const range=`send[${start}:${start+n}] → recv[${end}:${end+n}]`;
        details.set(id,{rows:items,title,range,local,stage});
        return `role="button" data-info="${id}" tabindex="0" aria-label="${title} · ${range}" aria-pressed="false"`;
      }

      const splitDescription=blocks.filter(b=>b.rows.length).map(describe).join(' · ');
      const rackHalf=reverse?returnX.half:MoeFlow.halfWidths[1];
      const title=rackTitle(rackHalf,16,4,11.5,direction,interactive(key,rows,splitDescription));
      const body=blocks.map(block=>{
        const {key,e,rows:items,y,height:h,summary}=block;
        const count=items.length;
        const middle=h/2+3.3;
        const rowHeight=h/Math.max(1,count);
        if (reverse) {
          const cells=items.map((p,j)=>{
            const label=summedToken(tokenLabel(p.t,flow.margin));
            const id='c-row-'+p.key;
            const rowControl=interactive(id,[p],label,'local-sum');
            return side=>`<g class="intermediate-token sum-row" data-node="${id}-${side}" data-row="${p.key}"
                transform="translate(0 ${(j+.5)*rowHeight})" ${rowControl}>
              ${tokenCell(label,Math.min(18,rowHeight-2))}
            </g>`;
          });
          return side=>`<g class="buffer-block${count?'':' empty'}" data-node="${prefix+key}-${side}"
              transform="translate(0 ${y})">
            ${count?cells.map(cell=>cell(side)).join(''):`<text y="${middle}">–</text>`}
          </g>`;
        }
        const labels=summary || !count ? `<text x="13" y="${middle}">${count?'×'+count:'–'}</text>`
          : items.map((p,j)=>`<g class="intermediate-token" data-row="${p.key}" transform="translate(13 ${(j+.5)*rowHeight})">
            ${tokenCell(tokenLabel(p.t,flow.margin),Math.min(18,rowHeight-2),18)}
          </g>`).join('');
        const control=interactive(prefix+key,items,describe(block));
        return side=>`<g class="buffer-block${count?'':' empty'}" data-node="${prefix+key}-${side}"
            transform="translate(0 ${y})" style="--block:${palette[e]}" ${control}>
          <rect class="block-fill" x="-33" width="66" height="${h}" rx="3"/>
          <text class="block-id" x="-17" y="${middle}">E${e}</text>
          ${labels}
        </g>`;
      });
      const sendX=reverse?returnX.send:columns[1], receiveX=reverse?returnX.receive:columns[2];
      for(const [x,y,side] of [[sendX,split.send,'before'],[receiveX,split.receive,'after']]) {
        racks.push(rack({key,side,x:epX(flow,x),y,half:rackHalf,height,radius:5,
          classes:`${leg} ${side} ${local?'local':'remote'}${rows.length?'':' vacant'}`,
          title,content:body.map(block=>block(side)).join('')}));
      }
    }
    return {html:`<g class="buffers">${racks.join('')}</g>`,details};
  }
  function makeHeadBuffers(flow) {
    const {headX:x}=flow;
    const details=new Map(), frames=[];
    for(const block of flow.blocks) {
      const {src,dst,head,rows,height}=block;
      const h=`H${head}`, r=`R${src}`;
      for(const back of [false,true]) {
        const key=(back?'c':'d')+block.key;
        const label=flow.localOnly?`Head ${head}`:back?`${h} → ${r}`:`${r} → ${h}`;
        const title=back?`Head ${head} on R${dst} → R${src}`:`R${src} → Head ${head} on R${dst}`;
        const local=src===dst;
        const range=`${rows.length} sub-tokens · ${rows.map(p=>'t'+p.t).join(', ')}`;
        details.set(key,{title,rows,local,range,head});
        for(const outer of [false,true]) {
          if(flow.localOnly && outer) continue;
          const side=outer===back?'after':'before';
          const cx=back?(outer?x.returned:x.summed):(outer?x.split:x.received);
          const pos=outer?'send':'receive', y=block[pos];
          const prefix=back?(outer?'returned':'out'):(outer?'split':'in');
          const cells=rows.map(p=>{
            const name=tokenLabel(p.t,false,head);
            const cellLabel=back?summedToken(name):name;
            const traceLabel=back?`Trace summed t${p.t} on head ${head}`:`Trace t${p.t} on head ${head}`;
            const cellHeight=Math.min(18,(height-21)/rows.length-2);
            return `<g class="intermediate-token head-row" transform="translate(0 ${p[pos]-y})" role="button" tabindex="0"
                data-h="${head}" data-token="${p.t}" data-node="${prefix}-${p.key}"
                aria-label="${traceLabel}" aria-pressed="false">
              ${tokenCell(cellLabel,cellHeight)}
            </g>`;
          }).join('');
          const control=flow.localOnly?'':`data-info="${key}" role="button" tabindex="0" aria-pressed="false" aria-label="${title}"`;
          frames.push(rack({key,side,x:epX(flow,cx),y,half:x.half,height,radius:6,
            classes:`head-frame h${head} ${local?'local':'remote'}`,
            title:rackTitle(x.half,18,5,12.5,label,control),content:cells}));
        }
      }
    }
    return {html:`<g class="buffers">${frames.join('')}</g>`,details};
  }

  return {makeBuffers,makeHeadBuffers,tokenCell,tokenLabel};
})();
