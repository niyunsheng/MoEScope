const MoeBuffers = (() => {
  'use strict';
  const {columns} = MoeFlow;

  // Use the same ordered block list for the send and receive sides.
  function makeBuffers(flow, palette) {
    const details = new Map();
    const racks = [];
    for (const reverse of [false,true]) for (const split of flow.splits) {
      const {src,dst,rows,blocks,height}=split;
      const [from,to]=reverse ? [dst,src] : [src,dst];
      const [a,b]=reverse ? [split.receive,split.send] : [split.send,split.receive];
      const leg=reverse?'combine':'dispatch';
      const prefix=reverse?'c':'d';
      const key=prefix+split.key;
      const direction=`R${from} → R${to}`;
      const local=from===to;

      function interactive(id,items) {
        if (!items.length) return '';
        const {sendIndex,recvIndex}=items[0];
        const [start,end]=reverse?[recvIndex,sendIndex]:[sendIndex,recvIndex];
        const n=items.length;
        const members=new Map();
        for (const p of items) {
          const e=p.branches[0].e;
          if (!members.has(e)) members.set(e,[]);
          members.get(e).push(`t${p.t}`);
        }
        const groups=[...members].map(([e,tokens])=>`E${e} (${tokens.join(', ')})`);
        const title=`${reverse?'Combine':'Dispatch'} · ${direction} · ${groups.join(' · ')}`;
        const range=`send[${start}:${start+n}] → recv[${end}:${end+n}]`;
        details.set(id,{rows:items,title,range,local});
        return `role="button" data-info="${id}" tabindex="0" aria-label="${title} · ${range}" aria-pressed="false"`;
      }

      const header=`<g class="split-title" ${interactive(key,rows)}>
        <rect x="-37" width="74" height="16" rx="4" fill="transparent"/>
        <text x="-9" y="11.5">${direction}</text>
        <text class="row-count" x="26" y="11.5">${rows.length}</text>
      </g>`;
      const body=blocks.map(({key,e,rows:items,y,height:h,summary})=>{
        const count=items.length;
        const middle=h/2+3.3;
        const labels=summary || !count ? `<text x="13" y="${middle}">${count?'×'+count:'–'}</text>`
          : items.map((p,j)=>`<text data-row="${p.key}" x="13" y="${(j+.5)*h/count+3.3}">t${p.t}</text>`).join('');
        const control=interactive(prefix+key,items);
        return side=>`<g class="buffer-block${count?'':' empty'}" data-node="${prefix+key}-${side}"
            transform="translate(0 ${y})" style="--block:${palette[e]}" ${control}>
          <rect class="block-fill" x="-33" width="66" height="${h}" rx="3"/>
          <rect class="block-color" x="-33" width="3" height="${h}" rx="1.5"/>
          <text class="block-id" x="-17" y="${middle}">E${e}</text>
          ${labels}
        </g>`;
      });
      const stage=reverse?6:2;
      for(const [x,y,side] of [[columns[stage-1],a,'before'],[columns[stage],b,'after']]) {
        racks.push(`<g class="rack ${leg} ${side} ${local?'local':'remote'}${rows.length?'':' vacant'}"
            data-node="${key}-${side}" transform="translate(${x} ${y})">
          <rect class="split-frame" x="-37" width="74" height="${height}" rx="5"/>
          ${header}${body.map(block=>block(side)).join('')}
        </g>`);
      }
    }
    return {html:`<g class="buffers">${racks.join('')}</g>`,details};
  }
  function makeHeadBuffers(flow) {
    const {headX:x}=MoeFlow;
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
            const name=`t${p.t}${MoeModel.headSuffix(head)}`;
            const cellHeight=Math.min(22,(height-21)/rows.length-2);
            return `<g class="head-row" transform="translate(0 ${p[pos]-y})" role="button" tabindex="0"
                data-h="${head}" data-token="${p.t}" data-node="${prefix}-${p.key}"
                aria-label="Trace t${p.t} on head ${head}" aria-pressed="false">
              <rect x="-25" y="${-cellHeight/2}" width="50" height="${cellHeight}" rx="4"/>
              <text y="3.8">${name}</text>
            </g>`;
          }).join('');
          const control=flow.localOnly?'':`data-info="${key}" role="button" tabindex="0" aria-pressed="false" aria-label="${title}"`;
          frames.push(`<g class="rack head-frame h${head} ${local?'local':'remote'}" data-node="${key}-${side}"
              transform="translate(${cx} ${y})">
            <rect class="split-frame" x="${-x.half}" width="${2*x.half}" height="${height}" rx="6"/>
            <g class="split-title" ${control}>
              <rect x="${-x.half}" width="${2*x.half}" height="18" rx="5" fill="transparent"/>
              <text y="12.5">${label}</text>
            </g>
            ${cells}
          </g>`);
        }
      }
    }
    return {html:`<g class="buffers">${frames.join('')}</g>`,details};
  }

  return {makeBuffers,makeHeadBuffers};
})();
