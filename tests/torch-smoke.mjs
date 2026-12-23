// Optional CPU integration tests. Run with PyTorch and torchrun on PATH.
import {execFileSync} from 'node:child_process';
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import model from '../model.js';
import exchange from '../exchange.js';

const dir=mkdtempSync(join(tmpdir(),'moe-scope-'));
const cases=[
  // type, backend, ranks, experts, k, preset, optional heads, shared experts and TP
  ['standard','local',1,4,2,'random',2,1,4],
  ['standard','a2a',2,8,2,'random',2,0,4],
  ['standard','a2a',2,8,2,'hot',2,0,2], // one TP group has no expert rows
  ['standard','allgather',2,8,4,'random',2,1,2],
  ['standard','deepep',2,8,4,'hot',2,0,4], // four hits per token on just one EP owner
  ['standard','deepep',1,8,2,'random',2,1,2],
  ['latent','allgather',1,8,2,'random',2,0,2],
  ['expert-choice','deepep',2,8,1,'hot',2,0,2], // three global ranks dispatch no rows
  ['latent','deepep',2,8,2,'random',2,1,2],
  ['expert-choice','allgather',2,8,1,'random',2,0,2],
  ['expert-choice','a2a',2,8,1,'hot',2,1,2], // TP rank 1 contributes no selected rows
  ['expert-choice','deepep',2,8,2,'random',2,0,2],
  ['expert-choice','local',1,4,2,'random',2,0,2],
  ['multi-latent','hp',1,4,2,'random',4,0,2],
  ['multi-latent','hp',2,4,2,'balanced',8,1,2],
  ['expert-choice','a2a',2,8,1,'random'],
  ['expert-choice','a2a',3,12,2,'hot',2,1], // two source ranks send no tokens
  ['expert-choice','deepep',2,8,1,'hot'],
  ['expert-choice','deepep',2,8,3,'random',2,1],
  ['expert-choice','local',1,4,1,'random'],
  ['expert-choice','local',1,8,4,'local',2,1],
  ['standard','a2a',2,8,2,'random',2,1],
  ['standard','deepep',2,8,2,'hot',2,1],
  ['standard','local',1,4,1,'hot',2,1],
  ['latent','local',1,8,3,'random',2,1],
  ['latent','a2a',2,8,2,'random',2,1],
  ['latent','deepep',2,8,2,'random',2,1],
  ['multi-latent','hp',1,4,2,'hot',2,1],
  ['multi-latent','hp',2,4,2,'random',4,1],
  ['multi-latent','hp',4,2,1,'balanced',4,1],
  ['latent','allgather',2,8,2,'random',2,1],
  ['standard','allgather',2,8,2,'random',2,1],
  ['standard','a2a',2,8,2,'random'],
  ['standard','a2a',3,12,3,'hot'], // two ranks receive no expert rows
  ['standard','a2a',2,4,1,'local'],
  ['latent','a2a',2,8,4,'random'],
  ['multi-latent','hp',2,2,2,'random'],
  ['standard','local',1,8,2,'random'],
  ['latent','local',1,8,3,'random'],
  ['multi-latent','hp',1,4,4,'hot'],
  ['expert-choice','allgather',2,8,1,'random'],
  ['standard','deepep',2,8,2,'random'],
  ['latent','deepep',2,8,3,'random'],
  ['multi-latent','hp',2,4,4,'hot'],
  ['multi-latent','hp',2,4,1,'balanced'],
  ['multi-latent','hp',2,4,3,'local'],
  ['multi-latent','hp',1,2,2,'balanced',4],
  ['multi-latent','hp',2,4,3,'random',4],
  ['multi-latent','hp',4,4,1,'hot',4],
  ['multi-latent','hp',1,4,2,'random',8],
  ['multi-latent','hp',2,4,4,'hot',8],
  ['multi-latent','hp',4,4,3,'random',8],
  ['multi-latent','hp',8,4,2,'local',8],
  ['standard','allgather',2,8,3,'random'],
  ['standard','allgather',2,8,2,'hot']
];
try {
  for(const [type,backend,ranks,experts,k,preset,heads=2,shared=0,tp=1] of cases) {
    const c={type,backend,ranks,experts,k,tokens:4*ranks*tp,heads,shared,tp};
    const tables=Array.from({length:model.headCount(c)},(_,h)=>model.routesFor(c,preset,42,h));
    const {filename,source,command}=exchange.program(c,tables);
    writeFileSync(join(dir,filename),source);
    const [bin,...args]=command.split(' ');
    const output=execFileSync(bin,args,{cwd:dir,encoding:'utf8',timeout:60000});
    assert.equal(output.match(/reference passed/g)?.length,ranks*tp,output);
    if (tp>1) for (let r=0;r<ranks;r++) for (let shard=0;shard<tp;shard++) {
      assert.ok(output.includes(`R${r*tp+shard} · ${backend==='hp'?'HP':'EP'} ${r} · TP ${shard} | 4 tokens |`),output);
    }
    console.log('PASS',type,backend,backend==='hp'?`${heads} heads · Head Parallel`:'EP',ranks,'TP',tp,type==='expert-choice'?'Capacity':'Top-k',k,preset,'shared',shared);
  }
} finally {
  rmSync(dir,{recursive:true,force:true});
}
