'use strict';
const fs=require('node:fs'),z=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('../source_vision/optical_recovery_full');
const {createNetMotionProposal}=require('../../engine/vision/net-motion-proposal');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(z.createGunzip())}))if(s)yield JSON.parse(s);}
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'},ps=[];
 for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players});
 const detector=createNetMotionProposal();let i=-1,n=0;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,readyAt=t+.35;if(r.frame!==n++)throw Error('frame');
  while(i+1<ps.length&&ps[i+1].t<=t+1e-8)i++;
  const p=r.modes?.['rate-aware']?.source?.p,availableAt=p?Math.max(t+.1,p.readyAt??t):t;
  const candidates=p&&availableAt<=readyAt?projectFrame(api,cs,p.xyz,ps[i]??null,t).qualified.map(q=>({...q,camera:ids[q.camera],observationId:r.frame+'/'+ids[q.camera],readyAt:availableAt})):[];
  detector.push({t,readyAt,candidates});
 }
 const q={frames:n,...detector.report(),limitations:['Direct virtual bearing scan, not new full runtime replay or real device imagery.','No winner or score produced.']};
 fs.writeFileSync(out,JSON.stringify(q,null,2));console.log(JSON.stringify({frames:n,counts:q.counts,first:q.events.slice(0,3)}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
