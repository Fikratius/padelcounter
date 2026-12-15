'use strict';
// Check only explicit normalized rule facts. No fake vision certificate.
const fs=require('node:fs');
const {judgeRally}=require('../../engine/rally/fip-rally');
const {judgeService}=require('../../engine/rally/fip-service');
const catalog=require('./catalog-v1.json');
const baseline={confirmed:true,coverageComplete:true,receiverReady:true,receiverAttemptedReturn:true,feetLegal:true,preHitBounceLegal:true,preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:'correct_box',fenceBeforeSecondBounce:false,directDoorExit:false};
const kinds={X:'cross_net',G:'ground',W:'wall',F:'fence',H:'racket',B:'body_contact',D:'illegal_double_hit',PN:'player_net_contact',I:'racket',C:'corner',N:'net_ball',EXT:'external_object',TRAP:'mesh_trapped',TOP:'wall_top_trapped',EXIT:'exit'};
const val=x=>x==='true'?true:x==='false'?false:x==='null'?null:x;
function run(c){
 if(!c.adapter)return {status:'not_exercised'};
 if(c.group==='service'){
  const f={...baseline};for(const item of c.adapter.split(',')){const [k,v]=item.split('=');f[k]=val(v);}
  const r=judgeService(f);return {status:r.status.toUpperCase(),reason:r.reason};
 }
 if(!['rally','exits'].includes(c.group))return {status:'not_exercised'};
 const [seq,option]=c.adapter.split(';'),events=seq.split(',').map((token,i)=>{
  const m=token.match(/^([A-Z]+)([+-])?(.*)$/);if(!m||!kinds[m[1]])throw Error(token);
  const e={kind:kinds[m[1]],t:i+1,confirmed:true,ballId:c.id};
  if(m[2])e.side=m[2]==='+'?1:-1;
  if(m[1]==='H'||m[1]==='I')e.legalContact=m[1]==='H';
  if(m[1]==='EXIT')e.route=m[3];
  return e;
 });
 const r=judgeRally({lastHitter:-1,ballId:c.id,coverageComplete:true,events,outsideAuthorized:option?val(option.split('=')[1]):null});
 return {status:r.status==='terminal'?(r.winnerSide===-1?'WIN_H':'WIN_O'):r.status.toUpperCase(),reason:r.reason??null};
}
const rows=catalog.cases.map(c=>{const r=run(c);return {id:c.id,group:c.group,expected:c.expected,actual:r.status,reason:r.reason??null,coverage:r.status==='not_exercised'?'not_exercised':r.status===c.expected?'matches':'mismatch'};});
const counts=Object.fromEntries(['matches','mismatch','not_exercised'].map(k=>[k,rows.filter(r=>r.coverage===k).length]));
const report={schema:catalog.schema,counts,rows,limitations:['Only normalized rule adapters, not physical observations or scoring certification.','Service normalized booleans already encode some rule conclusions.','Not exercised does not mean absent: match sequence tests and administrative checks need separate adapters.','No automatic exhaustive proof or real-game accuracy.']};
fs.writeFileSync(process.argv[2]??__dirname+'/audit-result.json',JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({counts,mismatch:rows.filter(r=>r.coverage==='mismatch')},null,2));
