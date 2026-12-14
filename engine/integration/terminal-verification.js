'use strict';
// A separate terminal evidence gate. A pause, tracker loss, or conditional
// history cannot serve as coverage or as a physical contact.
const {judgeRally}=require('../rally/fip-rally');
const finite=Number.isFinite,proof=p=>Array.isArray(p)&&p.length>0&&p.every(x=>typeof x==='string'&&x);
const trusted=e=>e?.confirmed===true&&e.source==='independent_verified_sensor'&&proof(e.proof);
function verifyTerminal({id,ballId,serve,contacts,coverage,asOf,outsideAuthorized=null}={}){
 const fail=reason=>({status:'review',reason,event:null,scoreEligible:false});
 if(typeof id!=='string'||!id||typeof ballId!=='string'||!ballId||!finite(asOf)||!trusted(serve)||serve.kind!=='serve_legal'||serve.ballId!==ballId||![-1,1].includes(serve.serverSide)||!finite(serve.t)||!finite(serve.readyAt)||serve.readyAt<serve.t||serve.readyAt>asOf)return fail('unverified_legal_serve');
 if(!coverage||coverage.source!=='independent_rally_coverage'||coverage.complete!==true||coverage.ballId!==ballId||coverage.start!==serve.t||!finite(coverage.end)||coverage.end<=coverage.start||!finite(coverage.readyAt)||coverage.readyAt<coverage.end||coverage.readyAt>asOf||!proof(coverage.proof)||!Array.isArray(coverage.gaps)||coverage.gaps.length)return fail('unverified_rally_coverage');
 if(!Array.isArray(contacts)||!contacts.length)return fail('missing_contacts');
 const ids=new Set();
 for(const [i,e] of contacts.entries()){
  if(!trusted(e)||e.kind!=='contact'||e.ballId!==ballId||typeof e.id!=='string'||!e.id||ids.has(e.id)||!finite(e.t)||e.t<=serve.t||e.t>coverage.end||i&&e.t<=contacts[i-1].t||!finite(e.readyAt)||e.readyAt<e.t||e.readyAt>asOf||typeof e.contactKind!=='string')return fail('invalid_contact_evidence');
  ids.add(e.id);
 }
 const d=judgeRally({ballId,lastHitter:serve.serverSide,initialBounces:1,initialCrossed:true,coverageComplete:true,outsideAuthorized,events:contacts.map(e=>({...e,kind:e.contactKind}))});
 if(d.status!=='terminal'||![-1,1].includes(d.winnerSide))return fail(d.reason??'no_verified_terminal');
 if(contacts.some(e=>e.t>d.t))return fail('contact_after_terminal');
 // This is a closure fact for Match Intelligence, not a direct award.
 return {status:'verified_input',decision:d,event:{id,kind:'rally_end',t:coverage.end,readyAt:Math.max(coverage.readyAt,serve.readyAt,...contacts.map(e=>e.readyAt)),ballId,coverageComplete:true,confirmed:true,source:'independent_verified_sensor',proof:[...new Set([...coverage.proof,...serve.proof,...contacts.flatMap(e=>e.proof)])]},scoreEligible:false};
}
module.exports={verifyTerminal};
