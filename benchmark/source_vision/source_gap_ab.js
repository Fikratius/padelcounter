'use strict';
const {createSourceAudit}=require('../../engine/integration/contact-verification');
const fs=require('node:fs'),zlib=require('node:zlib'),readline=require('node:readline');
async function run(input,out){
 const audits=[createSourceAudit(),createSourceAudit({allowSingleMissing:true})];
 const lines=readline.createInterface({input:fs.createReadStream(input).pipe(zlib.createGunzip()),crlfDelay:Infinity});
 for await(const l of lines){const r=JSON.parse(l);for(const a of audits)a.push(r);}
 const report={mode:'offline_advisory_ab',baseline:audits[0].report(),gapAware:audits[1].report()};
 fs.writeFileSync(out,JSON.stringify(report,null,2));
 for(const [k,r] of Object.entries(report).filter(([k])=>k!=='mode'))console.log(k,JSON.stringify({frames:r.frames,usable:r.usable,bridgedMissing:r.bridgedMissing,contacts:r.contacts.length,racketCandidates:r.racketCandidates.length,reasons:r.reasons,verifiedContacts:r.verifiedContacts}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
