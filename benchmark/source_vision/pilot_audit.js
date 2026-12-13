'use strict';
const fs=require('node:fs'),path=require('node:path');
const [input,out]=process.argv.slice(2);
const d=JSON.parse(fs.readFileSync(input));
const ref=JSON.parse(fs.readFileSync(path.join(__dirname,'../panasonic-reference.partial.json')));
const known=ref.points.filter(p=>p.t<=45),row=d.rows[0];
const modes=Object.fromEntries(Object.entries(row.modes).map(([m,q])=>[m,known.map(p=>{
 const near=q.provenance.filter(z=>Math.abs(z.p.t-p.t)<=.5);
 const contacts=q.contacts.filter(z=>Math.abs(z.t-p.t)<=.75);
 const surface=(q.surfaceEvidence??[]).filter(z=>Math.abs(z.t-p.t)<=.75);
 return {clipId:p.clipId,referenceTime:p.t,referenceSide:p.winnerSide,sourcePositionsInOneSecond:near.length,contactsNear:contacts,surfaceNear:surface,confirmedPoint:false,nearestSource:near.map(z=>({t:z.p.t,xyz:z.p.xyz,sep:z.source?.sep??null}))};
})]));
const r={knownReference:known.length,modes,limitations:['Only previous partial winner labels, not a fresh independent reference.','No automatic point verified. Camera offset fixed at zero for pilot and not certified.']};
fs.writeFileSync(out,JSON.stringify(r,null,2));console.log('PILOT_POINT_AUDIT '+JSON.stringify(r));
