'use strict';
const assert=require('node:assert/strict'),{validateReference}=require('./reference_gate');
const d=require('./reference_inventory.json'),r=validateReference(d);
assert.equal(r.rows,54);assert.equal(r.historicalOrVerified,8);assert.equal(r.unresolved,46);assert.equal(r.verifiedPoints,0);assert.equal(r.complete,false);
assert.equal(validateReference({...d,referenceComplete:true,authorInventoryComplete:true,teamIdentityCertified:true}).complete,false);
assert.throws(()=>validateReference({...d,rows:[d.rows[0],d.rows[0]]}));
assert.equal(validateReference({...d,rows:[{...d.rows[0],reviewStatus:'independently_verified_point',outcome:{winnerSide:1,terminalTime:d.rows[0].end,teamId:'A',evidence:['camera1','camera2']}}]}).verifiedPoints,1);
console.log('Independent reference gate: 8 checks passed');
