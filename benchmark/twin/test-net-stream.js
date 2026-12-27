'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {packets} = require('./net-stream');
const {createOpticalSession} = require('../../engine/integration/optical-session');
const {camerasForMount} = require('../../engine/vision/observability');
const config = {fps:50,matchId:'masked',firstServerSide:1,nearTeam:0};

test('four-camera stream carries only available observation fields through the last deadline',()=>{
  const frames = Array.from({length:20},(_,i)=>{
    const t = 150+i/50, readyAt=150+(i+10)/50;
    const candidates = camerasForMount(1).map((c,j)=>({
      camera:c.id,side:c.side,origin:c.o,direction:c.f,angularSigma:.001,
      observationId:i+'/'+j,provenance:'input_ray',readyAt,
      probability:1, winner:'forbidden', capturedAt:t, receivedAt:t+.05
    }));
    return {t,readyAt,candidates,score:9,players:{t,readyAt,players:[
      {xy:[1,2],observed:true,side:-1,team:1}
    ]}};
  });
  const device={frames,start:150,end:150.4,mountSide:1};
  const [hdr,...rows]=packets(device,config);
  assert.equal(rows.length,11);
  assert.equal(rows.at(-1).readyAt,device.end);
  assert.equal(rows[0].candidates.length,4);
  const reader=createOpticalSession(hdr);
  for(const f of rows)reader.push(f);
  assert.equal(reader.snapshot().points.length,0);
  assert.equal(reader.snapshot().scoreEligible,false);
  assert.throws(()=>Array.from(packets(device,{...config,nearTeam:undefined})), /start/);
  frames[0].candidates=Array(9).fill(frames[0].candidates[0]);
  assert.throws(()=>Array.from(packets(device,config)), /Too many/);
});
