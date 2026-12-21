'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {camerasForMount}=require('../engine/vision/observability');
const {observe}=require('../engine/vision/rig-game');
const {fitTemporal}=require('../engine/vision/temporal-ray');
const {projectedTape}=require('../engine/vision/net-approach');
const {runs}=require('../engine/vision/flight-endings');

function shot(side,sign,height){
  const cameras=camerasForMount(1).filter(c=>c.side===side);
  const frames=Array.from({length:10},(_,i)=>{
    const t=i*.02,dt=t-.20;
    const position=[-side*15*dt,sign*(.45-4*dt),height-4*dt-4.905*dt*dt];
    const candidates=cameras.filter(c=>i<5||Math.sign(c.o[1])===sign).map(c=>{
      const delta=position.map((x,j)=>x-c.o[j]);
      return {side,origin:c.o,direction:delta.map(x=>x/Math.hypot(...delta)),angularSigma:.001,
        provenance:'input_ray',camera:c.id,readyAt:t+.05,observationId:c.id+'/'+i};
    });
    return {t,readyAt:t+.05,candidates};
  });
  return observe({start:0,end:5,mountSide:1,frames}).ball;
}

test('central tape projection remains advisory and does not change standard temporal tracking',()=>{
  for(const s of [-1,1])for(const x of [-1,1]){
    const arc=shot(s,x,.82);
    assert.equal(fitTemporal(arc),null);
    const result=projectedTape(arc,arc,4);
    assert.equal(result.confidence,'low');
    assert.equal(result.winnerSide,-s);
    assert.equal(result.evidence.contactObserved,false);
    assert.equal(result.evidence.projectedHeight,.82);
    assert.deepEqual(result.evidence.rayIds,arc.flatMap(p=>p.ids));
    assert.equal(projectedTape(arc,arc,2),null);
    assert.equal(projectedTape(arc,[...arc,{t:.4,side:-s}],4),null);
    assert.equal(projectedTape(shot(s,x,1.08),[],4),null);
    assert.equal(projectedTape(arc.map(p=>({...p,d:null})),arc,4),null);
    for(const epoch of [0,5000]){
      const gap=arc.filter((_,i)=>i!==7).map(p=>({...p,t:p.t+epoch}));
      const parts=runs(gap);
      assert.equal(parts.length,1);
      assert.equal(projectedTape(parts[0],gap,epoch+4).winnerSide,-s);
    }
  }
});
