'use strict';
// Diagnostic source-camera models only; no score authority.
const fs=require('node:fs'),{evaluate}=require('../../engine/vision/terminal-reachability');
const [statesFile,abFile,out]=process.argv.slice(2);
const states=JSON.parse(fs.readFileSync(statesFile)),ab=JSON.parse(fs.readFileSync(abFile));
const settings={
 model:{positionPad:.05,velocityPad:.3,horizontalAccel:1,minDownwardAccel:9},
 moderate:{positionPad:.15,velocityPad:1,horizontalAccel:2,minDownwardAccel:7.5},
 conservative:{positionPad:.25,velocityPad:1.5,horizontalAccel:3,minDownwardAccel:6.5}
};
const events=ab.lanes.source_coordinate_control.seg.events;
const results=states.map(q=>{
 if(!q.states)return q;
 const tests=Object.fromEntries(Object.entries(settings).map(([k,s])=>[k,evaluate({states:q.states,side:q.side,...s})]));
 const e=events.filter(e=>e.kind==='exchange_candidate'&&e.readyAt<=q.anchor+.35&&e.t<=q.anchor&&q.t-e.t<=4&&e.t<=q.t).at(-1);
 return {...q,tests,exchangeContext:e?{id:e.id,t:e.t,attemptId:e.attemptId,lastSide:e.departures?.at(-1)?.side??null}:null};
});
fs.writeFileSync(out,JSON.stringify({settings,results,limitations:['Original-camera model hypotheses, not nominal SWOOSH input.','Bounds are sensitivity scenarios, not calibrated confidence intervals.','Even unavoidable own-side floor is conditional on identity, last hitter and no further impulse.']},null,2));
