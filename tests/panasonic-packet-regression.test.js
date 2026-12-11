// Regression checks for the research packet generator and CommonJS replay.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const source=fs.readFileSync(path.join(root,'research/padelvic-pilot/real11/core.js'),'utf8');
const harness=`const V=(x,y,z)=>({x,y,z}),W=1280,H=800;
const makeCameras=()=>[-1,1].flatMap(s=>[-1,1].map(y=>({id:s+':'+y,s,position:V(-s*.045,y*.11,.76)})));
const observe=(c,q,people)=>({ok:q.z>=0,q:{u:.5,v:.5}});`;
const packets=new Function(harness+source+';return packets11;')();
const result=packets({tracks:[0,1,2].map(frame=>({frame,xyz:[5,15,1]})),positions:{0:Array(16).fill(1),2:Array(16).fill(NaN)}},{rate:50,startframe:0,endframe:3});
assert.deepEqual(result.frames.map(f=>f.observations.length),[2,0,0,0]);
assert.deepEqual(result.diagnosticFrames.map(f=>f.hypotheticalObservations.length),[0,2,2,0]);
assert.equal(result.unknownOcclusionObservations,4);
assert.ok(result.diagnosticFrames.flatMap(f=>f.hypotheticalObservations).every(o=>o.occlusion==='unknown'));
const {makeOpticalReplay}=require('../engine/integration/optical-replay.js');
const replay=makeOpticalReplay({frames:[],cameras:[],optics:{judge:()=>({decision:null}),stereo:()=>[],ray:()=>null},core:{createTracker:()=>({step:()=>null})},contextSamples:[{t:0,rallyActive:false},{t:.8,behindServiceLine:true,receiverDiagonal:true,underhandPrep:true,side:-1,playerId:'A1'},{t:1,side:-1,playerId:'A1',racketContact:true}]});
assert.equal(replay.contextual.length,1);
assert.equal(replay.annotations[0].readyAt,1);
assert.equal(replay.events.length,0);
console.log('Packet isolation and contextual replay regression checks passed');

// Monocular evidence must not be promoted to observed 3D.
const {trackOpticalFrames}=require('../engine/integration/optical-replay.js');
const {triangulate,createTracker}=require('../engine/vision/tracker.js');
const cams=[{id:'a',s:1,position:{x:0,y:-.06,z:.76}},{id:'b',s:1,position:{x:0,y:.06,z:.76}}];
const obs=id=>({id,u:640,v:400});
const tracked=trackOpticalFrames([{t:0,observations:[obs('a')]},{t:.04,observations:[obs('a'),obs('b')]},{t:.08,observations:[{...obs('a'),occlusion:'unknown'}]},{t:.12,observations:[]}],cams,{triangulate,createTracker,ray:c=>({x:3,y:-c.position.y,z:.24})});
assert.deepEqual(tracked.map(x=>x.evidenceMode),['mono','stereo','none','none']);
assert.deepEqual(tracked.map(x=>x.observed),[false,true,false,false]);
assert.deepEqual(tracked.map(x=>x.rayEvidence.length),[1,2,0,0]);
console.log('Monocular evidence regression passed');

// Delayed mono bridge must remain advisory and reject conflicting evidence.
const {fuseOpticalGaps,opticalStateAt}=require('../engine/integration/optical-replay.js');
const anchor=(t,x,z,id='a')=>({t,position:[x,0,z],sigma:.02,trackId:id,observed:true,evidenceMode:'stereo'});
const mono=(t,x,z)=>({t,observed:false,evidenceMode:'mono',rayEvidence:[{camera:'c',side:1,origin:[0,0,.76],direction:[x,0,z-.76],angularSigma:.0005}]});
const left=anchor(0,2,1),right=anchor(.08,2.8,1),mid=mono(.04,2.4,1+4.905*.04*.04);
const fused=fuseOpticalGaps([left,mid,right]);
assert.equal(fused.length,1);
assert.equal(fused[0].observed,false);
assert.equal(fused[0].confirmed,false);
assert.ok(Math.abs(fused[0].position[2]-1.007848)<1e-8);
assert.equal(fuseOpticalGaps([left,mono(.04,2.4,2),right]).length,0);
assert.equal(fuseOpticalGaps([left,mid,anchor(.08,2.8,1,'b')]).length,0);
assert.equal(fuseOpticalGaps([left,mid,anchor(.2,3,1)]).length,0);
assert.equal(fuseOpticalGaps([left,{...mid,evidenceMode:'none'},right]).length,0);
assert.equal(fuseOpticalGaps([left,mid,{...right,position:[-2.8,0,1]}]).length,0);
const delayed={annotations:[],tracked:[],legacy:{decision:null},stereo:[],fused};
assert.equal(opticalStateAt(delayed,.07,{rallyPhase:()=>false}).fused.length,0);
assert.equal(opticalStateAt(delayed,.08,{rallyPhase:()=>false}).fused.length,1);
console.log('Delayed monocular fusion regression passed');

// Net loss: delayed candidate, never a confirmed score.
const {detectNetLossCandidates}=require('../engine/integration/optical-replay.js');
const netAnchor=(t,x,z,id='a')=>({t,position:[x,0,z],sigma:.02,trackId:id,observed:true,evidenceMode:'stereo'});
const netRows=[netAnchor(0,.8,.65),netAnchor(.08,.4,.65),netAnchor(.20,.18,.40),netAnchor(.24,.20,.27),{t:.48,observed:false,evidenceMode:'none'}];
const active={rallyActiveAt:()=>true};
const net=detectNetLossCandidates(netRows,[],active);
assert.equal(net.length,1);
assert.equal(net[0].winnerSide,-1);
assert.equal(net[0].confirmed,false);
assert.ok(net[0].readyAt>net[0].t+.299);
const rejected=[detectNetLossCandidates(netRows),detectNetLossCandidates(netRows.slice(0,-1),[],active),detectNetLossCandidates([...netRows.slice(0,4),netAnchor(.28,-.4,.4),netRows.at(-1)],[],active),detectNetLossCandidates(netRows.filter(r=>r.t!==.24),[],active),detectNetLossCandidates(netRows.map(r=>r.t===.20?{...r,status:'ambiguous'}:r),[],active),detectNetLossCandidates(netRows.map(r=>r.observed?{...r,position:[r.position[0],0,r.position[2]+.6]}:r),[],active),detectNetLossCandidates(netRows.map(r=>r.t===.20?{...r,trackId:'other'}:r),[],active)];
assert.ok(rejected.every(x=>x.length===0));
console.log('Net-loss candidate regression passed');

// A downward mono ray bounds height, not depth or the final score.
const {monoUpperHeight,detectNetReversalCandidates}=require('../engine/integration/optical-replay.js');
const reversalMono=(t,z=-.95)=>({t,trackId:'a',observed:false,evidenceMode:'mono',rayEvidence:[{camera:'c',side:1,origin:[-.045,0,.76],direction:[1,0,z],angularSigma:.0005}]});
const reversalRows=[netAnchor(0,.68,.85),netAnchor(.06,.24,.79),netAnchor(.12,.43,.72),reversalMono(.16)];
const reversal=detectNetReversalCandidates(reversalRows,active);
assert.equal(reversal.length,1);
assert.equal(reversal[0].winnerSide,-1);
assert.equal(reversal[0].confirmed,false);
assert.equal(reversal[0].status,'requires_followup');
assert.equal(reversal[0].readyAt,.16);
assert.ok(monoUpperHeight(reversalRows[3].rayEvidence[0],1)<.70);
const badReversal=[detectNetReversalCandidates(reversalRows),detectNetReversalCandidates(reversalRows.slice(0,-1),active),detectNetReversalCandidates([...reversalRows.slice(0,-1),reversalMono(.16,.1)],active),detectNetReversalCandidates([reversalRows[0],reversalRows[1],netAnchor(.12,.1,.72),reversalRows[3]],active),detectNetReversalCandidates([reversalRows[0],reversalRows[1],netAnchor(.12,-.43,.72),reversalRows[3]],active),detectNetReversalCandidates([reversalRows[0],reversalRows[1],netAnchor(.12,.43,.72,'b'),reversalRows[3]],active),detectNetReversalCandidates([...reversalRows.slice(0,3),{t:.14,observed:false,evidenceMode:'unresolved-multi'},reversalRows[3]],active)];
assert.ok(badReversal.every(x=>x.length===0));
console.log('Pending net reversal regression passed');

// Racket contact candidate: no proximity-only attribution, no surface bounce.
{
 const {detectRacketContacts}=require('../engine/integration/optical-replay.js');
 const A=(t,x,y=0,z=1)=>({t,position:[x,y,z],sigma:.01,trackId:'a',observed:true,evidenceMode:'stereo'});const rows=[A(0,3),A(.08,3.8),A(.16,2.8)];const racket={t:.08,position:[3.8,.1,1],sigma:.02,side:1,playerId:'P1',observed:true};const good=detectRacketContacts(rows,[racket]);const bad=[detectRacketContacts(rows),detectRacketContacts(rows,[racket,{...racket,playerId:'P2'}]),detectRacketContacts(rows,[{...racket,observed:false}]),detectRacketContacts(rows.map(x=>({...x,position:[x.position[0],0,.04]})),[{...racket,position:[3.8,0,.04]}]),detectRacketContacts(rows.map(x=>({...x,position:[x.position[0]+6,0,1]})),[{...racket,position:[9.8,0,1]}]),detectRacketContacts([A(0,3),A(.08,3.8),A(.16,4.6)],[racket]),detectRacketContacts(rows,[{...racket,t:.2}]),detectRacketContacts(rows.map(x=>({...x,position:[x.position[0],4.85,1]})),[{...racket,position:[3.8,4.85,1]}]),detectRacketContacts([A(0,3),A(.08,3.8),A(.16,4.0)].map(x=>({...x,sigma:.12})),[racket])];
 assert.equal(good.length,1);
 assert.equal(good[0].playerId,'P1');
 assert.equal(good[0].confirmed,false);
 assert.equal(good[0].readyAt,.16);
 assert.ok(bad.every(x=>x.length===0));
 console.log('Racket contact regression passed');
}

// Movement is context, never a point-ending event.
{
 const {detectPlayerMotion}=require('../engine/integration/optical-replay.js');
 const make=(speed,source='detected')=>Array.from({length:5},(_,i)=>({t:i*.2,clipId:1,source,players:[0,1,2,3].map(id=>({id,position:[id+(id<2?speed*i*.2:0),id]}))}));
 const moving=detectPlayerMotion(make(1.5)),quiet=detectPlayerMotion(make(0));
 assert.equal(moving.length,1);assert.equal(moving[0].kind,'players_moving');assert.equal(moving[0].confirmed,false);
 assert.equal(quiet.length,1);assert.equal(quiet[0].kind,'players_quiet');
 const bad=[detectPlayerMotion(make(1.5,'interpolated')),detectPlayerMotion(make(1.5,'author')),detectPlayerMotion(make(10)),detectPlayerMotion(make(1.5).map((s,i)=>({...s,clipId:i}))),detectPlayerMotion(make(1.5).filter((s,i)=>i!==2)),detectPlayerMotion(make(1.5).map((s,i)=>i===2?{...s,players:s.players.slice(0,3)}:s))];
 assert.ok(bad.every(x=>x.length===0));
 console.log('Player movement context regression passed');
}

// Camera calibration can vary between physical sensors without changing
// the scoring engine or the historical 1280x800 default.
{
 const {trackOpticalFrames}=require('../engine/integration/optical-replay.js');
 const c={id:'a',s:1,position:{x:0,y:0,z:.76}};
 const f=[{t:0,observations:[{id:'a',u:1800,v:1000}]}];
 const opts={triangulate:()=>null,createTracker:()=>({step:()=>({observed:false})}),ray:()=>({x:1,y:0,z:0})};
 assert.equal(trackOpticalFrames(f,[c],opts)[0].evidenceMode,'none');
 assert.equal(trackOpticalFrames(f,[c],{...opts,imageWidth:2560,imageHeight:1600})[0].evidenceMode,'mono');
 assert.equal(trackOpticalFrames(f,[{...c,imageWidth:1920,imageHeight:1080,angularSigma:.002}],opts)[0].rayEvidence[0].angularSigma,.002);
 assert.equal(trackOpticalFrames(f,[{...c,imageWidth:1920,imageHeight:1080}],{...opts,ray:()=>({x:0,y:0,z:0})})[0].evidenceMode,'none');
 console.log('Configurable optical calibration regression passed');
}

{
const {fuseGameContext}=require('../engine/integration/optical-replay.js');
const hit={kind:'racket_contact_candidate',t:1,readyAt:1.1,side:-1,playerId:'A1'},net={kind:'net_loss_candidate',t:1.5,readyAt:1.8,side:-1,winnerSide:1},serve={kind:'serve_candidate',t:.5,readyAt:.6,side:1},quiet={kind:'players_quiet',t:1.2,readyAt:1.3};const good=fuseGameContext({serves:[serve],contacts:[hit],net:[net]})[0];const conflict=fuseGameContext({contacts:[{...hit,side:1}],net:[net]})[0];const late=fuseGameContext({contacts:[{...hit,readyAt:2}],net:[net]})[0];const pause=fuseGameContext({contacts:[hit],motion:[quiet],net:[net]});const future=fuseGameContext({contacts:[{...hit,t:1.6,readyAt:1.7}],net:[net]})[0];
assert.equal(good.playerId,'A1');assert.equal(good.confirmed,false);assert.equal(conflict.winnerSide,null);assert.equal(late.playerId,null);assert.equal(pause[1].playerId,null);assert.equal(future.playerId,null);
console.log('Advisory game context regression passed');
}
