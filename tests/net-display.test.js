'use strict';
const assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const {createNetDisplay}=require('../engine/integration/net-display');
const {frames}=require('../engine/vision/optical-fixture');
const header={schema:'swoosh-rays-v1',matchId:'case',clockId:'clock',fps:50,
  mountSide:1,start:0,firstServerSide:-1};

// Lose the first terminal bounce. Later observations cannot silently
// supply a winner or advance the score past the gap.
const updates=[],session=createNetDisplay(header,e=>updates.push(e));
assert.equal(updates.length,1);
assert.throws(()=>session.push({t:0,readyAt:0,candidates:[],winnerSide:1}),/Unexpected fields/);
for(const f of frames({seed:173,limit:2,quantum:.5})){
  if(f.t>=3.4&&f.t<6.5)f.candidates=[];
  session.push(f);
  if(!f.t)assert.throws(()=>session.push(f),/Discontinuous/);
}
const gap=session.finish();
assert.equal(gap.reviews.length,1);
assert.equal(updates[1].published,gap.reviews[0].readyAt);
assert.equal(updates.at(-1).pendingIds.length,2);
assert.deepEqual(updates[1].pendingIds,[gap.board.pendingIds[0]]);
assert(updates.slice(1).every(e=>e.kind==='status'&&e.status==='review'&&e.stale&&
  e.pointCount===0&&e.team===null&&e.pointId===null));
assert.deepEqual(updates.at(-1).displayPoints,['0','0']);
session.finish();
assert.equal(updates.length,3);

function cli(args,input,status){
  const run=spawnSync(process.execPath,[require.resolve('../tools/optical-score'),...args],
    {input,encoding:'utf8',maxBuffer:8*1024*1024});
  if(run.error)throw run.error;
  assert.equal(run.status,status,run.stderr);
  return run.stdout;
}
// A six-point optical fixture is intentionally an incomplete match (exit 2).
const sample=cli(['--sample'],undefined,0);
const events=cli(['--live','-'],sample,2).trim().split('\n').map(line=>JSON.parse(line));
assert.equal(events.length,8);
assert(events.every((e,i)=>e.schema==='swoosh-net-display-v1'&&e.seq===i+1&&
  e.matchId==='demo'&&e.clockId==='simulation'&&!e.scoreEligible&&!e.scoreCertified&&
  (!i||e.published>=events[i-1].published)));
const points=events.filter(e=>e.kind==='point');
assert.deepEqual(points.map(e=>e.team),[0,0,0,0,0,1]);
assert.deepEqual(points.map(e=>e.pointCount),[1,2,3,4,5,6]);
assert.equal(new Set(points.map(e=>e.pointId)).size,6);
assert(points.every(e=>e.ballId&&e.t<=e.published));
assert.equal(events[0].kind,'start');
assert.equal(events[4].status,'await_side_map');
assert.equal(events[4].nearTeam,null);
assert.equal(events[5].kind,'status');
assert.equal(events[5].status,'live');
assert.equal(events[5].nearTeam,1);
assert.equal(events[5].pointId,null);
assert.equal(events[5].team,null);
assert.deepEqual(events[5].games,[1,0]);
assert.deepEqual(events.at(-1).displayPoints,['15','15']);
// Legacy stdin still produces one pretty-printed audit, with no event prefix.
const old=cli([],sample.split('\n').slice(0,220).join('\n'),2);
const audit=JSON.parse(old);
assert.equal(old,JSON.stringify(audit,null,2)+'\n');
assert.equal(audit.points.length,1);
assert.equal(audit.points[0].readyAt,points[0].published);
assert.deepEqual(audit.board.displayPoints,points[0].displayPoints);
console.log('Net display: six optical estimates, separate end switch, held review and legacy CLI passed.');
