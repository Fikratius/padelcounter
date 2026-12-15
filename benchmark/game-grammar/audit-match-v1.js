'use strict';
// Independently authored expectations for match transitions, not vision.
const fs=require('node:fs');
const {createMatchEngine}=require('../../engine/rally/match');
const {createEstimatedScoreboard}=require('../../engine/integration/basic-scoreboard');
const players=[{id:'A1',team:0},{id:'B1',team:1},{id:'A2',team:0},{id:'B2',team:1}];
function session(options={}){
 const m=createMatchEngine({players,nearTeam:0,...options});
 let t=0,last=null;
 const ev=(kind,extra={})=>{last={id:'fixture:'+ ++t,t,kind,confirmed:true,...extra};return m.consume(last);};
 const map=()=>{const s=m.snapshot();if(!s.sideMapConfirmed)ev('side_map',{nearTeam:s.nearTeam});};
 const serve=(extra={})=>{map();const s=m.snapshot();return ev('serve',{playerId:s.server,court:s.serviceCourt,ballId:'point:'+s.pointId+':'+s.attempt,...extra});};
 function point(team){serve();const s=m.snapshot();ev('serve_legal',{ballId:s.ballId});return ev('terminal',{ballId:s.ballId,winnerSide:team===s.nearTeam?-1:1,proof:['fixture terminal']});}
 function game(team){for(let i=0;i<4;i++)point(team);return m.snapshot();}
 function set(team){for(let i=0;i<6;i++)game(team);}
 function sixAll(){for(let i=0;i<6;i++){game(0);game(1);}}
 return {m,ev,map,serve,point,game,set,sixAll,retry:()=>m.consume(last)};
}
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b),rows=[];
function check(id,description,fn){
 try{const pass=fn();rows.push({id,description,coverage:pass?'matches':'mismatch'});}
 catch(e){rows.push({id,description,coverage:'mismatch',reason:e.message});}
}
check('M04','first fault: attempt 2, same server/court, no point',()=>{const s=session();const a=s.serve(),b=s.ev('serve_fault',{ballId:a.ballId});return b.attempt===2&&b.pointId===a.pointId&&b.server===a.server&&b.serviceCourt===a.serviceCourt&&eq(b.points,[0,0]);});
check('M05','second fault awards only one receiver point',()=>{const s=session();for(let i=0;i<2;i++){const a=s.serve();s.ev('serve_fault',{ballId:a.ballId});}return eq(s.m.snapshot().points,[0,1])&&s.m.snapshot().attempt===1;});
check('M06','first-serve let retains attempt and court',()=>{const s=session(),a=s.serve(),b=s.ev('serve_let',{ballId:a.ballId});return b.attempt===1&&b.pointId===a.pointId&&b.serviceCourt===a.serviceCourt;});
check('M07','second-serve let retains attempt 2',()=>{const s=session();let a=s.serve();s.ev('serve_fault',{ballId:a.ballId});a=s.serve();return s.ev('serve_let',{ballId:a.ballId}).attempt===2;});
check('M08','new point resets attempts and alternates square',()=>{const s=session(),a=s.point(0),b=s.point(1);return a.attempt===1&&a.serviceCourt==='left'&&b.serviceCourt==='right'&&a.server===b.server;});
check('M09','four points close game',()=>eq(session().game(0).games,[1,0]));
check('M10','classic repeated deuce and advantage',()=>{const s=session();[0,1,0,1,0,1,0,1,1,1].forEach(t=>s.point(t));return eq(s.m.snapshot().games,[0,1]);});
check('M11','golden point receiver chooses left square at deuce (not fixed parity)',()=>{const s=session({rule:'golden'});[0,1,0,1,0,1].forEach(t=>s.point(t));return s.serve({court:'left'}).phase==='serve';});
check('M12','star point: third deuce is deciding point',()=>{const s=session({rule:'star'});[0,1,0,1,0,1,0,1,0,1,1].forEach(t=>s.point(t));return eq(s.m.snapshot().games,[0,1]);});
check('M13','server order alternates teams and partners',()=>{const s=session(),out=[];for(let i=0;i<5;i++){out.push(s.m.snapshot().server);s.game(i%2);}return eq(out,['A1','B1','A2','B2','A1']);});
check('M14','side changes after odd games',()=>{const s=session(),out=[];for(let i=0;i<5;i++){const q=s.game(i%2);out.push([q.nearTeam,q.sideMapConfirmed]);}return eq(out,[[1,false],[1,true],[0,false],[0,true],[1,false]]);});
check('M15','6–0, 6–1, 6–2, 6–3, 6–4 sets',()=>[0,1,2,3,4].every(n=>{const s=session();for(let i=0;i<n;i++){s.game(0);s.game(1);}for(let i=n;i<6;i++)s.game(0);return eq(s.m.snapshot().sets,[1,0]);}));
check('M16','5–5 must be extended; 7–5 wins',()=>{const s=session();for(let i=0;i<5;i++){s.game(0);s.game(1);}s.game(0);const a=s.m.snapshot();s.game(0);return eq(a.games,[6,5])&&eq(s.m.snapshot().sets,[1,0]);});
check('M17','6–6 starts tie-break',()=>{const s=session();s.sixAll();return s.m.snapshot().tiebreak;});
check('M18','tie-break 6–6 -> 8–6',()=>{const s=session();s.sixAll();for(let i=0;i<6;i++){s.point(0);s.point(1);}const a=s.m.snapshot();s.point(0);s.point(0);return a.tiebreak&&eq(a.points,[6,6])&&eq(s.m.snapshot().sets,[1,0]);});
check('M19','tie-break service order 1,2,2,2',()=>{const s=session();s.sixAll();const out=[];for(let i=0;i<9;i++){out.push(s.m.snapshot().server);s.point(i%2);}return eq(out,['A1','B1','B1','A2','A2','B2','B2','A1','A1']);});
check('M20','tie-break side change after 6 points',()=>{const s=session();s.sixAll();const a=s.m.snapshot().nearTeam;for(let i=0;i<6;i++)s.point(i%2);return s.m.snapshot().nearTeam===1-a&&!s.m.snapshot().sideMapConfirmed;});
check('M21','next set starts other team than initial tie-break server',()=>{const s=session();s.sixAll();const a=s.m.snapshot().serverTeam;for(let i=0;i<7;i++)s.point(0);return s.m.snapshot().serverTeam===1-a;});
check('M22','allow different first serving partner at new set',()=>{const s=session();s.set(0);s.map();const q=s.m.snapshot(),p=players.find(p=>p.team===q.serverTeam&&p.id!==q.server);return s.serve({playerId:p.id}).phase==='serve';});
check('M23','two sets won ends best-of-three',()=>{const s=session();s.set(0);s.set(0);return s.m.snapshot().phase==='finished'&&eq(s.m.snapshot().sets,[2,0]);});
check('M24','1–1 sets, play third',()=>{const s=session();s.set(0);s.set(1);return eq(s.m.snapshot().sets,[1,1])&&s.m.snapshot().phase==='await_serve';});
// The following config fields describe proposed product formats; current
// constructor has no such options. Test resulting behavior, not API names.
check('M25','selected match super tie-break at 1–1',()=>{const s=session({decidingSet:'match_tiebreak_10'});s.set(0);s.set(1);return s.m.snapshot().tiebreak;});
check('M26','exactly two sets, configured draw at 1–1',()=>{const s=session({maxSets:2,tieAtOneAll:'draw'});s.set(0);s.set(1);return s.m.snapshot().phase==='finished';});
check('M27','selected deciding set without tie-break',()=>{const s=session({thirdSetTiebreak:false});s.set(0);s.set(1);s.sixAll();return !s.m.snapshot().tiebreak;});
check('M28','selected mini-set ends at 4–0',()=>{const s=session({gamesToSet:4});for(let i=0;i<4;i++)s.game(0);return eq(s.m.snapshot().sets,[1,0]);});
check('M30','duplicate terminal does not award twice',()=>{const s=session();const a=s.point(0),b=s.retry();return a.pointId===b.pointId&&eq(a.points,b.points);});
check('M31','unresolved gap queues later provisional estimate',()=>{const s=createEstimatedScoreboard({started:true,nearTeam:0});const e=(i,side)=>({id:'p'+i,ballId:'b'+i,t:i,readyAt:i+.1,winnerSide:side,reason:'fixture',proof:['fixture']});s.submitEstimate(e(1,1));s.markGap({id:'p2',ballId:'b2',t:2,readyAt:2.1});const q=s.submitEstimate(e(3,1));return q.stale&&eq(q.displayPoints,['0','15'])&&q.pendingIds.length===2;});
check('M32','late estimate repairs provisional gap without double count',()=>{const s=createEstimatedScoreboard({started:true,nearTeam:0});const e=(i,side,readyAt=i+.1)=>({id:'p'+i,ballId:'b'+i,t:i,readyAt,winnerSide:side,reason:'fixture',proof:['fixture']});s.submitEstimate(e(1,1));s.markGap({id:'p2',ballId:'b2',t:2,readyAt:2.1});s.submitEstimate(e(3,1));const q=s.submitEstimate(e(2,-1,4));return !q.stale&&eq(q.displayPoints,['15','30'])&&q.pointCount===3&&!q.confirmed;});
check('M34','post-match shots cannot advance score',()=>{const s=session();s.set(0);s.set(0);const a=s.m.snapshot();s.ev('serve',{playerId:'A1',court:'right',ballId:'after'});return eq(a.sets,s.m.snapshot().sets)&&s.m.snapshot().phase==='finished';});
const counts=Object.fromEntries(['matches','mismatch'].map(k=>[k,rows.filter(r=>r.coverage===k).length]));
const report={counts,rows,limitations:['Synthetic semantic transitions only.','M11 tests receiver choice, not golden-point arithmetic. M25–28 exercise proposed format options which are currently absent.','No automatic start, physical camera validation or complete real-game reference.']};
fs.writeFileSync(process.argv[2]??__dirname+'/match-audit-result.json',JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({counts,mismatch:rows.filter(r=>r.coverage==='mismatch')},null,2));
