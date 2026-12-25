'use strict';
const assert=require('node:assert/strict');
const {evaluateMatch}=require('./match-benchmark');
const ref={matchId:'fixture',clockId:'seconds',coordinateSystem:'stable-team',complete:true,rules:{format:'advantage',setsToWin:1},points:Array.from({length:24},(_,i)=>({t:i+1,team:0}))};
const coverage={duration:30,coveredSeconds:30,uncoveredSeconds:0,gaps:[],continuousCertified:true};
const cases=[
 ['missing coverage',ref,false],
 ['partial coverage',{...ref,coverage:{...coverage,coveredSeconds:1,uncoveredSeconds:29,gaps:[{start:1,end:30}]}},false],
 ['uncertified coverage',{...ref,coverage:{...coverage,continuousCertified:false}},false],
 ['complete coverage',{...ref,coverage},true],
 ['wrong winner',{...ref,coverage,points:ref.points.map((p,i)=>i===0?{...p,team:1}:p)},false]
];
for(const [name,p,expected] of cases)assert.equal(evaluateMatch(ref,p).fullMatchPass,expected,name);
console.log('Full-match coverage regression: 5 passed');

const {regressionReport}=require('./coverage');
const idx={...coverage,...ref};
const pass=(i,r,p)=>regressionReport(i,r,p).fullMatchPass;
assert.equal(pass(idx,ref,ref.points),true);
for(const n of [0,1,23]){
 const short={...ref,points:ref.points.slice(0,n)};
 assert.equal(pass(idx,short,short.points),false);
}
assert.equal(pass({complete:true},ref,ref.points),false);
assert.equal(pass({...idx,clockId:'other'},ref,ref.points),false);
for(const points of [[...ref.points].reverse(),ref.points.map(p=>({...p,manual:true})),ref.points.map(p=>({...p,estimated:true}))]){
 assert.equal(pass(idx,ref,points),false);
 assert.equal(evaluateMatch(ref,{...ref,points,coverage}).fullMatchPass,false);
}
console.log('Full match requires an ordered completed game sequence, matching clocks and non-provisional decisions.');
