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
