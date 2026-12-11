const {ctx}=require('./packets8.js'),vm=require('vm'),fs=require('fs');
const out=vm.runInContext(`(()=>{
const h=(a)=>({p:a.map(r=>P(...r)),duration:a.at(-1)[0]});
function serve(y,zt=.95){
 return h([[0,-7.8,1.4,.78],[.37,-2.8,1.4+(y-1.4)*.3,1.20],[.60,0,1.4+(y-1.4)*.54,zt],[.90,4.2,y,R],[1.14,5.5,y*.95,.31],[1.41,6.5,y*.90,R],[1.60,7.3,y*.85,.23]]);
}
const s=[
 ['validServeUntouched',serve(-1.6,1.10),-1],
 ['wrongDiagonalFirstServe',serve(1.60,1.10),null],
 ['netLetWithValidLanding',serve(-1.60,.89),null],
 ['netCordInOpenPlayLegal',h([[0,-3,.70,1.25],[.27,0,.60,.89],[.49,2.1,.60,R],[.69,3.8,.85,.7],[.92,1.3,1.1,1.05],[1.14,-1.5,1.12,1.08],[1.52,-6,1.42,R],[1.68,-7.1,1.5,.20]]),null]
];
return s.flatMap(([id,sc,expected])=>['mesh','face'].map(m=>{
 const r=runSyntheticRef(sc,()=>[],m,120);
 return {id,m,expected,decision:r.decision,events:r.events};
}));
})()`,ctx);
fs.writeFileSync('targeted-coverage.json',JSON.stringify(out,null,2));for(const r of out)console.log(r.id,r.m,r.expected,r.decision?.winnerSide??null,r.events.map(x=>x.type+':'+x.t.toFixed(2)));
