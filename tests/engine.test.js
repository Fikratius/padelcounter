const {triangulate,createTracker}=require("../engine/vision/tracker");
const {createMatchEngine}=require("../engine/rally/match");
const {coverageIndex,regressionReport}=require("../benchmark/coverage");
function verify(){
 const assert=(x,msg)=>{if(!x)throw Error(msg);};
 const checks=[];function check(name,fn){fn();checks.push(name)}
 const p=[{id:"A1",team:0},{id:"B1",team:1},{id:"A2",team:0},{id:"B2",team:1}];
 function run(){let n=0;const m=createMatchEngine({players:p});return {m,send:(kind,t,x={})=>m.consume({id:String(++n),kind,t,confirmed:true,...x})}}
 check("first fault, second let, double fault, court rotation",()=>{const {m,send}=run();send("serve",1,{playerId:"A1",court:"right",ballId:"x"});send("serve_fault",2,{ballId:"x"});assert(m.snapshot().attempt===2,"attempt");send("serve",4,{playerId:"A1",court:"right",ballId:"y"});send("serve_let",5,{ballId:"y"});send("serve",6,{playerId:"A1",court:"right",ballId:"z"});send("serve_fault",7,{ballId:"z"});assert(m.snapshot().points[1]===1&&m.snapshot().serviceCourt==="left"&&m.snapshot().tempo.betweenAttempts.join(",")==="2,1","score and pauses")});
 check("confirmed rally and return",()=>{const {m,send}=run();send("serve",1,{playerId:"A1",court:"right",ballId:"x"});send("serve_legal",2,{ballId:"x"});send("legal_return",3,{ballId:"x",fromSide:1});send("terminal",5,{ballId:"x",winnerSide:1,reason:"failed_return",proof:["floor"]});assert(m.snapshot().points[1]===1&&m.snapshot().tempo.rallies[0]===4,"return scoring")});
 check("unconfirmed event is not a point",()=>{const {m}=run();m.consume({id:"1",t:1,kind:"terminal",confirmed:false});assert(m.journal().length===0,"false award")});
 check("unknown end freezes score",()=>{const {m,send}=run();send("coverage_gap",1);assert(!m.snapshot().verified&&m.snapshot().phase==="review","gap")});
 check("wrong server freezes",()=>{const {m,send}=run();send("serve",1,{playerId:"B1",court:"right",ballId:"x"});assert(m.snapshot().phase==="review","wrong server")});
 check("game and side map",()=>{const {m,send}=run();let t=0;for(let i=0;i<4;i++){const id="b"+i;send("serve",++t,{playerId:"A1",court:i%2?"left":"right",ballId:id});send("serve_legal",++t,{ballId:id});send("terminal",++t,{ballId:id,winnerSide:-1,proof:["floor"]});}assert(m.snapshot().games[0]===1&&m.snapshot().server==="B1"&&!m.snapshot().sideMapConfirmed,"game rotation");send("side_map",++t,{nearTeam:1});assert(m.snapshot().sideMapConfirmed,"mapping")});
 check("triangulation and degeneracy",()=>{const rays=[{camera:"L1",origin:[0,-.06,.76],direction:[3,.06,.24],angularSigma:.0001},{camera:"L2",origin:[0,.06,.76],direction:[3,-.06,.24],angularSigma:.0001}];const r=triangulate(rays);assert(r&&Math.abs(r.position[0]-3)<1e-7&&r.sigma>0,"triangulation");assert(triangulate([rays[0],{...rays[1],direction:rays[0].direction}])===null,"parallel rays")});
 check("tracker gaps and ambiguity",()=>{const t=createTracker(),c={position:[1,0,1],sigma:.02};const x=t.step(0,[c]);assert(t.step(.04,[c,c]).status==="ambiguous","ambiguity");assert(t.step(.2,[c]).trackId!==x.trackId,"gap identity")});
 check("coverage and incomplete gate",()=>{const i=coverageIndex({rows:[{id:1,startframe:0,endframe:50,modes:{"0.12":{tested:true,frames:[1]}}}]},{rows:[]},2);assert(i.coveredSeconds===1&&i.uncoveredSeconds===1&&!regressionReport(i,{complete:false,points:[]},[]).fullMatchPass,"coverage")});
 return checks;
}
console.log(verify().join("\n")+"\nAll engine tests passed");
