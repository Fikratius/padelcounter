'use strict';
// Reference is consumed only here, after the prediction journal exists.
function evaluateMatch(ref,pred,{tolerance=.75}={}){
 if(!Number.isFinite(tolerance)||tolerance<0)throw Error('invalid tolerance');
 for(const k of ['matchId','clockId','coordinateSystem'])if(typeof ref[k]!=='string'||!ref[k]||ref[k]!==pred[k])throw Error('mismatch: '+k);
 if(!['physical-side-not-team','stable-team'].includes(ref.coordinateSystem))throw Error('unsupported coordinate system');
 const team=ref.coordinateSystem==='stable-team',key=team?'team':'winnerSide',valid=team?[0,1]:[-1,1];
 function read(doc){
  if(!Array.isArray(doc.points))throw Error('missing point journal');
  const a=doc.points.slice().sort((x,y)=>x.t-y.t);
  for(let i=0;i<a.length;i++){const p=a[i];if(!Number.isFinite(p.t)||p.t<0||!valid.includes(p[key])||(i&&p.t<=a[i-1].t))throw Error('invalid or duplicate point');if(p.readyAt!=null&&(!Number.isFinite(p.readyAt)||p.readyAt<p.t))throw Error('invalid readiness');}
  return a;
 }
 const a=read(ref),b=read(pred),n=a.length,m=b.length;
 if(n*m>4000000)throw Error('journal too large for bounded evaluator');
 // Match timestamps without using winner labels. Maximize number matched,
 // then minimize absolute time error, preserving chronological order.
 const width=m+1,counts=new Uint32Array((n+1)*width),cost=new Float64Array(counts.length),back=new Uint8Array(counts.length);
 for(let i=1;i<=n;i++)for(let j=1;j<=m;j++){
  const k=i*width+j,up=k-width,left=k-1,diag=up-1;
  let c=counts[up],e=cost[up],step=1;
  if(counts[left]>c||counts[left]===c&&cost[left]<e){c=counts[left];e=cost[left];step=2;}
  const dt=Math.abs(a[i-1].t-b[j-1].t);
  if(dt<=tolerance&&(counts[diag]+1>c||counts[diag]+1===c&&cost[diag]+dt<=e)){c=counts[diag]+1;e=cost[diag]+dt;step=3;}
  counts[k]=c;cost[k]=e;back[k]=step;
 }
 const pairs=new Map(),used=new Set();
 for(let i=n,j=m;i&&j;){const k=i*width+j;if(back[k]===3){pairs.set(i-1,j-1);used.add(j-1);i--;j--;}else if(back[k]===1)i--;else j--;}
 const rows=a.map((r,i)=>{
  const j=pairs.get(i),p=j===undefined?null:b[j];
  const diag=(pred.diagnostics??[]).find(d=>r.clipId!=null&&d.clipId===r.clipId&&d.start<=r.t&&d.end>=r.t)??(pred.diagnostics??[]).find(d=>d.start<=r.t&&d.end>=r.t)??null;
  return {reference:r,prediction:p,status:!p?'missed':p[key]===r[key]?'correct':'wrong_winner',timeError:p?Math.abs(p.t-r.t):null,decisionDelay:p?.readyAt!=null?p.readyAt-p.t:null,diagnostic:diag};
 });
 const unmatched=b.filter((_,i)=>!used.has(i)),correct=rows.filter(x=>x.status==='correct').length,wrong=rows.filter(x=>x.status==='wrong_winner').length,missed=n-correct-wrong;
 const rulesValid=rules=>!!rules&&['advantage','golden'].includes(rules.format)&&[1,2,3].includes(rules.setsToWin);
 const c=pred.coverage, coverageCertified=!!c&&c.continuousCertified===true&&Number.isFinite(c.duration)&&c.duration>0&&Number.isFinite(c.coveredSeconds)&&Math.abs(c.coveredSeconds-c.duration)<=1e-6&&Number.isFinite(c.uncoveredSeconds)&&Math.abs(c.uncoveredSeconds)<=1e-6&&Array.isArray(c.gaps)&&c.gaps.length===0&&b.every(p=>p.t<=c.duration)&&a.every(p=>p.t<=c.duration);
 // Sorting is useful for diagnosis but cannot repair a reordered journal
 // or turn manually supplied or explicitly provisional points into a pass.
 const ordered=doc=>doc.points.every((p,i)=>!i||p.t>doc.points[i-1].t);
 const admissible=pred.scoreEligible!==false&&pred.estimated!==true&&pred.channel!=='video_estimate'&&
  b.every(p=>p.scoreEligible!==false&&!p.estimated&&!p.manual&&p.source!=='video_estimate');
 const complete=ref.complete===true,eligible=ordered(ref)&&ordered(pred)&&admissible&&complete&&pred.complete===true&&coverageCertified&&team&&rulesValid(ref.rules)&&rulesValid(pred.rules)&&ref.rules.format===pred.rules.format&&ref.rules.setsToWin===pred.rules.setsToWin;
 const score=(journal,doc)=>{if(!team||!rulesValid(doc.rules))return null;try{return scoreJournal(journal,doc.rules);}catch(e){return {status:'invalid',reason:e.message,finished:false};}};
 const refScore=complete?score(a,ref):null,predScore=pred.complete===true?score(b,pred):null;
 const scoreEqual=eligible&&refScore?.finished&&predScore?.finished?JSON.stringify(refScore.setScores)===JSON.stringify(predScore.setScores):null;
 return {matchId:ref.matchId,clockId:ref.clockId,coordinateSystem:ref.coordinateSystem,channel:pred.channel??'unspecified',referenceComplete:complete,predictionComplete:pred.complete===true,coverageCertified,fullMatchEligible:eligible,fullMatchPass:eligible&&scoreEqual===true&&wrong===0&&missed===0&&unmatched.length===0,counts:{reference:n,predicted:m,correct,wrong,missed,unmatched:unmatched.length,extra:complete?unmatched.length:null},metrics:{winnerRecall:n?correct/n:null,winnerPrecision:complete&&m?correct/m:null,matchedWinnerAccuracy:correct+wrong?correct/(correct+wrong):null,meanTimeError:correct+wrong?rows.reduce((s,r)=>s+(r.timeError??0),0)/(correct+wrong):null},score:{reference:refScore,predicted:predScore,equal:scoreEqual},coverage:pred.coverage??null,rows,unmatchedPredictions:unmatched.map(p=>({point:p,status:complete?'extra':'unlabelled'}))};
}
function scoreJournal(points,{format='advantage',setsToWin=2}={}){
 if(!['advantage','golden'].includes(format)||![1,2,3].includes(setsToWin))throw Error('unsupported scoring rules');
 let p=[0,0],g=[0,0],s=[0,0],setScores=[],tie=false,finished=false;
 for(const row of points){
  if(finished)throw Error('points after match finished');
  const t=row.team;if(![0,1].includes(t))throw Error('stable team required');
  p[t]++;const lead=p[t]-p[1-t],sum=p[0]+p[1];
  if(tie){if(p[t]>=7&&lead>=2){g[t]++;setScores.push(g.slice());s[t]++;g=[0,0];p=[0,0];tie=false;}}
  else if(p[t]>=4&&(lead>=2||format==='golden'&&sum===7)){
   g[t]++;p=[0,0];
   if(g[t]>=6&&g[t]-g[1-t]>=2){setScores.push(g.slice());s[t]++;g=[0,0];}
   else if(g[0]===6&&g[1]===6)tie=true;
  }
  finished=s[t]>=setsToWin;
 }
 return {sets:s,setScores,games:g,points:p,tiebreak:tie,finished};
}
module.exports={evaluateMatch,scoreJournal};
if(require.main===module){
 const fs=require('node:fs');const [ref,pred,output]=process.argv.slice(2);
 if(!ref||!pred)throw Error('Usage: node benchmark/match-benchmark.js reference.json predictions.json [report.json]');
 const r=evaluateMatch(JSON.parse(fs.readFileSync(ref,'utf8')),JSON.parse(fs.readFileSync(pred,'utf8')));
 const body=JSON.stringify(r,null,2)+'\n';if(output)fs.writeFileSync(output,body);else process.stdout.write(body);
}
