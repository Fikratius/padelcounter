const {ctx}=require('./packets9.js'),vm=require('vm');
const rr=vm.runInContext(`(()=>{
function clip(k){
 const y0=1.6, opts={fault:{y:1.75,z:1.16},valid:{y:-1.6,z:1.36},let:{y:-1.50,z:.89}};
 const tries=k.split(',');
 const p=[], gaps=[];
 for(let i=0;i<tries.length;i++){
  const t=i*2.9,{y,z}=opts[tries[i]];
  const slow=tries[i]==='let';
  const seq=[[0,-7.8,y0,.92],[.32,-7.8,y0,R],[.55,-7.8,y0,.61],
    [.76,-3.9,lerp(y0,y,.27),1.08],[.94,0,lerp(y0,y,.56),z],
    [slow?1.34:1.21,4.2,y,R],[slow?1.56:1.45,5.25,y*.99,.32],
    [slow?1.80:1.68,6.35,y*.96,R],[slow?2.02:1.90,7.15,y*.96,.24]];
  p.push(...seq.map(q=>P(t+q[0],...q.slice(1))));
  if(i<tries.length-1)gaps.push([t+seq.at(-1)[0]+.001,t+2.9-.001]);
 }
 return {duration:p.at(-1).t,p,hidden:gaps};
}
const out=[];
for(const name of ['fault','fault,fault','valid','let','fault,let,fault']){
 const s=clip(name);
 for(const m of ['face','mesh']){
  const a=runSyntheticRef(s,()=>[],m,120);
  const cc=makeCameras(m);const rw=reconstruction(makeSensorPackets(s,cc,120,()=>[]),cc);
  const gaps=rw.map((q,i)=>i>0&&q.t-rw[i-1].t>.045?[rw[i-1].t.toFixed(3),q.t.toFixed(3),rw[i-1].p.x.toFixed(2),q.p.x.toFixed(2)]:null).filter(Boolean);
  out.push({name,m,gaps,decision:a.decision?.kind??null,winner:a.decision?.winnerSide??null,log:a.serveLog,events:a.events});
 }
}
return out;
})()`,ctx);
for(const a of rr)console.log(JSON.stringify(a));
