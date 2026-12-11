const {ctx,project,judge}=require('./train-layout.js'), fs=require('fs');
const dirs=['dev-frozen.json','hold-frozen.json'];
const bank=dirs.flatMap(p=>require('./'+p));
const positions=require('./positions.json');
const layout=require('./locked-layout.json');
const refs=fs.existsSync('real14/review.json')?require('./review.json'):{};
const clean=tr=>tr.filter(q=>q.sep<=.090&&q.support>=2&&q.score>=.8);
function continuous(tr){
 const out=[];
 for(let i=0;i<tr.length;i++){
  const p=tr[i], lo=tr[i-1],hi=tr[i+1]; 
  if(!lo||!hi)continue;
  const a=p.t-lo.t,b=hi.t-p.t;
  if(!(a>.01&&b>.01&&Math.max(a,b)<=.123))continue;
  const pred=lo.xyz.map((x,j)=>x+(hi.xyz[j]-x)*a/(a+b)+(j===2?4.905*a*b:0));
  const dist=Math.hypot(...p.xyz.map((x,j)=>x-pred[j])), speed=Math.hypot(...p.xyz.map((x,j)=>x-lo.xyz[j]))/a;
  if(dist<=.22&&speed>=2.6&&speed<=40)out.push(p);
 }
 return out;
}
const colors=sign=>sign===1?'дальней':sign===-1?'ближней':'';
const out=[];
for(const r of bank){
 const has=fs.existsSync('real14/clip-'+r.id+'.json');
 if(!has)continue;
 const clip=require('./clip-'+r.id+'.json');
 const tr=clip.tracks;
 const ok=continuous(clean(tr));
 const rr={...r,startframe:Math.round(r.start*50),endframe:Math.round(r.end*50),rate:25};
 const compare={};
 for(const yaw of [25,layout.picked.yaw]){
  const raw=project({tracks:tr,positions},rr,.12,yaw);
  const filtered=project({tracks:ok,positions},rr,.12,yaw);
  compare[yaw]={raw:judge(raw.frames,raw.cams),filtered:judge(filtered.frames,filtered.cams),packed:filtered.frames,stats:{available:filtered.frames.length,withPositions:filtered.withPositions,source:filtered.source,sourceWithPositions:filtered.sourceWithPositions,any:filtered.any,both:filtered.both}};
 }
 const ref=refs[r.id]??{state:'unreviewed',note:'Победитель не размечен'};
 out.push({...r,ref,original:tr.length,filtered:ok.length,widths:clip.frames,shift:clip.shift,tracks:ok,compare});
 console.log(r.id,r.split,r.marker,tr.length,ok.length,ref.state,Object.entries(compare).map(([k,x])=>[k,x.stats.withPositions,x.stats.any,x.stats.both,colors(x.raw.decision?.winnerSide),colors(x.filtered.decision?.winnerSide)]));
}
fs.writeFileSync('real14/eval.json',JSON.stringify({layout,rows:out}));
