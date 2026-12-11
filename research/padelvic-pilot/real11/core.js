/* Two synchronized input cameras per half. Source 3D is used only by the
   virtual sensor generator; judging receives 2-D camera packets. */
function makeSwoosh11(baseline=.12){
 return makeCameras('mesh').map(c=>({...c,position:V(c.position.x,Math.sign(c.position.y)*baseline/2,c.position.z)}));
}
function stereo11(frames,cameras){
 const rows=[];
 for(const side of [-1,1]){
  const pair=cameras.filter(c=>c.s===side);
  if(pair.length!==2)continue;
  for(const x of reconstruction(frames,pair)){
   if(Math.sign(x.p.x)===side)rows.push({...x,side});
  }
 }
 rows.sort((a,b)=>a.t-b.t);
 // Competing stereo positions at one timestamp are ambiguous, not two balls.
 return rows.filter((x,i)=>Math.abs(x.t-(rows[i-1]?.t??-Infinity))>eps&&Math.abs(x.t-(rows[i+1]?.t??Infinity))>eps);
}
function handoffs11(rows){
 const out=[];
 for(let i=1;i<rows.length;i++){
  const a=rows[i-1],b=rows[i],back=rows[i-2],next=rows[i+1],dt=b.t-a.t;
  if(a.side===b.side)continue;
  const limit=.48;
  const followed=back&&next&&back.side===a.side&&next.side===b.side&&a.t-back.t<=.105&&next.t-b.t<=.105;
  let label='Разрыв между половинами';
  if(dt>0&&dt<=limit&&followed){
   const v1=mul(sub(a.p,back.p),1/(a.t-back.t)),v2=mul(sub(next.p,b.p),1/(next.t-b.t));
   const t0=-a.p.x/v1.x;
   const predicted=add(add(a.p,mul(v1,dt)),V(0,0,-G*dt*dt/2));
   if(v1.x*b.side>1&&v2.x*b.side>1&&t0>=0&&t0<=dt&&
      a.p.z+v1.z*t0-G*t0*t0/2>TAPE+R&&
      Math.abs(a.p.y+v1.y*t0)<=5&&
      Math.hypot(predicted.x-b.p.x,predicted.y-b.p.y,predicted.z-b.p.z)<.25+dt*1.1)
     label='Согласуется со свободным перелётом';
  }
  out.push({from:a.side,to:b.side,start:a.t,end:b.t,ms:Math.round(1000*dt),label});
 }
 return out;
}
function judgeSwoosh11(frames,cameras){
 const rows=stereo11(frames,cameras);
 // No synthetic samples through blind gaps, and no inferred trajectory is
 // used as proof of impact. The original observation-based referee scores.
 return {...refereeObservationOnly(frames,cameras,{pairStereo11:rows}),handoffs:handoffs11(rows)};
}
function packets11(data,r,baseline=.12){
 const cams=makeSwoosh11(baseline),step=50/r.rate,idx=new Map(data.tracks.map(o=>[o.frame,o]));
 const frames=[], diagnosticFrames=[], counts=Object.fromEntries(cams.map(c=>[c.id,0]));
 let withPositions=0,source=0,sourceWithPositions=0,any=0,both=0,optAny=0,optBoth=0,unknownOcclusionFrames=0,unknownOcclusionObservations=0;
 for(let f=r.startframe+(step===2?r.startframe%2:0);f<=r.endframe;f+=step){
  const row=idx.get(f),p=data.positions[f],ob=[],diagnostic=[];
  const valid=!!p&&p.length>=16&&p.slice(8,16).every(Number.isFinite);
  if(valid)withPositions++;
  if(row){
   source++;
   const q=V(row.xyz[1]-10,row.xyz[0]-5,row.xyz[2]),pair=cams.filter(c=>c.s===Math.sign(q.x));
   const geometric=pair.map(c=>({c,o:observe(c,q,[])})).filter(({o})=>o.ok);
   const visible=geometric.length;
   if(!valid){
    // Unknown occlusion is not evidence that the ball was actually visible.
    // These hypothetical packets are segregated from referee input.
    for(const {c,o} of geometric)diagnostic.push({id:c.id,u:Math.round(o.q.u*W*8)/8,v:Math.round(o.q.v*H*8)/8,occlusion:'unknown'});
    if(diagnostic.length)unknownOcclusionFrames++;
    unknownOcclusionObservations+=diagnostic.length;
   }
   if(visible)optAny++;
   if(visible===2)optBoth++;
   if(valid){
    sourceWithPositions++;
    const people=Array.from({length:4},(_,i)=>({x:p[9+2*i]-10,y:p[8+2*i]-5,r:.25,h:1.75}));
    for(const c of pair){
     const x=observe(c,q,people);
     if(!x.ok)continue;
     ob.push({id:c.id,u:Math.round(x.q.u*W*8)/8,v:Math.round(x.q.v*H*8)/8});
     counts[c.id]++;
    }
   }
  }
  if(ob.length)any++;
  if(ob.length===2)both++;
  frames.push({t:f/50,observations:ob});
  diagnosticFrames.push({t:f/50,hypotheticalObservations:diagnostic});
 }
 return {cams,frames,withPositions,source,sourceWithPositions,any,both,counts,optAny,optBoth,diagnosticFrames,unknownOcclusionFrames,unknownOcclusionObservations};
}
