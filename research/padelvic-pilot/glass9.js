/* SWOOSH v9 rear glass: observations only, no source metadata/expected winner.
   Motion-consistent cross-net handoff is supporting evidence, not a way to
   exclude a hidden physically indistinguishable racket touch. */
// Uses the v8 script's camera projection, sizes, and tape/ball constants.
function classifyRearGlassV9({event:g,rebuilt:r,events,turnPoints=[],frames,cameras,gapLimit,strikes=[]}){
 const result=(kind,strikeSide=null,evidence=null)=>{
   const labels={
    'floor-first':'Сначала пол, потом стекло',
    'own-glass':'Своё стекло после удара, игра продолжается',
    'opponent-glass':'Прямо в заднее стекло соперника',
    'unknown':'Стекло видно; сторона последнего удара или порядок контактов не доказаны'
   };
   return {kind,strikeSide,winnerSide:kind==='opponent-glass'?g.side:null,label:labels[kind],
     reason:labels[kind],evidence};
 };
 const i=g.index,s=g.side;
 if(!r[i]||![1,-1].includes(s)||!r[g.before]||!(gapLimit>0))return result('unknown');
 const confirmed=strikes.filter(e=>e.confirmed===true&&[1,-1].includes(e.side)&&e.t<=g.t-.06).sort((a,b)=>b.t-a.t)[0];
 let j=g.before;
 while(j>0&&r[j].t-r[j-1].t<=gapLimit&&s*r[j-1].p.x>.06)j--;
 const safeTurns=(lo,hi)=>!turnPoints.some(u=>u.t>lo+.07&&u.t<hi-.05&&
   !events.some(e=>Math.abs(e.t-u.t)<.12));
 const floor=events.filter(e=>e.type==='floor'&&e.side===s&&e.index>=j&&e.index<i&&g.t-e.t>0&&
   (!confirmed||e.t>confirmed.t)).sort((a,b)=>b.t-a.t)[0];
 if(floor&&safeTurns(floor.t,g.t))return result(g.t-floor.t>.055?'floor-first':'unknown',null,{floorAt:floor.t});
 if(confirmed&&confirmed.side===s&&confirmed.t>=r[j].t-.03&&safeTurns(confirmed.t,g.t))
   return result('own-glass',s,{strikeAt:confirmed.t});
 const airToGlass=r.slice(j,i+1).every((a,k)=>a.p.z>.16&&
   (k===0||a.t-r[j+k-1].t<=gapLimit&&s*(a.p.x-r[j+k-1].p.x)>-.22));
 if(!airToGlass||!safeTurns(r[j].t,g.t)||r[j].p.z<.24||s*r[j].p.x>3.1||
    g.t-r[j].t>1.6||g.t-r[j].t<.14)return result('unknown');
 const entry=r[j];
 const lastPossible=frames.filter(f=>f.t<entry.t&&f.t>=entry.t-.48&&
   f.observations.some(o=>cameras.some(c=>c.id===o.id&&c.s===-s)));
 if(lastPossible.length<3)return result('unknown');
 const launch=lastPossible.at(-1).t;
 if(confirmed&&(confirmed.side!==-s||confirmed.t>launch+.03))return result('unknown');
 const select=frames.filter(f=>f.t>=launch-.055&&f.t<=entry.t+.055&&f.observations.length);
 const center=(launch+entry.t)*.5,scale=.20;
 const guessV=Math.max(2,s*(r[Math.min(g.before,j+4)].p.x-entry.p.x)/(r[Math.min(g.before,j+4)].t-entry.t||.05));
 const guessT=entry.t-s*entry.p.x/guessV;
 const row=(n,t)=>[n.x,n.x*t,n.y,n.y*t,n.z,n.z*t,n.z*t*t];
 const A=Array.from({length:7},()=>Array(7).fill(0)),B=Array(7).fill(0),addRow=(v,b,w)=>{
   for(let p=0;p<7;p++){B[p]+=w*v[p]*b;for(let q=0;q<7;q++)A[p][q]+=w*v[p]*v[q];}
 };
 const byCam=new Map(cameras.map(c=>[c.id,c]));
 const D=[{x:1,y:0,z:0},{x:0,y:1,z:0},{x:0,y:0,z:1}];
 const close=r.slice(j,i).filter(a=>a.t<=entry.t+.055);
 if(close.length<3)return result('unknown');
 for(const a of close)for(let k=0;k<3;k++){
   const h=D[k],v=k===0?a.p.x:k===1?a.p.y:a.p.z;
   addRow(row(h,(a.t-center)/scale),v,.65);
 }
 for(const f of select)for(const o of f.observations){
   const c=byCam.get(o.id);if(!c)continue;
   const d=(2*o.u/W-1)*TANH,e=(1-2*o.v/H)*TANV;
   for(const n of [{x:c.right.x-d*c.forward.x,y:c.right.y-d*c.forward.y,z:-d*c.forward.z},
     {x:-e*c.forward.x,y:-e*c.forward.y,z:1-e*c.forward.z}]){
       addRow(row(n,(f.t-center)/scale),n.x*c.position.x+n.y*c.position.y+n.z*c.position.z,Math.pow(.8/Math.max(.35,Math.abs((f.t-guessT)*guessV)),2));
   }
 }
 const M=A.map((a,k)=>[...a,B[k]]);
 for(let k=0;k<7;k++){
   let l=k;for(let u=k+1;u<7;u++)if(Math.abs(M[u][k])>Math.abs(M[l][k]))l=u;
   if(Math.abs(M[l][k])<1e-8)return result('unknown');
   [M[k],M[l]]=[M[l],M[k]];
   for(let u=k+1;u<7;u++){
     const a=M[u][k]/M[k][k];for(let v=k;v<=7;v++)M[u][v]-=a*M[k][v];
   }
 }
 const q=Array(7).fill(0);
 for(let k=6;k>=0;k--){
   let z=M[k][7];for(let v=k+1;v<7;v++)z-=M[k][v]*q[v];q[k]=z/M[k][k];
 }
 const at=t=>{const u=(t-center)/scale;return {x:q[0]+q[1]*u,y:q[2]+q[3]*u,z:q[4]+q[5]*u+q[6]*u*u};};
 if(s*q[1]/scale<2||Math.hypot(q[1],q[3])/scale>50||Math.abs(q[6]*2/scale**2)>23)return result('unknown');
 const crossTime=center-scale*q[0]/q[1],cross=at(crossTime);
 if(Math.abs(cross.y)>4.65||cross.z<TAPE+R+.04||cross.z>3.6)return result('unknown');
 const before=[],after=[];let errSq=0,errMax=0,n=0;
 for(const f of select){
   const p=at(f.t);let origin=false,arrival=false;
   for(const o of f.observations){
      const c=byCam.get(o.id);if(!c)continue;
      const pr=project(c,p);if(!pr)return result('unknown');
      const err=Math.hypot(pr.u*W-o.u,pr.v*H-o.v);
      errSq+=err*err;errMax=Math.max(errMax,err);n++;
      origin||=c.s===-s&&s*p.x<-.14;
      arrival||=c.s===s&&s*p.x>.14;
   }
   if(origin)before.push(f.t);
   if(arrival)after.push(f.t);
 }
 if(before.length<3||after.length<3||before.at(-1)>crossTime||after[0]<crossTime||
    after[0]-before.at(-1)>.105||Math.sqrt(errSq/n)>5.2||errMax>10.5)
   return result('unknown',null,{crossTime,before:before.length,after:after.length,blackout:before.length&&after.length?after[0]-before.at(-1):null,rmsPx:Math.sqrt(errSq/n),peakPx:errMax});
 // A modest receiving-side redirection can be a new hit even when x
 // remains outward and the net handoff fits. Check heading through flight.
 const endBefore=g.before, velocity=Math.hypot(q[1],q[3]);
 for(let a=j,b=j+1;a<endBefore;a++){
   b=Math.max(b,a+1);while(b<=endBefore&&r[b].t-r[a].t<.070)b++;
   if(b>endBefore)break;
   const dt=r[b].t-r[a].t,dx=(r[b].p.x-r[a].p.x)/dt,dy=(r[b].p.y-r[a].p.y)/dt,v=Math.hypot(dx,dy);
   if(v>1&&(dx*q[1]+dy*q[3])/(v*velocity)<Math.cos(.24))
     return result('unknown',null,{possibleNewStrikeAt:r[a].t});
 }
 const seenFit=close.every(a=>{const p=at(a.t);return Math.hypot(a.p.x-p.x,a.p.y-p.y,a.p.z-p.z)<.25;});
 if(!seenFit||!safeTurns(before.at(-1),g.t))return result('unknown');
 return result('opponent-glass',-s,{crossTime,blackout:after[0]-before.at(-1),rmsPx:Math.sqrt(errSq/n)});
}
