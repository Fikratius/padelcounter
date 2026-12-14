'use strict';
// Research only. Input: registered grayscale residual images, independent
// noise estimate, and a finite motion proposal bank. No truth positions enter
// detection; inferred positions must never be treated as measured rays.
function kernel(sigma=.85){
 const k=[];let mean=0;
 for(let y=-3;y<=3;y++)for(let x=-3;x<=3;x++){const w=Math.exp(-(x*x+y*y)/(2*sigma*sigma));k.push({x,y,w});mean+=w;}
 mean/=k.length;let n=0;for(const p of k){p.w-=mean;n+=p.w*p.w;}
 for(const p of k)p.w/=Math.sqrt(n);return k;
}
function sample(f,x,y){
 const i=Math.floor(x),j=Math.floor(y),a=x-i,b=y-j;
 if(i<0||j<0||i+1>=f.width||j+1>=f.height)return NaN;
 const q=j*f.width+i,p=f.pixels;return (1-b)*((1-a)*p[q]+a*p[q+1])+b*((1-a)*p[q+f.width]+a*p[q+f.width+1]);
}
function response(f,x,y,k,noise){
 let v=0;for(const p of k){const z=sample(f,x+p.x,y+p.y);if(!Number.isFinite(z))return NaN;v+=p.w*z;}return v/noise;
}
function detect(frames,proposals,{noise=1,threshold=5,margin=.5,minSupport=3,sigma=.85}={}){
 if(!Number.isFinite(noise)||noise<=0||frames.length<3||!frames.every((f,i)=>Number.isFinite(f.t)&&(!i||f.t>frames[i-1].t)&&f.pixels.length===f.width*f.height))throw Error('invalid image sequence');
 const k=kernel(sigma),t=frames[0].t,rank=[];
 for(const p of proposals){
  if(![p.x,p.y,p.vx,p.vy].every(Number.isFinite))continue;
  const z=frames.map(f=>response(f,p.x+p.vx*(f.t-t),p.y+p.vy*(f.t-t),k,noise));
  if(z.some(x=>!Number.isFinite(x)))continue;
  const support=z.filter(x=>x>1).length;
  // Correlation and trial count affect the null distribution. This score is
  // not a probability; calibrate threshold on held-out real negative windows.
  const score=z.reduce((a,b)=>a+b,0)/Math.sqrt(z.length);
  if(support>=minSupport)rank.push({p,score,support,peak:Math.max(...z)});
 }
 rank.sort((a,b)=>b.score-a.score);const best=rank[0];if(!best)return null;
 const end=p=>[p.x+p.vx*(frames.at(-1).t-t),p.y+p.vy*(frames.at(-1).t-t)];
 const rival=rank.find(r=>Math.hypot(r.p.x-best.p.x,r.p.y-best.p.y)>2||Math.hypot(...end(r.p).map((v,i)=>v-end(best.p)[i]))>2);
 if(best.score<threshold||(rival&&best.score-rival.score<margin))return null;
 return {...best,xy:end(best.p),t:frames.at(-1).t,confirmed:false,identityCertified:false,observed:false,source:'temporal_pixel_hypothesis'};
}
module.exports={detect,response,kernel};
