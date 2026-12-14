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
function positionAt(p,f,i,t){return p.points?p.points[i]:[p.x+p.vx*(f.t-t),p.y+p.vy*(f.t-t)];}
function rankPaths(frames,proposals,{noise=1,minSupport=3,sigma=.85}={}){
 if(!Number.isFinite(noise)||noise<=0||frames.length<3||!frames.every((f,i)=>Number.isFinite(f.t)&&(!i||f.t>frames[i-1].t)&&f.pixels.length===f.width*f.height))throw Error('invalid image sequence');
 const k=kernel(sigma),t=frames[0].t,rank=[];
 for(const p of proposals){
  if(p.points?(!Array.isArray(p.points)||p.points.length!==frames.length||p.points.some(q=>!Array.isArray(q)||q.length!==2||!q.every(Number.isFinite))):![p.x,p.y,p.vx,p.vy].every(Number.isFinite))continue;
  const z=frames.map((f,i)=>response(f,...positionAt(p,f,i,t),k,noise));
  if(z.some(x=>!Number.isFinite(x)))continue;
  const support=z.filter(x=>x>1).length;
  // Correlation and trial count affect the null distribution. This score is
  // not a probability; calibrate threshold on held-out real negative windows.
  const score=z.reduce((a,b)=>a+b,0)/Math.sqrt(z.length);
  if(support>=minSupport)rank.push({p,score,support,peak:Math.max(...z),responses:z});
 }
 return rank.sort((a,b)=>b.score-a.score);
}
function pathDistance(a,b,frames){const t=frames[0].t;return Math.max(...frames.map((f,i)=>Math.hypot(...positionAt(a,f,i,t).map((v,j)=>v-positionAt(b,f,i,t)[j]))));}
function detect(frames,proposals,{threshold=5,margin=.5,...options}={}){
 const rank=rankPaths(frames,proposals,options),t=frames[0].t,best=rank[0];if(!best)return null;
 const end=p=>positionAt(p,frames.at(-1),frames.length-1,t);
 const rival=rank.find(r=>{const indices=r.p.points||best.p.points?frames.map((_,i)=>i):[0,frames.length-1];return indices.some(i=>Math.hypot(...positionAt(r.p,frames[i],i,t).map((v,j)=>v-positionAt(best.p,frames[i],i,t)[j]))>2);});
 if(best.score<threshold||(rival&&best.score-rival.score<margin))return null;
 return {...best,xy:end(best.p),t:frames.at(-1).t,confirmed:false,identityCertified:false,observed:false,source:'temporal_pixel_hypothesis'};
}
// Keep spatially distinct alternatives; near-duplicates must not crowd the beam.
function alternatives(frames,proposals,{threshold=5,limit=8,scoreDrop=3,...options}={}){
 const ranked=rankPaths(frames,proposals,options),out=[];
 for(const r of ranked){if(r.score<threshold||r.score<ranked[0].score-scoreDrop)break;if(out.some(q=>pathDistance(q.p,r.p,frames)<=1.25))continue;out.push(r);if(out.length>=limit)break;}
 return out;
}
// Optional size bank. Multiple scales search the same pixels, not
// independent evidence. Extra score margin is a conservative prior and
// requires actual-camera null calibration before production use.
function detectScaleBank(frames,proposals,{scales=[.65,.85,1.25],threshold=5,scalePenalty=.45,margin=.5,...options}={}){
 if(!Array.isArray(scales)||!scales.length||scales.length>5||scales.some(x=>!Number.isFinite(x)||x<.45||x>2)||!Number.isFinite(scalePenalty)||scalePenalty<0)throw Error('invalid scale bank');
 const rank=scales.flatMap(sigma=>rankPaths(frames,proposals,{...options,sigma}).map(q=>({...q,sigma}))).sort((a,b)=>b.score-a.score);
 const best=rank[0],cutoff=threshold+scalePenalty*Math.log2(scales.length);
 if(!best||best.score<cutoff)return null;
 const rival=rank.find(r=>pathDistance(best.p,r.p,frames)>2);
 if(rival&&best.score-rival.score<margin)return null;
 const t=frames[0].t,last=frames.at(-1);
 return {...best,xy:positionAt(best.p,last,frames.length-1,t),t:last.t,confirmed:false,identityCertified:false,observed:false,source:'multiscale_temporal_pixel_hypothesis'};
}
module.exports={detect,detectScaleBank,response,kernel,positionAt,alternatives,pathDistance};
