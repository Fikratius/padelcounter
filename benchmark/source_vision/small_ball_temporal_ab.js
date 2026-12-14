'use strict';
const {detect}=require('./small_ball_temporal');
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296;};}
function run(){
 const result=[];
 for(const diameter of [1.5,2,3])for(const fps of [60,120]){
  let single=0,sequence=0,negative=0,wrong=0;
  for(let trial=0;trial<40;trial++){
   const random=rng(71+trial*97+fps*100),N=7,w=48,h=32;
   const x0=14+random()*2,y0=12+random()*2,vx=80,vy=40,noise=5;
   const props=[];for(let x=12;x<=18;x++)for(let y=10;y<=16;y++)for(const u of [60,80,100])for(const v of [20,40,60])props.push({x,y,vx:u,vy:v});
   const frames=[],nulls=[];
   for(let i=0;i<N;i++){
    const t=i/fps,a=new Float64Array(w*h),b=new Float64Array(w*h);
    for(let j=0;j<a.length;j++){
     const n=noise*Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random());
     const xx=j%w,yy=Math.floor(j/w),s=Math.max(.65,diameter/2.355);
     // A weak Gaussian spot, a static residual distractor, and random noise.
     const clutter=5*Math.exp(-((xx-20)**2+(yy-18)**2)/2);
     b[j]=n+clutter;
     a[j]=b[j]+7*Math.exp(-((xx-x0-vx*t)**2+(yy-y0-vy*t)**2)/(2*s*s));
    }
    frames.push({t,width:w,height:h,pixels:a});nulls.push({t,width:w,height:h,pixels:b});
   }
   const opts={noise,threshold:5,margin:.5};
   const hit=detect(frames,props,opts),falseHit=detect(nulls,props,opts);
   if(falseHit)negative++;
   if(hit){const e=Math.hypot(hit.xy[0]-x0-vx*frames.at(-1).t,hit.xy[1]-y0-vy*frames.at(-1).t);
    if(e<=2){sequence++;single+=+(hit.peak>=5);}else wrong++;}
  }
  result.push({diameter,fps,trials:40,correctSequence:sequence,correctSequenceWithSingleFrameAbove5:single,wrongSequence:wrong,negativeDetections:negative});
 }
 return {result,limitations:['Synthetic Gaussian spots in 48x32 residual ROIs, not actual B0224 frames.','Diameter is Gaussian FWHM; contrast and noise are illustrative, not calibrated.','Proposal bank bounded by ROI and motion prior; no full-frame search.','Single-frame count is within successful sequence hypotheses, not a separate baseline detector.','No camera or scoring changes.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
