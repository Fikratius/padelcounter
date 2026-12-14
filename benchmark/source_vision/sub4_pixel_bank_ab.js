'use strict';
const fs=require('node:fs');
const {detect,detectScaleBank}=require('../../engine/vision/temporal-pixel');
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296;};}
function main(out){
 const result=[],N=9,w=48,h=36,fps=100,proposals=[];
 for(let x=12;x<=18;x++)for(let y=10;y<=16;y++)for(const vx of [50,70,90])for(const vy of [20,40,60])proposals.push({x,y,vx,vy});
 for(const diameter of [1.5,2,3,4])for(const contrast of [7,10]){
  const counts={singleScale:{correct:0,wrong:0,negative:0},scaleBank:{correct:0,wrong:0,negative:0}},trials=24;
  for(let trial=0;trial<trials;trial++){
   const rand=rng(8927+trial*971+diameter*103+contrast*19|0),x=14+2*rand(),y=12+2*rand(),vx=70+(rand()-.5)*16,vy=40+(rand()-.5)*16,ax=(rand()-.5)*100,ay=(rand()-.5)*100,noise=5;
   const frames=[],nulls=[],s=Math.max(.5,diameter/2.355);
   let truth;
   for(let i=0;i<N;i++){
    const t=i/fps,a=new Float64Array(w*h),b=new Float64Array(w*h),cx=x+vx*t+.5*ax*t*t,cy=y+vy*t+.5*ay*t*t;
    truth=[cx,cy];
    for(let j=0;j<a.length;j++){
     const xx=j%w,yy=Math.floor(j/w),n=noise*Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand());
     const clutter=5*Math.exp(-((xx-20)**2+(yy-18)**2)/2)+3*Math.sin(xx*.25+yy*.3)+4*Math.exp(-((xx-(26-40*t))**2+(yy-(22+30*t))**2)/2);
     b[j]=n+clutter;
     a[j]=b[j]+contrast*Math.exp(-((xx-cx)**2+(yy-cy)**2)/(2*s*s));
    }
    frames.push({t,width:w,height:h,pixels:a});nulls.push({t,width:w,height:h,pixels:b});
   }
   for(const [name,fn] of [['singleScale',detect],['scaleBank',detectScaleBank]]){
    const c=counts[name],options={noise,threshold:5,margin:.5};
    const q=fn(frames,proposals,options),n=fn(nulls,proposals,options);
    if(q){if(Math.hypot(q.xy[0]-truth[0],q.xy[1]-truth[1])<=2)c.correct++;else c.wrong++;}
    c.negative+=+!!n;
   }
  }
  const r={diameter,contrast,trials,counts};result.push(r);console.log(JSON.stringify(r));
 }
 fs.writeFileSync(out,JSON.stringify({result,scoreEligible:false,limitations:['Synthetic residual ROIs with Gaussian FWHM, illustrative contrast/noise, bounded motion bank.','No actual B0224 pixels, real PSF, sensor gain, shutter or calibrated false-positive rate.','Scale selection uses shared pixels; threshold not empirically calibrated.','No automatic score or production threshold change.']},null,2));
}
main(process.argv[2]);
