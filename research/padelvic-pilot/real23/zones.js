const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {ctx}=require('../real14/train-layout.js');
const run=vm.runInContext(`(boxes,track)=>{
 const cams=makeSwoosh14(.12,25);
 const vis=(x,y,z,scope=true)=>cams.filter(c=>(!scope||c.s===Math.sign(x))&&observe(c,V(x,y,z),[]).ok).map(c=>c.id);
 const lens=(x,y,z,scope=true)=>cams.filter(c=>(!scope||c.s===Math.sign(x))&&(()=>{
  const p=project(c,V(x,y,z));return p&&p.u>=0&&p.u<=1&&p.v>=0&&p.v<=1;
 })()).map(c=>c.id);
 const map=boxes.map(({x0,x1,y0,y1,NX,NY,z,label})=>{
  const data=[];
  for(let i=0;i<NX;i++){const x=x0+(x1-x0)*(i+.5)/NX;
  for(let j=0;j<NY;j++){const y=y0+(y1-y0)*(j+.5)/NY;data.push(lens(x,y,z).length);}}
  return {x0,x1,y0,y1,NX,NY,z,label,data};
 });
 const p=track.map(q=>{const [w,h,z]=q.xyz,x=h-10,y=w-5;return {t:q.t,x,y,z,visible:vis(x,y,z),all:vis(x,y,z,false),lensAll:lens(x,y,z,false)};});
 const samples=[.50,.033].map(z=>[-1,1].map(s=>{
  let a=null,b=null;
  for(let k=1;k<=700;k++){
   const x=s*k/100;const n=lens(x,1.56,z).length;
   if(n>=1&&a===null)a=k/100;if(n===2&&b===null)b=k/100;
  }
  return {z,s,first:a,both:b};
 }));
 return {map,trace:p,cams:cams.map(c=>({id:c.id,p:c.position,s:c.s})),samples};
}`,ctx);
const raw=require('../real13/audit.json').find(x=>x.id===12);
const d=run([
 {x0:-10,x1:10,y0:-5,y1:5,NX:420,NY:210,z:.50,label:'full'},
 {x0:-1.6,x1:1.6,y0:-2.7,y1:2.7,NX:320,NY:540,z:.50,label:'zoom'},
 {x0:-1.6,x1:1.6,y0:-2.7,y1:2.7,NX:320,NY:540,z:.033,label:'floor'}
],raw.recovered.filter(x=>x.t>=195.98&&x.t<=196.16));
for(const t of d.trace)console.log(t);console.log(d.samples);
assert.ok(d.trace.filter(o=>[196.04,196.06].includes(o.t)).every(o=>!o.visible.length));
fs.writeFileSync('real23/zones.json',JSON.stringify({offset:raw.offset,...d}));
