const vm=require("vm");
const {make,ctx,data}=require('./packets.js');
const inspect=vm.runInContext(`(z)=>z.packets.filter(f=>f.t>36.77&&f.observations.length).map(f=>[f.t,...f.observations.map(o=>{
const c=z.cams.find(c=>c.id===o.id),d=normaliseObservation(c,o);
return {id:o.id,at: [-.075,-.15,-.25,-.4,-.6].map(x=>{const t=(x-c.position.x)/d.x;const p=add(c.position,mul(d,t));return [x,+p.y.toFixed(2),+p.z.toFixed(2)]})};
})])`,ctx);
const f=vm.runInContext(`z=>z.packets.filter(f=>f.t>36.86&&f.observations.length).map(f=>[f.t,...f.observations.map(o=>{const c=z.cams.find(c=>c.id===o.id),d=normaliseObservation(c,o);const min=add(c.position,mul(d,.045/dot(d,c.forward)));return [o.id,min,d];})])`,ctx);
for (let m of ['face','mesh'])console.log(m,JSON.stringify(f(make(data,m))));
