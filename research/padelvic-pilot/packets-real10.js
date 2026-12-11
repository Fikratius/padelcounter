const fs=require('fs'),vm=require('vm');
const p='SWOOSH-PadelVic-real-match.html';
const scripts = [...fs.readFileSync(p,'utf8').matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const nodes = new Map(), noop=()=>{};
const leaf = (name)=>({id:name,value:'',checked:false,style:{},dataset:{},addEventListener:noop,getContext:()=>new Proxy({}, {get:()=>noop}),querySelectorAll:()=>[],classList:{add:noop,remove:noop,toggle:noop},getBoundingClientRect:()=>({width:800,height:480})});
const doc={getElementById(name){if(!nodes.has(name)){const x=leaf(name);x.textContent=scripts.find(a=>a[1].includes('id="'+name+'"'))?.[2]||'';nodes.set(name,x);}return nodes.get(name)},querySelectorAll:()=>[],addEventListener:noop};
const ctx=vm.createContext({document:doc,window:{},console,Math,performance,atob,Uint8Array,TextDecoder,requestAnimationFrame:noop,Intl,structuredClone,setTimeout,clearTimeout,DataView});
for(const s of scripts.slice(0,2))if(!s[1].includes('id='))vm.runInContext(s[2].replace(/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s,'window.SWOOSH='),ctx);
const data=JSON.parse(fs.readFileSync("track1.json"));
const make=vm.runInContext(`(D,mount,lower=1150,upper=1851,step=1,noPlayers=false)=>{
 const by=new Map(D.tracks.map(o=>[o.frame,o])),cams=makeCameras(mount),packets=[];
 for(let f=lower;f<=upper;f+=step){
  const r=by.get(f),p=D.positions[f],ob=[];
  if(r&&(p||noPlayers)){const pp=noPlayers?[]:Array.from({length:4},(_,i)=>({x:p[9+2*i]-10,y:p[8+2*i]-5,z:0,r:.25,h:1.75})); const q={x:r.xyz[1]-10,y:r.xyz[0]-5,z:r.xyz[2]}; for(const c of cams){const k=observe(c,q,pp);if(k.ok)ob.push({id:c.id,u:Math.round(k.q.u*W*8)/8,v:Math.round(k.q.v*H*8)/8});}}
  packets.push({t:f/50,observations:ob});
 }
 return {cams,packets,r:reconstruction(packets,cams)};
}`,ctx);
if(require.main===module) for(const m of ['face','mesh']){
 const z=make(data,m);console.log(m,JSON.stringify(z.packets.filter(f=>f.t>36.45&&f.observations.length))); console.log('stereo',JSON.stringify(z.r.filter(f=>f.t>36.45)));
}
module.exports={make,ctx,data};
