const fs=require('fs'),vm=require('vm');
const p='../swoosh-real-match/SWOOSH-real-referee-v6.html';
const scripts = [...fs.readFileSync(p,'utf8').matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const nodes = new Map(), noop=()=>{};
const leaf = (name)=>({id:name,value:'',checked:false,style:{},dataset:{},addEventListener:noop,getContext:()=>new Proxy({}, {get:()=>noop}),querySelectorAll:()=>[],classList:{add:noop,remove:noop,toggle:noop},getBoundingClientRect:()=>({width:800,height:480})});
const doc={getElementById(name){if(!nodes.has(name)){const x=leaf(name);x.textContent=scripts.find(a=>a[1].includes('id="'+name+'"'))?.[2]||'';nodes.set(name,x);}return nodes.get(name)},querySelectorAll:()=>[],addEventListener:noop};
const ctx=vm.createContext({document:doc,window:{},console,Math,performance,atob,Uint8Array,TextDecoder,requestAnimationFrame:noop,Intl,structuredClone,setTimeout,clearTimeout,DataView});
for(const s of scripts)if(!s[1].includes('id='))vm.runInContext(s[2].replace(/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s,'window.SWOOSH='),ctx);
const data=JSON.parse(fs.readFileSync("track1.json"));
for(const f of [1451,1841,1842,1845,1848,1850]) {
 const r=data.tracks.find(x=>x.frame===f),p=data.positions[f];
 if(!p||!r)continue;
 const inspect=vm.runInContext(`(r,p)=>{const pp=Array.from({length:4},(_,i)=>({x:p[9+2*i]-10,y:p[8+2*i]-5,z:0,r:.25,h:1.75})); const q={x:r.xyz[1]-10,y:r.xyz[0]-5,z:r.xyz[2]};return ["face","mesh"].map(m=>makeCameras(m).map(c=>observe(c,q,pp).why))}`,ctx);
 console.log(f,r.t,r.xyz,JSON.stringify(inspect(r,p)));
}
