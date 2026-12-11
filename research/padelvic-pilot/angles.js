const fs=require('fs'),vm=require('vm');
const p='../swoosh-real-match/SWOOSH-real-referee-v6.html';
const scripts = [...fs.readFileSync(p,'utf8').matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const nodes = new Map(), noop=()=>{};
const leaf = (name)=>({id:name,value:'',checked:false,style:{},dataset:{},addEventListener:noop,getContext:()=>new Proxy({}, {get:()=>noop}),querySelectorAll:()=>[],classList:{add:noop,remove:noop,toggle:noop},getBoundingClientRect:()=>({width:800,height:480})});
const doc={getElementById(name){if(!nodes.has(name)){const x=leaf(name);x.textContent=scripts.find(a=>a[1].includes('id="'+name+'"'))?.[2]||'';nodes.set(name,x);}return nodes.get(name)},querySelectorAll:()=>[],addEventListener:noop};
const ctx=vm.createContext({document:doc,window:{},console,Math,performance,atob,Uint8Array,TextDecoder,requestAnimationFrame:noop,Intl,structuredClone,setTimeout,clearTimeout,DataView});
for(const s of scripts)if(!s[1].includes('id='))vm.runInContext(s[2].replace(/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s,'window.SWOOSH='),ctx);
const data=JSON.parse(fs.readFileSync("track1.json"));
const test=vm.runInContext(`(D)=>{
 const frames=D.tracks.filter(x=>x.frame>=1824&&x.frame<=1851&&D.positions[x.frame]);
 return [0,10,15,20,25,30,35,40,45,50,55,60].map(angle=>{
 const cameras=makeCameras('face').map(c=>{const s=Math.sign(c.forward.x),y=Math.sign(c.forward.y),a=angle*RAD;const forward=V(s*Math.cos(a),y*Math.sin(a),0),right=V(-forward.y,forward.x,0);return {...c,forward,right};});
 const n=frames.map(x=>{
 const p=D.positions[x.frame],pp=Array.from({length:4},(_,i)=>({x:p[9+2*i]-10,y:p[8+2*i]-5,z:0,r:.25,h:1.75})); const q={x:x.xyz[1]-10,y:x.xyz[0]-5,z:x.xyz[2]};
 return [x.frame,cameras.filter(c=>observe(c,q,pp).ok).length];
 });
 return [angle,n.filter(x=>x[1]>=2).length,n.find(x=>x[0]===1845)?.[1],n.find(x=>x[0]===1850)?.[1]];
 });
}`,ctx);
console.log(JSON.stringify(test(data)));
