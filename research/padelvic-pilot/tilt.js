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
 const proj=(c,p)=>{
 const h=sub(p,c.position),fw=dot(h,c.forward),vertical=h.z, ca=Math.cos(c.tilt*RAD),sa=Math.sin(c.tilt*RAD);
 const d=fw*ca+vertical*sa,vz=vertical*ca-fw*sa;
 return d>.045?{u:.5+dot(h,c.right)/(2*d*TANH),v:.5-vz/(2*d*TANV),d}:null;
 };
 const samples=D.tracks.filter(x=>D.positions[x.frame]&&(x.frame>=1824&&x.frame<=1851||x.frame<1500));
 const restored=[];
 for(const a of [-30,-25,-20,-15,-10,0,10,15,20,25,30]) for(const b of [-30,-25,-20,-15,-10,0,10,15,20,25,30]){
 const cameras=makeCameras('face').map((c,i)=>({...c,tilt:i%2===0?a:b}));
 let both=0,net=0,exact=[];
 for(const x of samples){
 const p=D.positions[x.frame],pp=Array.from({length:4},(_,i)=>({x:p[9+2*i]-10,y:p[8+2*i]-5,z:0,r:.25,h:1.75})); const q={x:x.xyz[1]-10,y:x.xyz[0]-5,z:x.xyz[2]};
 const vis=cameras.filter(c=>{const h=proj(c,q);return h&&h.u>=0&&h.u<=1&&h.v>=0&&h.v<=1&&!hitsPlayer(c,q,pp);}).length;
 if(vis>=2){if(x.frame>=1824)net++;else both++;}
 if([1841,1842,1845,1848,1850].includes(x.frame))exact.push(vis);
 }
 restored.push({a,b,both,net,exact});
 }
 return {baseline:restored.find(x=>x.a===0&&x.b===0),best:restored.filter(x=>x.exact[4]>=2).sort((a,b)=>b.net-a.net||b.both-a.both).slice(0,5),maxLast:Math.max(...restored.map(r=>r.exact[4]))};
}`,ctx);
console.log(JSON.stringify(test(data)));
