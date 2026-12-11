const fs=require('fs'),vm=require('vm');
const p='../swoosh-real-match/SWOOSH-real-referee-v6.html';
const scripts = [...fs.readFileSync(p,'utf8').matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const nodes = new Map(), noop=()=>{};
const leaf = (name)=>({id:name,value:'',checked:false,style:{},dataset:{},addEventListener:noop,getContext:()=>new Proxy({}, {get:()=>noop}),querySelectorAll:()=>[],classList:{add:noop,remove:noop,toggle:noop},getBoundingClientRect:()=>({width:800,height:480})});
const doc={getElementById(name){if(!nodes.has(name)){const x=leaf(name);x.textContent=scripts.find(a=>a[1].includes('id="'+name+'"'))?.[2]||'';nodes.set(name,x);}return nodes.get(name)},querySelectorAll:()=>[],addEventListener:noop};
const ctx=vm.createContext({document:doc,window:{},console,Math,performance,atob,Uint8Array,TextDecoder,requestAnimationFrame:noop,Intl,structuredClone,setTimeout,clearTimeout,DataView});
for(const s of scripts)if(!s[1].includes('id='))vm.runInContext(s[2].replace(/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s,'window.SWOOSH='),ctx);
const py=JSON.parse(fs.readFileSync('bulk/track.json')); const pv0=JSON.parse(fs.readFileSync('track1.json')); py.rallies=py.rallies.slice(2,20); py.frames*=2;
const stats=vm.runInContext(`
(data) => {
const tracks=new Map(data.tracks.map(x=>[x.frame,x])), pos=data.positions;
return data.rallies.filter(x=>x.endframe<data.frames).map(x=>{
 const scenarios={}; const positionFrameCount=Array.from({length:x.endframe-x.startframe+1},(_,i)=>i+x.startframe).filter(f=>pos[f]).length; const gate=positionFrameCount>=(x.endframe-x.startframe+1)*0.45;
 for(const mount of gate?["face","mesh"]:["noPlayer"]){
  const cameras=makeCameras(mount==="noPlayer"?"face":mount),frames=[];
  let candidates=0,withPlayers=0,any=0,pairs=0,lastCandidate=-1,lastPair=-1;
  for(let f=x.startframe+(x.startframe%2);f<=x.endframe;f+=2){
   const row=tracks.get(f),obs=[];
   if(row){
    candidates++;lastCandidate=f;
    if(pos[f]||mount==="noPlayer"){
     if(pos[f])withPlayers++;
     const people=mount==="noPlayer"?[]:Array.from({length:4},(_,i)=>({x:pos[f][9+i*2]-10,y:pos[f][8+i*2]-5,z:0,r:.25,h:1.75}));
     const p={x:row.xyz[1]-10,y:row.xyz[0]-5,z:row.xyz[2]};
     for(const c of cameras){
      const o=observe(c,p,people);
      if(o.ok)obs.push({id:c.id,u:Math.round(o.q.u*W*8)/8,v:Math.round(o.q.v*H*8)/8});
     }
     if(obs.length)any++;
     if(obs.length>=2){pairs++;lastPair=f}
    }
   }
   frames.push({t:f/50,observations:obs});
  }
  scenarios[mount]={candidates,withPlayers,any,pairs,lastCandidate,lastPair,...refereeObservationOnly(frames,cameras)};
 }
 return {...x,positionFrameCount,rate:25,diagnostic:!gate,scenarios};
});
}
`,ctx)(py);
console.log(JSON.stringify(stats,null,2));
