function replay(runtime,block,layout,A,B){
 const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime)||block.indexOf("(()=>{")<0)throw Error("Legacy extraction changed; update adapter explicitly");
 const source=runtime.replace(hook,"window.SWOOSH=")+block.slice(0,block.indexOf("(()=>{"))+layout;
 const api=Function("document","window","requestAnimationFrame","cancelAnimationFrame",source+"\nreturn {judgeSwoosh11,makeSwoosh11,makeSwoosh14};")(document,{},()=>1,noop);
 const rows=[];
 function check(id,frames,cams,baseline){
  const v=api.judgeSwoosh11(frames,cams),d=v.decision??null,old=baseline?.decision??null;
  rows.push({id,frames:frames.length,observed:d?.winnerSide??null,baseline:old?.winnerSide??null,t:d?.readyAt??null,baselineT:old?.readyAt??null,changed:(d?.winnerSide??null)!==(old?.winnerSide??null)||(d?.readyAt??null)!==(old?.readyAt??null)});
 }
 for(const r of A.rows){const m=r.modes["0.12"];if(m.tested)check(r.id,m.frames,api.makeSwoosh11(.12),m.verdict)}
 for(const r of B.rows){const m=r.compare["25"];if(Array.isArray(m.packed))check(r.id,m.packed,api.makeSwoosh14(.12,25),m.filtered)}
 return {rows,clips:rows.length,frames:rows.reduce((s,r)=>s+r.frames,0),decisions:rows.filter(r=>r.observed!==null),differences:rows.filter(r=>r.changed)};
}
module.exports={replay};
