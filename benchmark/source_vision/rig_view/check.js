'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||__dirname+'/index.html','utf8');
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
const noop=()=>{};
function element(){
 let e={children:[],classList:{toggle:noop},insertBefore(child){this.children.push(child)},appendChild(child){this.children.push(child)},style:{},checked:true,value:'0.5'};
 e.querySelector=()=>element();
 const ctx=new Proxy({canvas:e,createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),createLinearGradient:()=>({addColorStop:noop})},{get:(target,key)=>target[key]||noop});
 e.getContext=()=>ctx;
 return e;
}
const el={};
const doc={addEventListener:noop,createElement:element,querySelector:id=>el[id]??=element(),getElementById:id=>el[id]??=element()};
const ctx=vm.createContext({document:doc,performance,requestAnimationFrame:noop,cancelAnimationFrame:noop,console,assert});
vm.runInContext(script+String.raw`
assert.equal(views.length,4);assert(rows.length>3);
console.log('First selected',current,$('time').textContent,views.map(v=>v.status.textContent));
for(let i=0;i<markers.length;i++){
 const btn=$('jump').children[i];
 if(!btn.disabled){btn.onclick();assert(markers[i][1](rows[current]));}
}
$('scrub').oninput({target:{value:'0'}});
assert.equal(current,0);
$('next').onclick();assert.equal(current,1);
$('back').onclick();assert.equal(current,0);
$('overlay').checked=false;$('overlay').onchange();
$('ground').checked=false;$('ground').onchange();
$('play').onclick();assert(playing);loop(epoch+500);assert(current>0);$('play').onclick();assert(!playing);
seek(1e6);assert.equal(current,rows.length-1);
for(let i=0;i<rows.length;i+=40)paint(i);
console.log('PASS',rows.length,visible.length,both.length);
`,ctx);
