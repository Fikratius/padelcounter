'use strict';
// Smoke test for the inline renderer and links. Video decoding itself is
// independent, see ffprobe/ffmpeg on the local, masked companion clip.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
const noop=()=>{};
function element(){
 const e={children:[],classList:{toggle:noop},insertBefore(child){this.children.push(child)},
  appendChild(child){this.children.push(child)},style:{},checked:true,value:'0.5',
  pause:noop,play:()=>Promise.resolve(),readyState:2};
 e.querySelector=()=>element();
 const ctx=new Proxy({canvas:e,createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
  createLinearGradient:()=>({addColorStop:noop})},{get:(target,key)=>target[key]||noop});
 e.getContext=()=>ctx;
 return e;
}
const el={};
const doc={addEventListener:noop,createElement:element,querySelector:id=>el[id]??=element(),getElementById:id=>el[id]??=element()};
const ctx=vm.createContext({document:doc,performance,requestAnimationFrame:noop,cancelAnimationFrame:noop,console,assert});
vm.runInContext(script+`
assert.equal(views.length,4);assert.equal(fps,30);
assert.equal($('snapshots').children.length,data.snaps.length);
assert.equal(buttons.length,4);
for(const [i,p] of scores.entries()){
 buttons[i].onclick();assert.equal(selected,i);
 assert(Math.abs(film.currentTime-(p.t-pred.start))<.001);
 assert.equal(rows[current][0],p.t);
 assert.equal($('live').textContent,score(scores[i-1]));
 assert(buttons[i].innerHTML.includes(pred.rallies[i].winnerSide===1?'Дальняя':'Ближняя'));
 $('decision').onclick();assert.equal($('live').textContent,score(p));
 $('serve').onclick();assert.equal(rows[current][0],p.start);
 $('review').onclick();assert(playing);pause();
}
for(let i=0;i<rows.length;i+=20)paint(i);
seek(rows.length-1);
assert.equal($('live').textContent,$('ref').textContent);
console.log('PASS',fps,rows.length,scores.length,$('live').textContent);
`,ctx);
