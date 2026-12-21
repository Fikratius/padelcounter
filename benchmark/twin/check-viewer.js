'use strict';
// Exercise the generated controls and data independently of video decoding.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');
const noop=()=>{};
function element(){
  return {style:{},checked:true,readyState:2,currentTime:0,children:[],
    pause:noop,play:()=>Promise.resolve(),setAttribute:noop,
    append(...items){this.children.push(...items)},appendChild(item){this.children.push(item)},
    getContext(){return {fillRect:noop}}};
}
const elements=new Map();
const document={createElement:element,getElementById(id){
  if(!elements.has(id))elements.set(id,element());
  return elements.get(id);
}};
const context=vm.createContext({document,requestAnimationFrame:noop,cancelAnimationFrame:noop,assert});
vm.runInContext(html.match(/<script>([\s\S]+?)<\/script>/)[1],context);
vm.runInContext(`
assert.ok(data.frames.length>0);
assert.equal(cams.length,4);
assert.equal(buttons.length,data.total);
for(const button of buttons){
  button.el.onclick();
  assert(tick>=button.lo && tick<button.hi);
  for(const [j,c] of cams.entries()){
    assert.equal(c.v.src,data.clip+'/C'+(j+1)+'.mp4');
    assert(Math.abs(c.v.currentTime*fps-tick)<.1);
  }
  $('overlay').checked=false;
  $('overlay').onchange();
  assert(cams.every(c=>c.target.hidden));
  $('overlay').checked=true;
  const old=tick;
  $('next').onclick();
  assert.equal(tick,old+1);
  $('back').onclick();
  assert.equal(tick,old);
}
go(-1);assert.equal(tick,0);
go(data.frames.length);assert.equal(tick,data.frames.length-1);
if(data.rallies.length)assert.ok($('board').textContent.endsWith(board(data.rallies.at(-1))));
`,context);
