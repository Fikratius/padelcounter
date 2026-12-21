'use strict';
// Post-evaluation UI smoke test, without decoding the five streams.
const {readFileSync}=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=readFileSync(process.argv[2],'utf8');
const models={};
const noop=()=>{};
function element(){
 return {children:[],style:{},checked:true,currentTime:0,readyState:2,
  pause:noop,play:()=>Promise.resolve(),addEventListener:noop,
  append(...a){this.children.push(...a)},appendChild(n){this.children.push(n)}};
}
const document={getElementById(id){return models[id]??=element()},createElement:element};
const context=vm.createContext({document,assert,requestAnimationFrame:noop,cancelAnimationFrame:noop});
const code=html.split('<script>')[1].split('</script>')[0];
vm.runInContext(code,context);
vm.runInContext(`
assert.equal(data.ticks,data.frames.length);
assert.equal(data.end-data.start,data.ticks/data.fps);
assert.equal(videos.length,5);
assert.equal(cards.length,data.points.length);
for(const [i,button] of cards.entries()){
 button.onclick();
 const t=tick/data.fps+data.start,p=data.points[i];
 assert(t>=p.lo-.01&&t<p.hi+.01);
 assert(button.className==='current');
 for(const v of videos)assert(Math.abs(v.currentTime*data.fps-tick)<1e-6);
 assert.equal(button.children[6].textContent,p.status);
}
for(const t of [0,1,Math.floor(data.ticks/2),data.ticks-1]){
 go(t);
 $('marks').checked=false;
 $('marks').onchange();
 assert(dots.every(d=>d.hidden));
 $('marks').checked=true;
 $('marks').onchange();
 assert(dots.every((d,i)=>d.hidden===!data.frames[t][i][2]));
}
$('next').onclick();assert.equal(tick,data.ticks-1);
$('prev').onclick();assert.equal(tick,data.ticks-2);
go(0);
`,context);
console.log('Checked',models.cards.children.length,'point controls, five video times and detection overlays');
