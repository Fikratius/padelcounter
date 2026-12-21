'use strict';
// Post-evaluation navigation smoke test. Video decoding is covered by detector.py.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8'),nodes=new Map();
const noop=()=>{};
function element(tag){
 return {tag,children:[],style:{},checked:true,currentTime:0,readyState:2,
   pause:noop,play:()=>Promise.resolve(),addEventListener:noop,
   append(...a){this.children.push(...a)}};
}
const document={createElement:element,getElementById(id){
 if(!nodes.has(id))nodes.set(id,element(id));
 return nodes.get(id);
}};
const context=vm.createContext({document,assert,requestAnimationFrame:noop,cancelAnimationFrame:noop});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],context);
vm.runInContext(
  "assert.equal(data.frames.length,(data.end-data.start)*data.fps);"+
  "assert.equal(videos.length,5);assert.equal(cards.length,data.cards.length);"+
  "for(const [i,card] of cards.entries()){"+
    "const point=data.cards[i],buttons=card.children.filter(e=>e.tag==='button');"+
    "assert.ok(buttons.length);"+
    "for(const [j,button] of buttons.entries()){"+
      "button.onclick();"+
      "for(const v of videos)assert(Math.abs(v.currentTime*data.fps-tick)<1e-5);"+
      "if(j<point.attempts.length)assert(Math.abs(point.attempts[j]-1.3-data.start-tick/data.fps)<.02);"+
    "}"+
    "if(point.gap){go((point.gap.pausedAt-data.start)*data.fps);assert.ok($('live').textContent.includes('пауза'));}"+
  "}"+
  "go(-1);assert.equal(tick,0);go(data.frames.length);assert.equal(tick,data.frames.length-1);"+
  "$('marks').checked=false;$('marks').onchange();assert.ok(dots.every(e=>e.hidden));"+
  "$('prev').onclick();assert.equal(tick,data.frames.length-2);"+
  "if(data.correct===cards.length)assert.ok($('live').textContent.includes(data.cards.at(-1).score));",context);
console.log('Checked five video clocks, replay controls, gap markers and',nodes.get('cards').children.length,'cards');
