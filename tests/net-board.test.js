'use strict';
const assert=require('node:assert/strict');
const vm=require('node:vm'),fs=require('node:fs');
const html=fs.readFileSync(require.resolve('../tools/net-board.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
function screen(protocol){
  let source,timer;
  const nodes=Object.fromEntries([...html.matchAll(/id="(\w+)"[^>]*>([^<]*)/g)]
    .map(([,id,textContent])=>[id,{textContent,dataset:{}}]));
  class EventSource{
    constructor(url){assert.equal(url,'/events');source=this;}
    addEventListener(key,fn){this[key]=fn;}
    close(){this.closed=true;}
    send(e){this.onmessage({data:JSON.stringify(e)});}
  }
  vm.runInNewContext(script,{document:{getElementById:id=>nodes[id]},location:{protocol},EventSource,
    performance:{now:()=>100},setTimeout(fn,ms){timer={fn,ms};},clearTimeout(){timer=null;}});
  return {nodes,source,timer:()=>timer};
}
const start={schema:'swoosh-net-display-v1',matchId:'game',clockId:'local',seq:1,published:5,
  sets:[0,0],games:[0,0],displayPoints:['0','0'],scoreEligible:false,scoreCertified:false,
  pointCount:0,nearTeam:0,status:'live'};
const point={...start,seq:2,published:8.5,displayPoints:['15','0'],pointCount:1};
const {nodes:n,source:s}=screen('http:');
assert.match(n.status.textContent,/Ждём/);
s.send(start);s.send(point);s.send(start);
assert.equal(n.p0.textContent,'15');
s.onerror();
assert.match(n.status.textContent,/Связь/);
s.send(point);
assert.equal(n.status.dataset.hold,'false');
s.send({...start,seq:5,nearTeam:null,games:[1,0],status:'await_side_map'});
assert.match(n.status.textContent,/смену сторон/);
assert.equal(n.side0.textContent,'—');
s.send({...start,seq:6,nearTeam:1,games:[1,0]});
assert.equal(n.side1.textContent,'Ближняя');
assert.equal(n.games0.textContent,1);
s.send({...point,seq:7,status:'review'});
assert.match(n.status.textContent,/паузе/);
s.ended();
assert(s.closed);
assert.equal(n.p0.textContent,'15');
assert.match(n.status.textContent,/Поток завершён/);
for(const malformed of [true,false]){
  const {nodes,source}=screen('http:');
  source.send(point);
  if(malformed)source.send({...start,seq:3,scoreEligible:true});
  else source.invalid();
  assert(source.closed);
  assert.match(nodes.status.textContent,/Ошибка/);
  assert.equal(nodes.p0.textContent,'15');
}
(async()=>{
  const local=screen('file:'),n=local.nodes;
  assert.equal(local.source,undefined);
  const load=rows=>{
    n.file.files=[{text:async()=>rows.map(e=>JSON.stringify(e)).join('\n')}];
    return n.file.onchange();
  };
  await load([start,point]);
  assert.equal(n.p0.textContent,'0');
  assert.equal(local.timer().ms,3500);
  local.timer().fn();
  assert.equal(n.p0.textContent,'15');
  assert.match(n.mode.textContent,/Конец/);
  await load([point,start]);
  assert.match(n.status.textContent,/Не удалось/);
  console.log('Net board: SSE reconnect, review, sides, EOF, malformed input and timed offline replay passed.');
})().catch(err=>{console.error(err);process.exitCode=1;});
