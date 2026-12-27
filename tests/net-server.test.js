'use strict';
const assert = require('node:assert/strict');
const {once} = require('node:events');
const {createBoard} = require('../tools/net-board');

(async()=>{
  const b=createBoard();
  b.server.listen(0,'127.0.0.1');
  await once(b.server,'listening');
  const url='http://127.0.0.1:'+b.server.address().port;
  try {
    assert.equal((await fetch(url+'/unknown')).status,404);
    assert.equal((await fetch(url+'/events',{headers:{Origin:'https://example.org'}})).status,403);
    assert.match(await (await fetch(url)).text(),/EventSource/);
    const msg={schema:'swoosh-net-display-v1',matchId:'m',clockId:'c',seq:1,kind:'start',
      scoreEligible:false,scoreCertified:false,games:[0,0],sets:[0,0],displayPoints:['0','0'],published:0};
    b.publish(msg);
    const first=await fetch(url+'/events');
    b.publish(msg);
    assert.throws(()=>b.publish({...msg,clockId:'other'}),/Session/);
    assert.throws(()=>b.publish({...msg,scoreCertified:true}),/Invalid/);
    b.publish({...msg,seq:2,published:2.4,kind:'point',displayPoints:['15','0']});
    b.finish();
    const events=await first.text();
    assert.equal((events.match(/"seq"/g)||[]).length,2);
    assert.match(events,/event: ended/);
    const last=await (await fetch(url+'/events')).text();
    assert.match(last,/"seq":2/);
    assert.doesNotMatch(last,/"seq":1/);
    console.log('Net server: local snapshots, isolation, reconnect and EOF passed.');
  } finally {
    b.server.closeAllConnections();
    b.server.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
