#!/usr/bin/env node
'use strict';
// One local device, one session. The server is read-only and keeps only the
// latest complete board, including the stale state while an award is pending.
const fs = require('node:fs');
const path = require('node:path');
const {createServer} = require('node:http');
const {createInterface} = require('node:readline');

function createBoard() {
  const page = fs.readFileSync(path.join(__dirname, 'net-board.html'));
  const clients = new Set();
  let current = null, end = '';
  const packet = () => 'data: ' + JSON.stringify(current) + '\n\n';
  function send(line) {
    // A slow client can reconnect to get the latest snapshot.
    for (const client of clients) if (!client.write(line)) client.end();
  }
  function publish(x) {
    if (end || !x || x.schema !== 'swoosh-net-display-v1' ||
        x.scoreEligible !== false || x.scoreCertified !== false ||
        !Number.isFinite(x.published) || x.published < 0 ||
        !Number.isSafeInteger(x.seq) || x.seq < 1 ||
        ![x.matchId,x.clockId].every(id => typeof id === 'string' && id.trim()) ||
        ![x.games,x.sets,x.displayPoints].every(pair=>Array.isArray(pair) && pair.length === 2) ||
        !['start','status','point'].includes(x.kind)) throw Error('Invalid board update');
    if (current) {
      if (x.matchId !== current.matchId || x.clockId !== current.clockId) throw Error('Session changed');
      if (x.seq <= current.seq) return;
      if (x.published < current.published || x.kind === 'start') throw Error('Session restarted');
    }
    current = x;
    send(packet());
  }
  function finish(error=false) {
    if (end) return;
    end = 'event: ' + (error || !current ? 'invalid' : 'ended') + '\ndata: {}\n\n';
    for (const client of clients) client.end(end);
    clients.clear();
  }
  const server = createServer((req,res) => {
    const expected = '127.0.0.1:' + server.address().port;
    res.setHeader('Cache-Control','no-store');
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Content-Security-Policy',"default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'");
    if (req.headers.host !== expected || req.method !== 'GET' ||
        (req.headers.origin && req.headers.origin !== 'http://' + expected)) {
      res.writeHead(403).end();
    } else if (req.url === '/') {
      res.writeHead(200,{'Content-Type':'text/html; charset=utf-8'}).end(page);
    } else if (req.url === '/events') {
      res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8'});
      res.write(': connected\n\n');
      if (current) res.write(packet());
      if (end) return res.end(end);
      clients.add(res);
      res.on('close',()=>clients.delete(res));
    } else res.writeHead(404).end();
  });
  return {server,publish,finish};
}

if (require.main === module) {
  const {server,publish,finish} = createBoard();
  server.listen(8765,'127.0.0.1',async ()=>{
    console.error('http://127.0.0.1:8765  ·  Ctrl+C to close');
    try {
      for await (const line of createInterface({input:process.stdin,crlfDelay:Infinity})) {
        if (line.trim()) publish(JSON.parse(line));
      }
      finish();
    } catch (e) {
      console.error('Stopped receiving board updates:',e.message);
      finish(true);
    }
  });
}
module.exports = {createBoard};
