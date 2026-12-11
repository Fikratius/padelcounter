// node benchmark/panasonic-player-motion.js /path/to/archived/player-positions.csv
const fs=require('node:fs');
const {detectPlayerMotion}=require('../engine/integration/optical-replay.js');
const raw=fs.readFileSync(process.argv[2],'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split(','));
const groups=new Map();
for(const r of raw){
 const s={clipId:+r[0],t:+r[2],source:r[3],players:['far1','far2','near1','near2'].map((id,i)=>({id,position:[+r[4+2*i],+r[5+2*i]]}))};
 if(!groups.has(s.clipId))groups.set(s.clipId,[]);groups.get(s.clipId).push(s);
}
for(const author of [false,true]){
 const results=[];
 for(const rows of groups.values())results.push(...detectPlayerMotion(rows.filter(s=>s.source==='detected'||(author&&s.source==='author')),{allowAuthor:author}));
 console.log(JSON.stringify({author,events:results.length,moving:results.filter(x=>x.kind==='players_moving').length,quiet:results.filter(x=>x.kind==='players_quiet').length,clips:[...new Set(results.map(x=>x.clipId))],referenceWindows:results.filter(x=>[2,10,12,17,20].includes(x.clipId)),all:results},null,2));
}
