#!/usr/bin/env node
'use strict';
const {createInterface}=require('node:readline');
const fs=require('node:fs');
const {createOpticalSession}=require('../engine/integration/optical-session');
const {createNetDisplay}=require('../engine/integration/net-display');
const {frames}=require('../engine/vision/optical-fixture');
const header={schema:'swoosh-rays-v1',matchId:'demo',clockId:'simulation',fps:50,mountSide:1,firstServerSide:-1,start:0};

async function main(args){
  const write=x=>process.stdout.write(JSON.stringify(x)+'\n');
  if(args[0]==='--sample'){
    write(header);
    for(const f of frames({limit:6,seed:173,quantum:.5}))write(f);
    return;
  }
  const live=args[0]==='--live';
  const file=args[live?1:0];
  const input=file&&file!=='-'?fs.createReadStream(file):process.stdin;
  let session;
  for await(const line of createInterface({input,crlfDelay:Infinity})){
    if(!line.trim())continue;
    const row=JSON.parse(line);
    if(!session)session=live?createNetDisplay(row,write):createOpticalSession(row);
    else session.push(row);
  }
  if(!session)throw Error('Empty recording');
  const result=session.finish();
  if(!live)process.stdout.write(JSON.stringify(result,null,2)+'\n');
  if(!result.provisionalFinished||result.reviews.length)process.exitCode=2;
}
main(process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
