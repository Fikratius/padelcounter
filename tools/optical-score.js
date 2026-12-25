#!/usr/bin/env node
'use strict';
const {createInterface}=require('node:readline');
const fs=require('node:fs');
const {createOpticalSession}=require('../engine/integration/optical-session');
const {frames}=require('../engine/vision/optical-fixture');
const header={schema:'swoosh-rays-v1',matchId:'demo',clockId:'simulation',fps:50,mountSide:1,firstServerSide:-1,start:0};

async function main(args){
  if(args[0]==='--sample'){
    const write=x=>process.stdout.write(JSON.stringify(x)+'\n');
    write(header);
    for(const f of frames({limit:6,seed:173,quantum:.5}))write(f);
    return;
  }
  const input=args[0]&&args[0]!=='-'?fs.createReadStream(args[0]):process.stdin;
  let session;
  for await(const line of createInterface({input,crlfDelay:Infinity})){
    if(!line.trim())continue;
    if(!session)session=createOpticalSession(JSON.parse(line));
    else session.push(JSON.parse(line));
  }
  if(!session)throw Error('Empty recording');
  const result=session.finish();
  process.stdout.write(JSON.stringify(result,null,2)+'\n');
  if(!result.provisionalFinished||result.reviews.length)process.exitCode=2;
}
main(process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
