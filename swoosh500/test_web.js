'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {sourceTime,frameAt,pictureRect,pointInPicture}=require('./static/review');

test('variable frame durations use clip times and original PTS independently',()=>{
  const seconds=[0,.03,.11,.14,.15];
  const pts=[324000000,324002700,324009900,324012600,324013500];
  const display=t=>sourceTime(pts[frameAt(seconds,t)],[1,90000]);
  assert.equal(display(0),'01:00:00.000');
  assert.equal(display(.08),'01:00:00.030');
  assert.equal(display(.109),'01:00:00.030');
  assert.equal(display(.11),'01:00:00.110');
  assert.equal(display(.142),'01:00:00.140');
  assert.equal(display(.5),'01:00:00.150');
  assert.equal(sourceTime(599995,[1,10000]),'00:01:00.000');
  assert.equal(sourceTime(-9,[1,1000]),'−00:00:00.009');
});

test('object-fit contain rejects letterboxing and handles portrait, resize and edges',()=>{
  const landscape=pictureRect(320,300,1920,1080);
  assert.deepEqual(pointInPicture(landscape,0,60),{x:0,y:0});
  assert.deepEqual(pointInPicture(landscape,320,240),{x:1,y:1});
  assert.equal(pointInPicture(landscape,160,50),null);
  const portrait=pictureRect(300,320,1080,1920);
  assert.equal(pointInPicture(portrait,250,10),null);
  assert.deepEqual(pointInPicture(portrait,105,240),{x:.25,y:.75});
  assert.deepEqual(pointInPicture(pictureRect(600,640,1080,1920),210,480),{x:.25,y:.75});
});

test('mobile review has no external or inline resources and all JS controls exist',()=>{
  const file=name=>fs.readFileSync(path.join(__dirname,'static',name),'utf8');
  const html=file('index.html');
  assert.doesNotMatch(html,/<style\b|\s(?:style|on\w+)=|(?:href|src)="(?!\/(?!\/))|<script(?! src=)/i);
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
  assert.equal(new Set(ids).size,ids.length);
  for (const [,id] of file('review.js').matchAll(/\bel\('([^']+)'\)/g)) assert.ok(ids.includes(id),id);
});
