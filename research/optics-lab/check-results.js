'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const [geo,score]=process.argv.slice(2).map(p=>JSON.parse(fs.readFileSync(p,'utf8')));
assert.equal(geo.search.rows.length,432);assert.equal(geo.search.points,66);assert.equal(geo.search.frames,6481);
for(const r of [...geo.search.rows,...geo.validation,...geo.exposureCheck]){
 assert.equal(r.total>0,true);assert.ok(r.usableStereo<=r.qualifiedBoth&&r.qualifiedBoth<=r.both&&r.both<=r.any&&r.any<=r.total);
 assert.ok(r.terminalUsable<=r.terminalTotal&&r.farUsable<=r.farTotal&&r.netUsable<=r.netTotal);
 assert.ok(r.mountHeight<.825);
}
assert.equal(score.rows.length,15);
for(const r of score.rows){
 assert.equal(r.pointCount,76);assert.equal(r.correct+r.wrongSide+r.wrongTime+r.unknown,r.pointCount);
 assert.equal(r.points.length,r.pointCount);assert.ok(r.reconstructed<=r.both&&r.both<=r.any&&r.any<=r.frames);
}
const base=geo.validation.find(r=>r.fps===120&&r.baseline===.12);
const candidate=geo.validation.find(r=>r.fps===120&&r.baseline===.3&&r.width===2560);
assert.ok(candidate.usablePct>base.usablePct);
console.log('Optics lab result integrity checks passed');
