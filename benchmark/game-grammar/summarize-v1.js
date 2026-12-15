'use strict';
const fs=require('node:fs'),catalog=require('./catalog-v1.json');
const rows=catalog.cases.map(c=>({id:c.id,group:c.group,priority:c.priority,sequence:c.sequence,expected:c.expected,coverage:'not_exercised'}));
for(const file of ['audit-result.json','match-audit-result.json','uncertainty-audit-result.json']){
 for(const r of require('./'+file).rows){
  const q=rows.find(q=>q.id===r.id);if(!q)throw Error('unknown case '+r.id);
  if(r.coverage==='not_exercised')continue;
  if(q.coverage!=='not_exercised')throw Error('duplicate audit '+r.id);
  Object.assign(q,{coverage:r.coverage,actual:r.actual??null,reason:r.reason??null,test:r.description??null});
 }
}
const counts=Object.fromEntries(['matches','mismatch','not_exercised'].map(k=>[k,rows.filter(q=>q.coverage===k).length]));
fs.writeFileSync(__dirname+'/coverage-v1.json',JSON.stringify({total:rows.length,counts,rows,limitations:['Formal scenario coverage only. No CV accuracy, no new real-game scores.','Multiple physical scenarios share normalized semantic adapters.','Untested cases are not evidence of lack of implementation.']},null,2)+'\n');
console.log(counts);
