/* Separate trajectory evidence from awards. A break is not a new rally.
   Never add predicted points or contacts to the referee's observations. */
function trace17(rows) {
 const out=[];
 for (let i=1;i<rows.length;i++) {
   const a=rows[i-1], b=rows[i], lo=rows[i-2], hi=rows[i+1];
   if (a.side===b.side) continue;
   const dt=b.t-a.t;
   const probes={ms:Math.round(dt*1000),from:a.side,to:b.side,start:a.t,end:b.t};
   let reason;
   if (!(dt>0&&dt<=.48)) reason='gap_limit';
   else if (!(lo&&hi&&lo.side===a.side&&hi.side===b.side&&a.t-lo.t>0&&a.t-lo.t<=.105&&hi.t-b.t>0&&hi.t-b.t<=.105)) reason='missing_flanks';
   else {
    const v=(p,q,axis)=>(q.p[axis]-p.p[axis])/(q.t-p.t);
    const vx=v(lo,a,'x'),vy=v(lo,a,'y'),vz=v(lo,a,'z'), t=-a.p.x/vx;
    if(vx*b.side<=1||v(b,hi,'x')*b.side<=1)reason='direction';
    else if(t<0||t>dt||Math.abs(a.p.y+vy*t)>5||a.p.z+vz*t-G*t*t/2<=TAPE+R)reason='crossing';
    else if(Math.hypot(a.p.x+vx*dt-b.p.x,a.p.y+vy*dt-b.p.y,a.p.z+vz*dt-G*dt*dt/2-b.p.z)>=.25+dt*1.1)reason='trajectory';
    else reason='ballistic';
   }
   out.push({...probes,reason});
 }
 return out;
}
/* Use an independently aligned match clock, never team identity to align. */
function compareScore17(opt,ref,options){
 const good=x=>typeof x==='string'&&x.trim().length>0;
 if(![opt?.matchId,opt?.clockId,ref?.matchId,ref?.clockId].every(good))throw Error('Нужны идентификаторы матча и общей шкалы времени');
 if(!ref.points?.length)throw Error('Журнал судьи не содержит очков');
 const report=compareOfficial16(opt,ref,options);
 const missing=report.rows.filter(x=>x.status!=='correct').map(x=>({t:x.official.t,status:x.status}));
 const differences=missing.concat(report.extras.map(x=>({t:x.t,status:'extra'}))).sort((a,b)=>a.t-b.t);
 return {...report,firstDifference:differences[0]??null,verifiedPrefix:report.rows.filter(x=>x.status==='correct'&&x.official.t<(differences[0]?.t??Infinity)).length};
}

(()=>{
 const el=id=>document.getElementById(id), d=JSON.parse(el('sw17Data').textContent);
 const why={gap_limit:'Разрыв больше 480 мс, текущая модель не связывает',missing_flanks:'Мало близких наблюдений до или после',direction:'Направление не совпало',crossing:'Не подтверждён проход над сеткой',trajectory:'Траектории не сошлись',ballistic:'Совместимо со свободным полётом'};
 const side=x=>x===1?'дальняя':'ближняя', n=Object.values(d.counts).reduce((a,b)=>a+b,0);
 el('sw17Total').textContent=d.tested+' из '+d.windows+' отрезков прогнаны · '+n+' смен половины в восстановленных данных · '+(d.counts.ballistic??0)+' согласуются с перелётом по текущей проверке';
 for(const r of [...d.rows.filter(x=>x.handoffs.length),...d.rows.filter(x=>!x.handoffs.length)]){
   const opt=document.createElement('option');opt.value=String(r.id);opt.textContent='№'+r.id+' · '+r.handoffs.length+' разрывов/переходов';el('sw17Case').appendChild(opt);
   if(!el('sw17Case').value)el('sw17Case').value=opt.value;
 }
 function show(){
  const r=d.rows.find(x=>x.id===Number(el('sw17Case').value));if(!r)return;
  el('sw17Decision').textContent='Кадров с восстановленной позицией по двум камерам: '+r.vision+' · '+(r.award===null?'Очко не начислено: '+r.abstention:'Очко: '+side(r.award)+' пара')+(r.handoffs.length?'':' · Смена половины не обнаружена в данных.');
  const tb=el('sw17Rows');tb.replaceChildren();
  for(const h of r.handoffs){const tr=document.createElement('tr');for(const v of [side(h.from)+' → '+side(h.to),h.start.toFixed(2)+' → '+h.end.toFixed(2),h.ms+' мс',why[h.reason]]){const td=document.createElement('td');td.textContent=v;tr.appendChild(td);}tb.appendChild(tr);}
 }
 el('sw17Case').addEventListener('change',show);show();
})();
