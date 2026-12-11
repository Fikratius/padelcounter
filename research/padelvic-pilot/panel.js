(()=>{
const d=JSON.parse(document.getElementById("pvData").textContent), $=x=>document.getElementById(x);
const select=$('pvSelect'),slider=$('pvTime'),c=$('pvCourt'),g=c.getContext('2d');
const tracks=new Map(d.tracks.map(o=>[o.frame,o]));
const audited=new Map(d.audit.map(o=>[o.id,o]));
let raf=null, start=0, fstart=0, fdraw=0;
function playCancel(){if(raf!==null){cancelAnimationFrame(raf);raf=null;}}
d.rallies.forEach((v,i)=>{const o=document.createElement('option');o.value=i;o.textContent='№ '+v.id+' · '+(v.startframe/50).toFixed(2)+'–'+(v.endframe/50).toFixed(2)+' с'+(v.id<=2?' · пилот 50 кадр/с':audited.has(v.id)?' · диагностика 25 кадр/с':' · в очереди');select.appendChild(o);});
function clip(){return d.rallies[Number(select.value)||0]}
function configure(f){const r=clip();slider.min=r.startframe;slider.max=r.endframe;slider.value=f??r.startframe;draw();}
function text(txt,x,y,col='#a9bacc',px=17){g.fillStyle=col;g.font=px+'px system-ui';g.fillText(txt,x,y);}
function line(x,y,a,b,col){g.strokeStyle=col;g.beginPath();g.moveTo(x,y);g.lineTo(a,b);g.stroke();}
function dot(x,y,col,r){g.fillStyle=col;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();}
function draw(){
 const frame=Number(slider.value),r=clip(),row=tracks.get(frame),dec=audited.get(r.id),zmax=6;
 const players=d.positions[frame];
 const camText=$('pvCamFrame');
 if(row&&players&&!dec?.diagnostic){
  const pp=Array.from({length:4},(_,i)=>({x:players[9+2*i]-10,y:players[8+2*i]-5,z:0,r:.25,h:1.75}));
  const q={x:row.xyz[1]-10,y:row.xyz[0]-5,z:row.xyz[2]};
  camText.textContent='Модель камер на лицах корпуса: '+makeCameras('face').map(c=>{const k=observe(c,q,pp);return c.id+' '+(k.ok?'✓':k.why);}).join(' · ');
 }else camText.textContent=dec?.diagnostic?'Кадровая оценка с реальными перекрытиями недоступна.':'Геометрическая видимость не оценена: нет '+(!row?'точки мяча':'позиций всех игроков')+'.';
 const f=p=>[55+44.5*p[1],50+19.2*p[0]], fs=p=>[55+44.5*p[1],388-18.2*p[2]];
 g.clearRect(0,0,1000,410);g.fillStyle='#132237';g.fillRect(0,0,1000,410);
 text('Вид сверху',55,31);text('Вид сбоку · высота над полом',55,277);
 g.fillStyle='#1f564d';g.fillRect(55,50,890,192);g.strokeStyle='#c2dfd0';g.strokeRect(55,50,890,192);
 for(const l of [3.05,16.95])line(55+44.5*l,50,55+44.5*l,242,'#9cc6bc');
 line(55+44.5*3.05,146,55+44.5*16.95,146,'#9cc6bc');
 line(500,50,500,242,'#fff');dot(500,146,'#bb86ff',5);
 line(55,388,945,388,'#c2dfd0');line(500,388,500,372,'#fff');
 for(let z=1;z<=zmax;z++){line(55,388-18.2*z,945,388-18.2*z,'#2d4056');text(z+' м',10,393-18.2*z,'#839ab0',12);}
 if(players)for(let k=0;k<4;k++)dot(...f([players[8+2*k],players[9+2*k],0]),k<2?'#ff8b79':'#75cfff',8);
 for(let i=frame-15;i<frame;i++){const p=tracks.get(i);if(p&&i>=r.startframe){dot(...f(p.xyz),'#887546',2.4);dot(...fs(p.xyz),'#887546',2.4);}}
 if(row){dot(...f(row.xyz),'#ffcf55',6);dot(...fs(row.xyz),'#ffcf55',6);text('≈ '+row.xyz[2].toFixed(2)+' м',Math.min(855,fs(row.xyz)[0]+10),fs(row.xyz)[1]-8,'#ffcf55',16);}
 $('pvStamp').textContent=frame+' · '+(frame/50).toFixed(2)+' с'+(row?' · кандидат ≈'+row.xyz[2].toFixed(2)+' м':' · нет надёжной точки');
 const state=dec?.scenarios?.face??dec?.scenarios?.noPlayer;
 $('pvVerdict').textContent=state?(r.id<=2?'SWOOSH: ':'Диагностика, не зачёт: ')+(state.decision?'есть предварительный вердикт':'очко не присуждается')+' · Ручная сверка: '+(d.manualReview[r.id]?.winner??'победитель не подтверждён'):'SWOOSH: этот интервал ещё не оценён.';
 if(dec?.diagnostic){$('pvDetail').textContent=state.frames+' кадров при 25 кадр/с, '+state.candidates+' оценок стереоположения; '+state.twoViewFrames+' кадров дали геометрическое 3D с камер SWOOSH. Позиции всех игроков отсутствуют в большей части или во всём интервале. Перекрытия игроками не моделировались.';}
 else if(dec){const a=dec.scenarios.face,b=dec.scenarios.mesh;$('pvDetail').textContent=a.frames+' кадров окна; '+a.candidates+' прошли фильтр стереокандидатов; '+a.twoViewFrames+' с 3D-реконструкцией у виртуальных камер на лицах корпуса, '+b.twoViewFrames+' через сетку. Не метрика детектора.'+(d.manualReview[r.id]?' Вручную: '+d.manualReview[r.id].reason+'.':'');}
 else $('pvDetail').textContent='Границы из разметки PadelVic. Нет подтверждённых траектории, окончания и победителя.';
}
select.addEventListener('change',()=>{playCancel();configure()});slider.addEventListener('input',()=>{playCancel();draw();});
function tick(t){const cur=Math.round(fstart+(t-start)/20);slider.value=Math.min(cur,clip().endframe);if(Number(slider.value)!==fdraw){draw();fdraw=Number(slider.value);}raf=cur>=clip().endframe?null:requestAnimationFrame(tick);}
$('pvPlay').addEventListener('click',()=>{if(raf!==null){playCancel();return;}if(Number(slider.value)>=clip().endframe)slider.value=clip().startframe; fstart=Number(slider.value);start=performance.now();raf=requestAnimationFrame(tick);});
function jump(f){playCancel();select.value='1';configure(f);}
$('pvLob').addEventListener('click',()=>jump(1451));
$('pvNet').addEventListener('click',()=>jump(1845));
$('pvJson').addEventListener('click',()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.href=u;a.download='SWOOSH-PadelVic-pilot.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);});
select.value='1';configure(1451);
})();
