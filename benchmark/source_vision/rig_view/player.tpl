<!doctype html>
<html lang="ru"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SWOOSH · Под лентой · Виртуальный стенд 2+2</title>
<style>
:root{color-scheme:dark;--base:#0d1519;--panel:#172328;--border:#2e4148;--type:#edf3f1;--sub:#aac0c6;--lime:#cafa7d;--aqua:#63d5d4;--amber:#ffbc77}
*{box-sizing:border-box}
body{margin:0;color:var(--type);background:var(--base);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1200px,97vw);margin:auto;padding:17px 0 32px}
h1,h2,p{margin:0} h1{font-size:clamp(17px,2.1vw,24px);font-weight:620;letter-spacing:-.4px} h2{font-size:14px;font-weight:600}
header,.info,.bar,.links,.chips,.inline,.row{display:flex;align-items:center;gap:10px;justify-content:space-between}
header{margin-bottom:13px;flex-wrap:wrap}
.logo{color:var(--lime);font-weight:800;font-size:12px;letter-spacing:1.9px;white-space:nowrap;margin-right:8px}
p,small,summary,label,.keys,.note{color:var(--sub)}
p{font-size:13px}small,.keys,.note,label{font-size:12px}summary{cursor:pointer;font-size:14px;font-weight:500}
.chip{color:var(--amber);font-size:12px;font-weight:600;border:1px solid #6b5340;padding:5px 10px;border-radius:20px;white-space:nowrap}
.wall{display:grid;grid-template-columns:1fr 1fr minmax(238px,24%);gap:10px;align-items:stretch}
.card,aside,.controls,.foot,details{background:var(--panel);border-radius:13px;border:1px solid var(--border);overflow:hidden}
.card{position:relative;min-width:0}
.card.focus{border-color:var(--lime)}
.info{padding:7px 10px;font-size:12px;gap:4px;line-height:20px}
.info b{color:var(--lime);font-size:14px;margin-right:8px}.info span{color:var(--sub)}.info strong{font-weight:580}
canvas{display:block;width:100%;height:auto}.card canvas{aspect-ratio:8/5}
aside{grid-column:3;grid-row:1/3;display:flex;flex-direction:column;justify-content:space-between;gap:8px;padding:13px}
aside h2{font-size:13px}aside small{display:block}
.planbox{flex:1;min-height:145px;position:relative}
#plan{position:absolute;height:100%;object-fit:contain;inset:0}
.toggle{display:flex;gap:6px;align-items:center;cursor:pointer;margin-top:3px}
input{cursor:pointer;accent-color:var(--lime)}
.toggle input{margin:0}
#stat{font-size:19px;letter-spacing:-.25px;font-weight:650}
#geo{font:12px/1.65 ui-monospace,Menlo,monospace;color:var(--sub)}
.controls{padding:10px 13px 12px;margin:10px 0}
button,select{background:#26383e;border:1px solid #3b5055;color:var(--type);font:inherit;font-weight:500;cursor:pointer;border-radius:8px;padding:6px 11px}
button:hover,select:hover{background:#334b52}button:disabled{opacity:.34;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--aqua);outline-offset:3px}
#play{background:var(--lime);border-color:var(--lime);color:#18231f;font-weight:650;min-width:105px}#play:hover{background:#dcff9e}
.bar,.links,.chips{flex-wrap:wrap}
.bar{margin-bottom:6px}.links{justify-content:flex-start;gap:7px}.inline{gap:7px}
#time{font-size:20px;line-height:1;font-family:ui-monospace,Menlo,monospace}
#coverage{width:100%;height:28px;display:block;margin-top:5px}
#scrub{display:block;width:100%;margin:1px 0 2px;padding:0}
.chips{justify-content:flex-start;gap:13px;margin:0 0 2px;color:var(--sub);font-size:12px}
.key:before{display:inline-block;width:9px;height:9px;background:var(--c);content:'';border-radius:3px;margin-right:6px}
.links button{font-size:12px;padding:5px 9px;border-radius:7px}.links{margin-top:8px}
.foot{padding:13px 14px;display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.foot>div{border-right:1px solid var(--border)}.foot>div:last-child{border:0}.foot b{font-size:21px;display:block;letter-spacing:-.3px}.foot small{display:block;max-width:90%}
details{margin-top:10px;padding:10px 14px}details[open] p{margin:9px 0}
#caption{display:flex;align-items:center;gap:6px;justify-content:space-between;padding:1px 1px 10px;color:var(--sub);font-size:12px}
.ac{color:var(--lime)}.or{color:var(--amber)}.blue{color:var(--aqua)}.muted{color:var(--sub)}
@media(min-width:1000px) and (max-height:850px){main{width:min(98vw,calc(137vh + 36px));padding-top:10px}header{margin-bottom:9px}#caption{padding-bottom:7px}aside{padding:10px;gap:5px}.info{padding:4px 8px}.wall{gap:7px}.controls{margin-top:7px;padding:8px 11px}.links{margin-top:5px}.info{font-size:11px}}
@media(max-width:930px){.wall{grid-template-columns:1fr 1fr}aside{grid-column:1/3;grid-row:3;display:grid;grid-template-columns:1fr 1fr;align-items:center}.planbox{grid-column:2;grid-row:1/3;min-height:160px}.keys{display:none}.wall{gap:7px}.info{padding:5px 7px}.info b{margin-right:4px}.controls{position:sticky;bottom:2px;box-shadow:0 0 20px #0005}.links button{font-size:11px}.foot{grid-template-columns:1fr 1fr}.foot>div:nth-child(2){border:0}}
@media(max-width:620px){main{padding-top:10px}header,#caption{flex-wrap:wrap;gap:5px}header .chip{display:none}.info{display:flex;flex-direction:column;align-items:flex-start;gap:0;line-height:15px;min-height:41px;font-size:11px}.info b{font-size:12px}aside{gap:4px;padding:9px}#stat{font-size:16px}.chips{font-size:10px;gap:7px}.bar{gap:5px}.bar button,.bar select{padding:5px 9px;font-size:12px}#play{min-width:82px}#time{font-size:16px}.controls{padding:8px;position:static}.links{gap:6px}.foot small{max-width:100%}.logo{display:block}#geo{font-size:11px}.card{border-radius:9px}}
</style></head>
<body><main>
<header><h1><span class="logo">SWOOSH</span> Под белой лентой · четыре камеры</h1><span class="chip">Модель видимости по реконструкции PadelVic</span></header>
<div id="caption"><span>Схема по записи PadelVic. Показаны проекции и препятствия. Видеокадров с устройства нет.</span><span id="spec"></span></div>
<div class="wall">
<aside>
 <div><h2>План корта · 20 × 10 м</h2><small>Пунктир обозначает сетку. Белая метка — корпус в центре.</small></div>
 <div class="planbox"><canvas id="plan" width="520" height="760" aria-label="Корт сверху, расстановка игроков и точка реконструкции"></canvas></div>
 <div><div id="stat"></div><div id="geo"></div><small id="roster"></small>
 <label class="toggle"><input checked type="checkbox" id="ground"> Показать гипотезу 3D</label>
 <label class="toggle"><input checked type="checkbox" id="overlay"> Показать маску нитей</label>
 </div>
</aside>
</div>
<section class="controls">
<div class="bar">
<div class="inline"><button id="play">▶ Пуск</button><button id="back" title="Предыдущий кадр" aria-label="Предыдущий кадр">◀</button><button id="next" title="Следующий кадр" aria-label="Следующий кадр">▶</button>
<select id="speed" aria-label="Скорость воспроизведения"><option value=".1">0,1×</option><option value=".25">0,25×</option><option value=".5" selected>0,5×</option><option value="1">1×</option><option value="2">2×</option></select></div>
<span class="keys">Пробел — пуск и пауза · ← → по кадрам</span>
<div class="inline"><b id="time"></b><small id="tick"></small></div>
</div>
<div class="chips">
<span class="key" style="--c:var(--lime)">Две камеры пары</span>
<span class="key" style="--c:var(--aqua)">Одна камера</span>
<span class="key" style="--c:var(--amber)">Нет наблюдения</span>
<span class="key" style="--c:#415058">Нет исходной 3D</span>
</div>
<canvas id="coverage" width="2200" height="56" aria-label="Верхняя полоса через сетку, нижняя полоса прямой обзор"></canvas>
<input type="range" min="0" id="scrub" value="0" step="1" aria-label="Время записи">
<div class="row"><small id="start"></small><small>Верхняя полоса — сквозная пара, нижняя — прямая</small><small id="end"></small></div>
<div class="links" id="jump"><small>Следующий эпизод</small></div>
</section>
<section class="foot" id="stats"></section>
<details open><summary>Как читать стенд</summary>
<p>Ярко-зелёное кольцо отмечает наблюдение виртуальной камеры, белая точка внутри показана в расчётном масштабе. Оранжевый пунктир обозначает проекцию исходной 3D-гипотезы, когда канал не выдал луч. Снимите флажок «Показать гипотезу 3D», чтобы убрать эту подсказку и мяч с плана корта.</p>
<p>Светлые столбики изображают объёмы игроков, принятые в модели. Обновления позиций дискретные. Некоторые игроки могут отсутствовать в реконструкции. Наличие двух лучей ещё не подтверждает точную глубину. Пропуски не заполняются. Оценки исходов розыгрышей здесь нет.</p>
<p>Камеры C1 и C2 расположены в 15 мм от плоскости сетки, C3 и C4 — в 75 мм, все в одном корпусе с одной стороны. Высота 760 мм, стереобаза каждой пары 120 мм, разворот ±25°, поля зрения 110° × 90°. Для каждой камеры расчётное разрешение 1280 × 800. Тёмные полосы на верхней паре изображают нити вблизи объектива. Переключатель меняет только вид схемы. Статус рассчитан заранее при шаге нитей 47 мм и толщине 3,2 мм.</p>
<p>Полосы времени объединяют несколько кадров на пиксель. Более полное наблюдение имеет приоритет. Для проверки конкретного момента используйте покадровый переход. Переходы к эпизодам основаны на видимости мяча и геометрии. Разметка победителей не использовалась.</p>
</details>
</main><script>
'use strict';
const data=/*DATA*/;
const {rows,cameras,opt}=data;
const $=id=>document.getElementById(id);
const tones=['#415058','#ffbc77','#63d5d4','#cafa7d'];
const reasons={visible:'Мяч виден',no_source:'Нет исходной 3D',late_source:'3D опоздала',lost:'Потеря кадра',late:'Задержка канала',unknown_blockers:'Игроки неизвестны',fov:'Вне обзора',small:'Меньше 4 px',rim:'Край корпуса',mesh:'Сетка',body:'Игрок',edge:'Граница кадра',glare:'Блик',smear:'Смаз',contrast:'Слабый контраст'};
const fx=640/Math.tan(55*Math.PI/180),fy=400;
const court=p=>[p[1]-10,p[0]-5,p[2]||0];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const fixed=x=>x.toFixed(2).replace('.',',');
function stamp(t){
 const n=Math.round(t*100),f=x=>String(x).padStart(2,'0');
 return f(Math.floor(n/6000))+':'+f(Math.floor(n/100)%60)+','+f(n%100);
}
function projection(c,p){
 const v=sub(p,c.o),d=dot(c.f,v);
 if(d<=.045)return null;
 return [640+fx*dot(c.r,v)/d,400-fy*v[2]/d,d];
}
function layer(w=1280,h=800){
 const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
 return canvas.getContext('2d',{alpha:true});
}
function line(ctx,p,q,color,width=1,dash=[]){
 ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();ctx.setLineDash([]);
}
function ring(ctx,x,y,r,fill,stroke,width=1,dash=[]){
 ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
 if(fill){ctx.fillStyle=fill;ctx.fill()}
 if(stroke){ctx.setLineDash(dash);ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();ctx.setLineDash([])}
}
function grad(ctx,top,bottom,col1,col2){
 const g=ctx.createLinearGradient(0,top,0,bottom);g.addColorStop(0,col1);g.addColorStop(1,col2);return g;
}
// The schematic rear and side walls are drawn as reference geometry only.
function scene(c){
 const ctx=layer();ctx.fillStyle=grad(ctx,0,400,'#1c282f','#5b686e');ctx.fillRect(0,0,1280,400);
 ctx.fillStyle=grad(ctx,400,800,'#586369','#30393f');ctx.fillRect(0,400,1280,400);
 function seg(a,b,color,width=1.5){
  const near=.05,u=dot(c.f,sub(a,c.o)),v=dot(c.f,sub(b,c.o));
  if(Math.max(u,v)<near)return;
  if(u<near||v<near){
   const cut=a.map((n,i)=>n+(b[i]-n)*(near-u)/(v-u));
   if(u<near)a=cut;else b=cut;
  }
  const p=projection(c,a),q=projection(c,b);
  if(p&&q)line(ctx,p,q,color,width);
 }
 const s=c.side,white='#d9e2e1',dim='#88979b';
 for(let i=0;i<11;i++)seg([s*i,-5,0],[s*i,5,0],'#89999e35',1);
 for(let j=-5;j<=5;j++)seg([0,j,0],[10*s,j,0],'#89999e35',1);
 for(const z of [0,1,2,3,4]){
  const ink=z===0||z===4?'#b4c1c4':dim;
  seg([10*s,-5,z],[10*s,5,z],ink,z===0?3:1.5);
  for(const y of [-5,5])seg([0,y,z],[10*s,y,z],ink,z===0?3:1.5);
 }
 for(let a=-5;a<=5;a+=2)seg([10*s,a,0],[10*s,a,4],dim,2.5);
 for(let j=0;j<=10;j+=2)for(const y of [-5,5])seg([j*s,y,0],[j*s,y,4],dim,2.5);
 seg([6.95*s,-5,0],[6.95*s,5,0],white,3);
 seg([0,0,0],[7.15*s,0,0],white,4);
 return ctx.canvas;
}
// The forward model samples pupil centre and four aperture offsets.
function screen(c){
 if(!c.mesh)return null;
 const ctx=layer(640,400),a=ctx.createImageData(640,400),s=opt.pitch||.047,w=(opt.wire||.0032)/2;
 const wire=x=>Math.abs(x-Math.round(x/s)*s)<w,r=(opt.pupilRadius??.0015)*.8;
 const offsets=[[0,0],[r,0],[-r,0],[0,r],[0,-r]];
 for(let i=0;i<640;i++){
  const h=(2*i+1-640)/fx,t=-c.o[0]/(c.f[0]+c.r[0]*h);
  if(t<=0)continue;
  const y=c.o[1]+(c.f[1]+c.r[1]*h)*t;
  for(let j=0;j<400;j++){
   const z=c.o[2]+(400-2*j-1)/fy*t;
   let tape=0,net=0;
   for(const [dy,dz] of offsets){
    const u=y+dy,v=z+dz;
    if(v<0||v>.88||Math.abs(u)>5)continue;
    if(v>=.825)tape++;
    else if(wire(u-(opt.phaseY||0))||wire(v-(opt.phaseZ||0)))net++;
   }
   const k=4*(i+j*640);
   a.data[k]=a.data[k+1]=a.data[k+2]=tape?229:5;
   a.data[k+3]=(net+tape)*44;
  }
 }
 ctx.putImageData(a,0,0);
 return ctx.canvas;
}
function cylinder(ctx,c,actor){
 const p=court(actor),r=opt.bodyRadius||.25,d=dot(sub(p,c.o),c.f);
 if(d<=r+.045)return;
 const side=dot(sub(p,c.o),c.r);
 const score=Math.sqrt(side*side+d*d-r*r);
 const left=640+fx*(side*d-r*score)/(d*d-r*r),right=640+fx*(side*d+r*score)/(d*d-r*r);
 if(right<0||left>1280)return;
 const points=[];
 for(let i=0;i<48;i++){
  const theta=i*Math.PI/24;
  const q=[p[0]+r*Math.cos(theta),p[1]+r*Math.sin(theta)];
  points.push([projection(c,[...q,0]),projection(c,[...q,1.75])]);
 }
 const top=points.map(a=>a[1]),bottom=points.map(a=>a[0]);
 const fill=ctx.createLinearGradient(left,0,right,0);
 fill.addColorStop(0,'#899ca4');fill.addColorStop(.45,'#e1ecef');fill.addColorStop(1,'#78929d');
 const pts=[...top,...bottom].sort((a,b)=>a[0]-b[0]);
 function hull(list){
  const res=[]; for(const cur of list){
   while(res.length>=2){
    const a=res.at(-2),b=res.at(-1);
    if((b[0]-a[0])*(cur[1]-a[1])>(b[1]-a[1])*(cur[0]-a[0]))break;
    res.pop();
   }
   res.push(cur);
  }return res;
 }
 const chain=[...hull(pts),...hull(pts.reverse())];
 ctx.beginPath();for(const q of chain)ctx.lineTo(q[0],q[1]);ctx.closePath();
 ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle='#33474c';ctx.lineWidth=1.5;ctx.stroke();
}
const views=cameras.map((c,i)=>{
 const el=document.createElement('section');el.className='card';
 el.innerHTML='<div class="info"><span><b>C'+(i+1)+'</b>'+(c.mesh?'Сквозь сетку':'Прямой обзор')+'</span><strong></strong></div><canvas width="1280" height="800" aria-label="Схема C'+(i+1)+'"></canvas>';
 document.querySelector('.wall').insertBefore(el,document.querySelector('aside'));
 return {c,el,ctx:el.querySelector('canvas').getContext('2d'),status:el.querySelector('strong'),bg:scene(c),net:screen(c)};
});
function view(cam,r,i){
 const {ctx,c,bg,net,el,status}=cam;
 const [reason,u,v]=r[3][i],ok=reason==='visible';
 status.textContent=reasons[reason]||reason;
 status.className=ok?'ac':['fov','no_source'].includes(reason)?'muted':'or';
 el.classList.toggle('focus',ok);ctx.drawImage(bg,0,0);
 const z=a=>dot(sub(court(a),c.o),c.f);
 for(const actor of [...r[2]].sort((a,b)=>z(b)-z(a)))cylinder(ctx,c,actor);
 if(net&&$('overlay').checked)ctx.drawImage(net,0,0,1280,800);
 const q=r[1]&&projection(c,court(r[1]));
 if(ok){
  const radius=q?fy*.0325/q[2]:3;
  ring(ctx,u,v,radius,'#fff','#1b2b28',1.5);
  ring(ctx,u,v,Math.max(21,radius+8),null,'#cafa7d',5);
  ring(ctx,u,v,Math.max(25,radius+12),null,'#091625a0',2);
  ctx.font='25px ui-monospace,Menlo,monospace';ctx.fillStyle='#061617cf';ctx.fillRect(19,732,369,46);
  ctx.fillStyle='#cafa7d';ctx.fillText('u '+u.toFixed(1)+'  v '+v.toFixed(1)+' px',33,764);
 }else if($('ground').checked&&q&&q[0]>0&&q[0]<1280&&q[1]>0&&q[1]<800){
  ring(ctx,q[0],q[1],22,null,'#ffbc77',5,[10,7]);
  ring(ctx,q[0],q[1],4,'#ffbc77');
 }
}
function plan(r){
 const ctx=$('plan').getContext('2d'),x=u=>90+34*u,y=v=>40+34*v;
 ctx.clearRect(0,0,520,760);
 ctx.fillStyle='#244249';ctx.fillRect(90,40,340,340);
 ctx.fillStyle='#213739';ctx.fillRect(90,380,340,340);
 ctx.strokeStyle='#a5babc';ctx.lineWidth=3;ctx.strokeRect(90,40,340,680);
 for(const d of [3.05,16.95])line(ctx,[90,y(d)],[430,y(d)],'#a5babc',3);
 line(ctx,[260,y(3.05)],[260,y(16.95)],'#a5babc',3);
 line(ctx,[80,y(10)],[440,y(10)],'#eff9f3',4,[12,8]);
 ctx.fillStyle='#c9dada';ctx.font='23px -apple-system,Arial';ctx.textAlign='center';
 ctx.fillText('C1 + C2',260,28);ctx.fillText('C3 + C4',260,750);
 for(let i=0;i<4;i++){
  const c=cameras[i],seen=r[3][i][0]==='visible';
  const base=[260+c.o[1]*34,380+c.o[0]*34];
  line(ctx,base,[base[0]+c.f[1]*87,base[1]+c.f[0]*87],seen?'#cafa7d':'#7798a2',seen?5:3);
 }
 ctx.fillStyle='#fff';ctx.fillRect(241,382,38,12);
 for(const p of r[2])ring(ctx,x(p[0]),y(p[1]),10,'#bcd3da','#183134',3);
 if(r[1]&&$('ground').checked){
  const [u,v]=r[1],q=[x(u),y(v)];
  ring(ctx,q[0],q[1],17,'#121d26','#ffbc77',3,[6,3]);
  ring(ctx,q[0],q[1],7,'#ffbc77');
 }
}
const duration=rows.at(-1)[0]-rows[0][0],fps=Math.round((rows.length-1)/duration);
const count=(r,s=0,e=4)=>r[3].slice(s,e).filter(q=>q[0]==='visible').length;
const has=(r,k)=>r[3].some(a=>a[0]===k);
const any=r=>count(r)>0;
const stereo=r=>count(r,0,2)===2||count(r,2,4)===2;
const src=rows.filter(r=>r[1]),both=src.filter(stereo),visible=src.filter(any);
const stats=[['Всего кадров',rows.length],['Есть исходная 3D-гипотеза',src.length],['Хотя бы один канал видит мяч',visible.length],['Оба канала одной пары видят мяч',both.length]];
$('stats').innerHTML=stats.map(([label,n])=>'<div><b>'+n.toLocaleString('ru-RU')+'</b><small>'+label+'</small></div>').join('');
$('spec').textContent=fps+' Гц · высота 760 мм · база 120 мм';
$('start').textContent=stamp(rows[0][0]);$('end').textContent=stamp(rows.at(-1)[0]);
$('scrub').max=rows.length-1;
const coverage=layer(2200,56);
for(let pair=0;pair<2;pair++){
 const arr=new Uint8Array(2200);
 for(let i=0;i<rows.length;i++){
  const x=Math.floor(i*2200/rows.length),row=rows[i];
  const n=count(row,pair*2,pair*2+2);
  const k=n?n+1:row[1]&&Math.sign(row[1][1]-10)===cameras[pair*2].side?1:0;
  arr[x]=Math.max(arr[x],k);
 }
 for(let x=0;x<arr.length;x++){
  coverage.fillStyle=tones[arr[x]];coverage.fillRect(x,pair*30,1,26);
 }
}
let current=0,playing=false,first=0,epoch=0,raf=0;
function paint(i){
 current=Math.max(0,Math.min(rows.length-1,i));
 const r=rows[current],n=count(r);
 $('time').textContent=stamp(r[0]);$('tick').textContent='Кадр '+Math.round(r[0]*fps);
 $('scrub').value=String(current);
 $('stat').textContent=n===2?'Две камеры видят мяч':n===1?'Одна камера видит мяч':r[1]?'Мяч не наблюдается':'Нет исходной 3D';
 $('stat').className=n===2?'ac':n?'blue':r[1]?'or':'muted';
 $('geo').textContent=r[1]&&$('ground').checked?'3D · высота '+fixed(r[1][2])+' м':'';
 $('roster').textContent='В модели игроков — '+r[2].length;
 for(const [k,v] of views.entries())view(v,r,k);
 plan(r);
 const ctx=$('coverage').getContext('2d'),a=current/(rows.length-1)*2199;
 ctx.clearRect(0,0,2200,56);ctx.drawImage(coverage.canvas,0,0);
 line(ctx,[a,0],[a,56],'#162027',10);line(ctx,[a,0],[a,56],'#ffffff',5);
}
function pause(){
 playing=false;cancelAnimationFrame(raf);$('play').textContent='▶ Пуск';
}
function seek(i){pause();paint(i)}
function loop(now){
 if(!playing)return;
 const i=first+Math.floor((now-epoch)/1000*fps*Number($('speed').value));
 if(i!==current)paint(i);
 if(i>=rows.length-1)pause();else raf=requestAnimationFrame(loop);
}
function toggle(){
 if(playing){pause();return}
 if(current===rows.length-1)paint(0);
 first=current;epoch=performance.now();playing=true;
 $('play').textContent='Ⅱ Пауза';raf=requestAnimationFrame(loop);
}
$('scrub').oninput=e=>seek(Number(e.target.value));
$('play').onclick=toggle;$('back').onclick=()=>seek(current-1);$('next').onclick=()=>seek(current+1);
$('speed').onchange=()=>{first=current;epoch=performance.now()};
$('overlay').onchange=$('ground').onchange=()=>paint(current);
$('coverage').style.cursor='pointer';
$('coverage').onclick=e=>{const box=e.target.getBoundingClientRect();seek(Math.round((e.clientX-box.left)/box.width*(rows.length-1)))};
document.addEventListener('keydown',e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT')return;
 if(e.code==='Space'){if(e.target.tagName==='BUTTON'||e.target.type==='checkbox')return;e.preventDefault();toggle()}
 if(e.code==='ArrowRight'||e.code==='ArrowLeft'){e.preventDefault();seek(current+(e.code==='ArrowRight'?1:-1)*(e.shiftKey?fps:1))}
});
const markers=[
 ['Стерео · сетка',r=>count(r,0,2)===2],
 ['Стерео · прямо',r=>count(r,2,4)===2],
 ['Нить сетки',r=>has(r,'mesh')],['Игрок',r=>has(r,'body')],['Малый размер',r=>has(r,'small')],
 ['У сетки',r=>r[1]&&Math.abs(r[1][1]-10)<.5],
 ['Опоздание',r=>has(r,'late_source')],['Пропуск',r=>!r[1]]
];
for(const [name,test] of markers){
 const b=document.createElement('button'),hits=[];let prev=-1e9;
 for(let i=0;i<rows.length;i++)if(test(rows[i])){if(i-prev>fps*.2)hits.push(i);prev=i}
 b.disabled=!hits.length;b.textContent=name;b.title=hits.length+' эпизодов';
 b.onclick=()=>seek(hits.find(i=>i>current)??hits[0]);
 $('jump').appendChild(b);
}
const chosen=rows.findIndex(r=>r[2].length===4&&has(r,'mesh')&&any(r));
paint(chosen!==-1?chosen:Math.max(0,rows.findIndex(stereo)));
</script>
</body></html>
