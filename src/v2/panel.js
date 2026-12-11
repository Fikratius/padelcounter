(()=>{
 const {triangulate,createTracker,createMatchEngine,opticalStateAt,semanticControl,runSwoosh,unifiedStateAt}=globalThis.SWOOSHCore;
 const $=id=>document.getElementById(id), A=JSON.parse($("sw11Data").textContent),B=JSON.parse($("sw14Data").textContent);
 const clips=[...A.rows.filter(r=>r.modes["0.12"].tested).map(r=>({id:r.id,frames:r.modes["0.12"].frames,layout:11})),...B.rows.map(r=>({id:r.id,frames:r.compare["25"].packed,layout:14}))];
 const lab=v9Fixtures().filter(f=>["fault","let","double","secondLet","serveWin"].includes(f.id)),initial={players:[{id:"A1",team:0},{id:"B1",team:1},{id:"A2",team:0},{id:"B2",team:1}],nearTeam:0};
 const core={triangulate,createTracker,createMatchEngine}, optics={ray:normaliseObservation,judge:judgeSwoosh11,stereo:stereo11};
 const side=x=>x===-1?"ближняя":x===1?"дальняя":"не установлена",fmt=t=>Number.isFinite(t)?Math.floor(t/60)+":"+((t%60).toFixed(2)).padStart(5,"0"):"—";
 const phases={unknown:"Фаза не установлена",rally_observed:"Наблюдается обмен ударами",local_end:"Оптическое завершение отрезка",serve_review:"Подача: проверка",rally:"Активный розыгрыш",await_serve:"Ожидание подачи",serve:"Подача",review:"Требуется проверка",finished:"Матч завершён"};
 const score=s=>s.tiebreak?s.points.join(" : "):s.points[0]>=3&&s.points[1]>=3?(s.points[0]===s.points[1]?"40 : 40":s.points[0]>s.points[1]?"AD : 40":"40 : AD"):s.points.map(p=>[0,15,30,40][p]??p).join(" : ");
 let replay,unified=null,imported=null,frames=[],timer=null;
 function stop(){if(timer!==null){clearInterval(timer);timer=null;}}
 function render(){
  if(!replay)return;const i=Math.min(frames.length-1,Number($("v2Time").value)||0),t=frames[i].t,r=opticalStateAt(replay,t,{createMatchEngine,rallyPhase:rallyPhaseBefore9}),s=r.state,c=r.current;
  $("v2Clock").textContent=fmt(t);$("v2Phase").textContent="Фаза: "+(phases[s?.phase??r.phase]??r.phase);
  $("v2Server").textContent=s?"Подающий: "+s.server+" · команда "+(s.serverTeam===0?"A":"B")+" · "+s.attempt+"-я попытка · "+(s.serviceCourt==="right"?"справа":"слева"):"Подающий: "+(r.localServe?side(r.localServe.side)+" сторона, личность неизвестна":"не установлен");
  $("v2Receiving").textContent="Принимающая сторона: "+side(s?.receivingSide);
  $("v2Score").textContent=s?score(s)+" · геймы "+s.games.join(":")+" · сеты "+s.sets.join(":")+(s.verified?"":" · заморожен"):"Счёт матча не установлен";
  const avg=xs=>xs.length?(xs.reduce((a,b)=>a+b,0)/xs.length).toFixed(2)+" с":"—";
  $("v2Tempo").textContent=s?"Пауза между очками: "+avg(s.tempo.betweenPoints)+" · между попытками: "+avg(s.tempo.betweenAttempts)+" · розыгрыш: "+avg(s.tempo.rallies):"Темп: нет непрерывно подтверждённой последовательности подач и очков.";
  $("v2Optical").textContent=r.localDecision?"Оптическое решение: очко "+side(r.localDecision.winnerSide)+" стороне · "+fmt(r.localDecision.readyAt):"Оптическое решение: пока нет";
  $("v2Caution").textContent=$("v2Mode").value==="control"?"Контрольный сценарий: события заданы искусственно, не результат распознавания.":s?"Лабораторная расстановка известна заранее. Неподтверждённая попытка замораживает счёт.":"Не переносим локальное оптическое решение в счёт матча без подтверждённых команд и подачи.";
  $("v2Track").textContent=c?.observed?"Трек "+c.trackId+" · "+c.position.map(v=>v.toFixed(2)).join(", ")+" м · σ≈"+c.sigma.toFixed(3)+" м":"Нет достоверной 3D-точки ("+(c?.status??"нет данных")+")";
  $("v2Coverage").textContent="Камеры: "+(c?.observations.join(", ")||"нет наблюдений")+" · 3D: "+r.observedCount+"/"+r.packets+" пакетов · σ — модельная оценка, не измеренная погрешность.";
  const canvas=$("v2Court"),g=canvas.getContext("2d"),X=x=>320+x*29,Y=y=>160+y*29;
  g.fillStyle="#0a222a";g.fillRect(0,0,640,320);g.strokeStyle="#b4d7de";g.strokeRect(X(-10),Y(-5),580,290);g.beginPath();g.moveTo(X(0),Y(-5));g.lineTo(X(0),Y(5));g.stroke();
  g.strokeStyle="#52717a";for(const x of [-6.95,6.95]){g.beginPath();g.moveTo(X(x),Y(-5));g.lineTo(X(x),Y(5));g.stroke();}
  if(c?.observed){g.strokeStyle="#9fbb69";g.beginPath();g.arc(X(c.position[0]),Y(c.position[1]),Math.max(3,29*c.sigma),0,Math.PI*2);g.stroke();g.fillStyle="#d8f859";g.beginPath();g.arc(X(c.position[0]),Y(c.position[1]),4,0,Math.PI*2);g.fill();}
  const u=unified?unifiedStateAt(unified,t):null;
  $("v2Mht").textContent=u?"MHT "+unified.mode+": "+u.count+" кандидатов к текущему времени":"MHT: контроль без оптики";
  $("v2Contacts").textContent=u?"Гипотезы контактов: "+u.contacts.length+" (не подтверждены)":"Гипотезы контактов: —";
  // FIP verdict for replay cannot be exposed before evidence availability. No verified witnesses supplied by UI.
  $("v2Fip").textContent=unified?"FIP: "+(unified.fip.status==="review"?"недостаточно подтверждённых событий":unified.fip.status):"FIP: контрольный сценарий";
  if(u?.mht&&t-u.mht.t<=.25){const [x,y,z]=u.mht.xyz;g.strokeStyle="#f1ac45";g.beginPath();g.arc(X(y-10),Y(x-5),7,0,Math.PI*2);g.stroke();}
  const tbody=$("v2Events");tbody.replaceChildren();for(const e of r.confirmed){const tr=document.createElement("tr");for(const v of [fmt(e.readyAt),e.kind,side(e.side)+(e.detail?" · "+e.detail:"")]){const td=document.createElement("td");td.textContent=v;tr.appendChild(td)}tbody.appendChild(tr)}
 }
 function run(){stop();if($("v2Mode").value==="control"){frames=Array.from({length:201},(_,i)=>({t:i/10}));unified=null;replay=semanticControl(initial);$("v2Time").max=String(frames.length-1);$("v2Time").value="0";render();return;}const real=$("v2Mode").value!=="lab";let cameras;if(real){const r=clips.find(x=>String(x.id)===$("v2Clip").value)??clips[0];frames=r.frames;cameras=r.layout===14?makeSwoosh14(.12,25):makeSwoosh11(.12);}else{const f=lab.find(x=>x.id===$("v2Clip").value)??lab[0];cameras=makeSwoosh11(.22);frames=makeSensorPackets(f.scene,cameras,120,()=>[]);}
 const selected=real?(clips.find(x=>String(x.id)===$("v2Clip").value)??clips[0]):null;
 const data=real&&imported&&String(imported.clipId)===String(selected?.id)?imported:null;
 const priorStereo=optics.stereo(frames,cameras);
 unified=runSwoosh({frames,cameras,optics,initial:real?null:initial,mode:$("v2MhtMode").value||"v2",rallyActiveAt:t=>rallyPhaseBefore9(priorStereo,t),sourceFrames:data?.frames??null,sourceDelay:data?.sourceDelay??0});
 replay=unified.replay;
 $("v2SourceStatus").textContent=data?"Импорт исходных стереокандидатов: отдельный источник, не наблюдения камер стенда.":imported?"Импорт не относится к выбранному эпизоду.":"Источник MHT: пакеты виртуальных камер.";$("v2Time").max=String(frames.length-1);$("v2Time").value="0";render();}
 function select(){if($("v2Mode").value==="control"){$("v2Clip").replaceChildren();const o=document.createElement("option");o.value="control";o.textContent="Ошибка → let → розыгрыш → пауза → следующий розыгрыш";$("v2Clip").appendChild(o);$("v2Clip").value="control";run();return;}const real=$("v2Mode").value!=="lab";$("v2Clip").replaceChildren();for(const r of real?clips:lab){const o=document.createElement("option");o.value=String(r.id);o.textContent=real?"№"+r.id+" · "+fmt(r.frames[0].t):r.name;$("v2Clip").appendChild(o);} $("v2Clip").value=real?"2":"double";run();}
 $("v2MhtMode").value="v2";
 $("v2MhtMode").addEventListener("change",run);
 $("v2ClearSource").addEventListener("click",()=>{imported=null;$("v2SourceFile").value="";run();});
 $("v2SourceFile").addEventListener("change",async()=>{try{const file=$("v2SourceFile").files?.[0];if(!file)return;const d=JSON.parse(await file.text());
 if(!Number.isInteger(d.clipId)||!Array.isArray(d.frames)||!Number.isFinite(d.sourceDelay)||d.sourceDelay<0||d.frames.length>200000||d.frames.some((f,i)=>!Number.isFinite(f.t)||(i>0&&f.t<=d.frames[i-1].t)||!Array.isArray(f.candidates)||f.candidates.length>8||f.candidates.some(c=>!Array.isArray(c.xyz)||c.xyz.length!==3||!c.xyz.every(Number.isFinite))))throw Error("Неверный формат стереокандидатов");
 imported=d;run();}catch(e){imported=null;$("v2SourceStatus").textContent="Ошибка импорта: "+e.message;}});
 $("v2Mode").value="real";$("v2Mode").addEventListener("change",select);$("v2Clip").addEventListener("change",run);$("v2Run").addEventListener("click",run);$("v2Time").addEventListener("input",render);$("v2Play").addEventListener("click",()=>{if(timer!==null){stop();return}if(Number($("v2Time").value)>=frames.length-1)$("v2Time").value="0";timer=setInterval(()=>{let i=Number($("v2Time").value);if(i>=frames.length-1){stop();return}const target=frames[i].t+.10;while(i<frames.length-1&&frames[i].t<target)i++;$("v2Time").value=String(i);render();},100);});
 select();
})();
