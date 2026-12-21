'use strict';

// media_times locates frames in the playable clip. The PTS array and time
// base belong to the original recording, which can have variable frame rate.
function frameAt(times, seconds) {
  let lo=0, hi=times.length;
  while (lo+1<hi) {
    const mid=(lo+hi)>>1;
    if (times[mid]<=seconds+1e-7) lo=mid;
    else hi=mid;
  }
  return lo;
}

function sourceTime(pts,[num,den]) {
  const ms=Math.round(pts*num*1000/den);
  const two=n=>String(Math.floor(n)).padStart(2,'0');
  const t=Math.abs(ms);
  return (ms<0?'−':'')+two(t/3600000)+':'+two(t/60000%60)+':'+two(t/1000%60)+'.'+String(t%1000).padStart(3,'0');
}

// Browsers display the rotated movie. Send coordinates in that visible
// orientation. The API converts once to the raw sensor orientation.
function pictureRect(width,height,videoWidth,videoHeight) {
  const k=Math.min(width/videoWidth,height/videoHeight);
  const w=k*videoWidth,h=k*videoHeight;
  return {x:(width-w)/2,y:(height-h)/2,w,h};
}

function pointInPicture(rect,x,y) {
  const u=(x-rect.x)/rect.w,v=(y-rect.y)/rect.h;
  return u>=0&&u<=1&&v>=0&&v<=1?{x:u,y:v}:null;
}

function reviewPage() {
  const el=id=>document.getElementById(id);
  const video=el('video'),screen=el('screen'),timeline=el('timeline');
  const params=new URLSearchParams(location.search);
  const owner=params.get('private')==='1';
  const issues=['skip','bad_video','longer'];
  const names={frame:'Контакт',last_hit:'Последний удар',start_frame:'Начало',end_frame:'Конец',ball:'Мяч'};
  const categories={net:'Что видно',serve:'Подача',outcome:'Итог розыгрыша',winner:'Кому начислить очко',
    order:'Порядок касаний',bounds:'Границы розыгрыша',ball:'Положение мяча',contact:'Контакт'};
  let task,csrf,blobURL,lo,hi,index=0,expanded=false,loop=true,placing=false,ready=false;
  let answer='',fields={},callback=null,mediaSequence=0;
  const time=i=>sourceTime(task.pts[i],task.time_base);
  const label=value=>task.choices.find(c=>c.value===value)?.label??(value==='revoke'?'Ответ отозван':value);
  const say=message=>{el('error').textContent=message};
  const pressed=(node,value)=>node.setAttribute('aria-pressed',String(value));
  const button=(text,action)=>{
    const node=document.createElement('button');
    node.textContent=text;
    node.type='button';
    node.onclick=action;
    return node;
  };

  function endpoint(path,id) {
    const url=new URL(path,location.origin);
    if (owner) url.searchParams.set('private','1');
    if (id) url.searchParams.set('id',id);
    return url;
  }
  async function request(url,body) {
    const headers={};
    if (owner) {
      const token=sessionStorage.getItem('swooshOwner');
      if (!token) throw Error('Для закрытого просмотра войдите через панель владельца.');
      headers.Authorization='Bearer '+token;
    }
    const init={headers,cache:'no-store',mode:'same-origin',redirect:'error'};
    if (body) {
      headers['X-CSRF']=csrf;
      headers['Content-Type']='application/json';
      init.method='POST';
      init.body=JSON.stringify(body);
    }
    let response;
    try { response=await fetch(url,init) }
    catch { throw Error('Проверьте соединение и повторите попытку.') }
    if (!response.ok) {
      const reason={
        400:'Проверьте выбранные кадры и ответ.',401:'Нужен доступ владельца.',
        403:'Нет доступа или сеанс истёк. Обновите страницу.',404:'Эпизод недоступен.',
        409:'Ответ уже изменён. Обновите страницу, чтобы увидеть его.',
        422:'Проверьте данные разметки.',429:'Слишком много запросов. Повторите чуть позже.'
      };
      throw Error(reason[response.status] || 'Сервер временно недоступен. Попробуйте ещё раз.');
    }
    return response;
  }

  function draw() {
    const canvas=el('marks'), ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if (!ready || fields.x==null || fields.frame!==index || placing) return;
    const rect=pictureRect(screen.clientWidth,screen.clientHeight,video.videoWidth,video.videoHeight);
    const scale=window.devicePixelRatio || 1;
    canvas.width=screen.clientWidth*scale;
    canvas.height=screen.clientHeight*scale;
    ctx.scale(scale,scale);
    ctx.beginPath();
    ctx.arc(rect.x+fields.x*rect.w,rect.y+fields.y*rect.h,10,0,2*Math.PI);
    ctx.strokeStyle='#132a1f';
    ctx.lineWidth=5;
    ctx.stroke();
    ctx.strokeStyle='#dafe69';
    ctx.lineWidth=3;
    ctx.stroke();
  }
  function showFrame(i) {
    index=i;
    timeline.value=String(i);
    el('clock').textContent=time(i);
    timeline.setAttribute('aria-valuetext','Кадр '+(i+1)+', '+time(i));
    el('prev').disabled=i<=lo;
    el('nextFrame').disabled=i>=hi;
    el('sides').hidden=!(task.question==='winner' && i===task.reference_frame && video.paused && !placing);
    draw();
  }
  function seek(i) {
    if (!ready) return;
    video.pause();
    i=Math.max(lo,Math.min(hi,i));
    const times=task.media_times;
    // Aim inside the presentation interval, away from rounding at a cut.
    const end=times[i+1]??video.duration;
    video.currentTime=times[i]+Math.max(0,Math.min(.01,(end-times[i])/2));
    showFrame(i);
  }
  function limits() {
    [lo,hi]=expanded?[0,task.pts.length-1]:task.context;
    timeline.min=String(lo);
    timeline.max=String(hi);
    el('expand').textContent=expanded?'Короткий повтор':task.whole_rally?'Весь розыгрыш':'Весь фрагмент';
    el('expand').hidden=task.context[0]===0 && task.context[1]===task.pts.length-1;
  }
  function at(i) {
    if (i<lo || i>hi) { expanded=true; limits() }
    seek(i);
  }
  function playState() {
    const paused=video.paused;
    el('playIcon').setAttribute('d',paused?'M5 2v16l13-8Z':'M4 2h4v16H4zm8 0h4v16h-4z');
    el('play').setAttribute('aria-label',paused?'Смотреть':'Пауза');
    if (ready) showFrame(index);
  }
  function play() {
    if (!ready) return;
    if (!video.paused) { video.pause(); return }
    if (index>=hi || video.ended) seek(lo);
    video.play().catch(err=>{if(err.name!=='AbortError') say('Не удалось запустить видео. Попробуйте ещё раз.')});
  }
  function update(seconds) {
    if (!ready || video.paused || video.seeking) return;
    const i=frameAt(task.media_times,seconds);
    if (i>hi) {
      if (loop) { video.currentTime=task.media_times[lo]; showFrame(lo) }
      else seek(hi);
    } else if (i!==index) showFrame(Math.max(lo,i));
  }
  function tick() {
    if (!video.paused && video.requestVideoFrameCallback && callback==null) {
      callback=video.requestVideoFrameCallback((_,frame)=>{callback=null; update(frame.mediaTime); tick()});
    }
  }
  video.onplay=()=>{playState();tick()};
  video.onpause=()=>{
    if (callback!=null) video.cancelVideoFrameCallback(callback);
    callback=null;
    playState();
  };
  video.ontimeupdate=()=>{if (!video.requestVideoFrameCallback) update(video.currentTime)};
  video.onended=()=>{if (ready && loop) {seek(lo);play()}};
  el('prev').onclick=()=>seek(index-1);
  el('nextFrame').onclick=()=>seek(index+1);
  el('play').onclick=play;
  timeline.oninput=()=>seek(Number(timeline.value));
  el('reference').onclick=()=>at(task.reference_frame);
  el('expand').onclick=()=>{expanded=!expanded; limits(); seek(lo)};
  el('loop').onclick=()=>{loop=!loop; pressed(el('loop'),loop)};
  for (const rate of el('rates').children) rate.onclick=()=>{
    video.defaultPlaybackRate=video.playbackRate=Number(rate.value);
    for(const node of el('rates').children) pressed(node,node===rate);
  };
  window.addEventListener('resize',draw);
  function mediaError() {
    ready=false;
    el('mediaStatus').textContent='Видео недоступно';
    el('mediaStatus').hidden=false;
    el('playback').disabled=true;
    el('retryVideo').hidden=false;
    selections();
  }
  async function loadVideo() {
    const sequence=++mediaSequence;
    ready=false;
    video.pause();
    if (blobURL) URL.revokeObjectURL(blobURL);
    blobURL=null;
    el('retryVideo').hidden=true;
    el('mediaStatus').textContent='Загружаем видео…';
    el('mediaStatus').hidden=false;
    el('playback').disabled=true;
    video.classList.remove('loaded');
    video.onerror=mediaError;
    video.onloadeddata=()=>{
      if (sequence!==mediaSequence) return;
      ready=true;
      el('mediaStatus').hidden=true;
      el('playback').disabled=false;
      video.classList.add('loaded');
      at(task.reference_frame);
      selections();
    };
    const url=endpoint('/media/'+encodeURIComponent(task.id));
    if (!owner) video.src=url.href;
    else {
      try {
        const response=await request(url);
        const blob=await response.blob();
        if (sequence!==mediaSequence) return;
        blobURL=URL.createObjectURL(blob);
        video.src=blobURL;
      } catch { if(sequence===mediaSequence) mediaError() }
    }
  }
  el('retryVideo').onclick=loadVideo;

  function markers() {
    el('events').replaceChildren();
    screen.classList.toggle('target',placing);
    el('hint').textContent=placing?'Коснитесь центра мяча на видео.':task.question==='winner'?
      'Сравните пары на опорном кадре. Если стороны неясны, выберите «Не видно».':'';
    for (const [field,name] of Object.entries(names)) {
      const row=document.createElement('div'), ball=field==='ball';
      const value=ball?fields.x:fields[field];
      const mark=button(name,()=>{
        if (!ready) return;
        video.pause();
        if (ball) {
          placing=!placing;
          if (placing) screen.scrollIntoView({block:'center'});
        } else {
          placing=false;
          if (field==='frame' && fields.frame!==index) {delete fields.x;delete fields.y}
          fields[field]=index;
        }
        markers();
      });
      if (ball) pressed(mark,placing);
      const note=document.createElement('span');
      note.textContent=ball&&placing?'Отменить':value==null?'Отметить':ball?
        Math.round(fields.x*100)+'% × '+Math.round(fields.y*100)+'%':time(value);
      mark.append(note);
      const clear=button('×',()=>{
        if (ball || field==='frame') {delete fields.x;delete fields.y}
        if (!ball) delete fields[field];
        placing=false;
        markers();
      });
      clear.setAttribute('aria-label','Убрать отметку «'+name+'»');
      clear.hidden=value==null;
      row.append(mark,clear);
      el('events').append(row);
    }
    draw();
  }
  screen.onclick=event=>{
    if (!placing) {play(); return}
    if (!ready || video.seeking) return;
    video.pause();
    const box=video.getBoundingClientRect();
    const rect=pictureRect(box.width,box.height,video.videoWidth,video.videoHeight);
    const point=pointInPicture(rect,event.clientX-box.left,event.clientY-box.top);
    if (!point) {el('hint').textContent='Коснитесь самого кадра. Поля вокруг видео не учитываются.';return}
    Object.assign(fields,point,{frame:index});
    placing=false;
    markers();
    el('hint').textContent='Мяч отмечен на кадре '+(index+1)+' · '+time(index);
  };

  function selections() {
    for (const node of document.querySelectorAll('#options button,#issues button')) pressed(node,node.value===answer);
    el('save').disabled=!answer || (!ready && !issues.includes(answer));
    el('save').textContent=issues.includes(answer)?label(answer):task.mine?'Сохранить правку':'Сохранить ответ';
    el('reference').disabled=el('expand').disabled=!ready;
    if (ready) showFrame(index);
  }
  function edit() {
    const mine=task.mine;
    say('');
    el('cancel').hidden=!mine;
    el('review').hidden=false;
    el('saved').hidden=true;
    answer=mine?.answer==='revoke'?'':mine?.answer??'';
    fields={};
    for (const key of ['frame','x','y','last_hit','start_frame','end_frame']) if (mine?.[key]!=null) fields[key]=mine[key];
    el('missed').checked=!!mine?.missed;
    el('wrong_time').checked=!!mine?.wrong_time;
    el('order').value=mine?.order??'';
    el('orderRow').hidden=task.question==='order';
    el('confidence').value=String(mine?.confidence??.75);
    if (!el('confidence').value) el('confidence').value='0.75';
    placing=false;
    el('advanced').open=['ball','contact','bounds'].includes(task.question);
    el('options').replaceChildren();
    el('issues').replaceChildren();
    const choices=task.choices.filter(c=>!issues.includes(c.value));
    el('options').classList.toggle('long',choices.length>3 || choices.some(c=>c.label.length>10));
    for (const choice of task.choices) {
      const node=button(choice.label,()=>{
        answer=choice.value;
        say('');
        placing=task.question==='ball' && answer==='visible' && fields.x==null;
        if (placing) {video.pause();screen.scrollIntoView({block:'center'})}
        markers();
        selections();
      });
      node.value=choice.value;
      el(issues.includes(choice.value)?'issues':'options').append(node);
    }
    markers();
    selections();
  }
  function saved() {
    video.pause();
    placing=false;
    edit();
    el('review').hidden=true;
    el('saved').hidden=false;
    el('result').textContent='Ответ сохранён · '+label(task.mine.answer);
    el('versions').replaceChildren();
    for (const entry of task.history??[]) {
      const row=document.createElement('li');
      row.textContent='Версия '+entry.revision+' · '+label(entry.answer)+(entry.frame==null?'':' · '+time(entry.frame));
      el('versions').append(row);
    }
    el('history').hidden=!task.history?.length;
    el('next').disabled=false;
  }
  el('edit').onclick=edit;
  el('cancel').onclick=saved;
  el('save').onclick=async()=>{
    if (el('review').disabled || el('save').disabled) return;
    say('');
    const body={task_id:task.id,answer,revision:task.mine?.revision??0,confidence:Number(el('confidence').value)};
    if (!issues.includes(answer) && answer!=='unclear') {
      const visible=answer==='visible';
      if (visible && task.question==='ball' && fields.x==null) return say('Укажите положение мяча на видео.');
      if (visible && task.question==='contact' && fields.frame==null) return say('Отметьте кадр контакта.');
      if (fields.start_frame!=null || fields.end_frame!=null || (visible && task.question==='bounds')) {
        if (!(fields.start_frame<fields.end_frame)) return say('Отметьте начало и конец розыгрыша в порядке игры.');
        if ([fields.frame,fields.last_hit].some(i=>i!=null && (i<fields.start_frame || i>fields.end_frame)))
          return say('Контакт и последний удар должны быть внутри розыгрыша.');
      }
      Object.assign(body,fields);
      if (el('missed').checked) body.missed=true;
      if (el('wrong_time').checked) body.wrong_time=true;
      if (el('order').value && !el('orderRow').hidden) body.order=el('order').value;
    }
    el('review').disabled=true;
    video.pause();
    try {
      const result=await (await request(endpoint('/api/answer'),body)).json();
      if (result.task?.id!==task.id || !result.task.mine) throw Error('Сервер не подтвердил ответ. Повторите попытку.');
      task=result.task;
      csrf=result.csrf??csrf;
      saved();
      el('next').focus();
    } catch (error) { say(error.message) }
    finally { el('review').disabled=false }
  };

  async function load(id) {
    video.pause();
    el('task').hidden=el('share').hidden=el('url').hidden=true;
    el('notice').hidden=false;
    el('reload').hidden=true;
    el('message').textContent='Ищем эпизод…';
    try {
      const data=await (await request(endpoint('/api/task',id))).json();
      if (!data.task) {
        el('message').textContent=id?'Эпизод недоступен.':'Пока нет эпизодов для разбора. Спасибо за помощь!';
        el('reload').hidden=false;
        el('reload').onclick=()=>load();
        return;
      }
      task=data.task;
      csrf=data.csrf;
      ready=false;
      expanded=false;
      index=task.reference_frame;
      limits();
      el('episode').textContent=(task.synthetic?'Симуляция · ':'')+'Эпизод № '+task.episode;
      el('category').textContent=categories[task.question]??'Разбор эпизода';
      el('prompt').textContent=task.prompt;
      el('notice').hidden=true;
      el('task').hidden=false;
      el('share').hidden=owner;
      el('history').hidden=true;
      el('history').open=false;
      el('sides').hidden=true;
      el('clock').textContent=time(index);
      history.replaceState(null,'',endpoint('/',task.id));
      if (task.mine) saved();
      else edit();
      window.scrollTo(0,0);
      loadVideo();
    } catch (error) {
      el('message').textContent=error.message;
      el('reload').hidden=false;
      el('reload').onclick=()=>load(id);
    }
  }
  el('next').onclick=()=>load();
  el('share').onclick=async()=>{
    const url=endpoint('/',task.id).href;
    try {
      if (navigator.share) await navigator.share({title:document.title,url});
      else {
        await navigator.clipboard.writeText(url);
        el('share').lastChild.textContent='Скопировано';
        setTimeout(()=>{el('share').lastChild.textContent='Ссылка на эпизод'},2000);
      }
    } catch (error) {
      if (error.name==='AbortError') return;
      el('url').value=url;
      el('url').hidden=false;
      el('url').select();
    }
  };
  el('private').hidden=!owner;
  load(params.get('id'));
}

if (typeof document!=='undefined') reviewPage();
if (typeof module!=='undefined') module.exports={frameAt,sourceTime,pictureRect,pointInPicture};
