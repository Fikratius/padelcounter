'use strict';
const el=id=>document.getElementById(id);
const show=(id,value)=>{el(id).textContent=typeof value==='string'?value:JSON.stringify(value,null,2)};
const auth='swooshOwner';
const queueMessages={
  blocked:'Приостановлен',vk_token_required:'Требуется токен VK',
  public_listing_only:'Карточки из открытого списка. Для автообновления нужен VK API, для анализа нужны оригиналы',
  vk_catalog_only:'Каталог VK',
  free_quota_unverified:'Бесплатная квота и запрет списаний не подтверждены',
  cloud_worker_only:'Нужен облачный исполнитель',quota_exhausted:'Квота исчерпана',
  manifest_missing_or_invalid:'Нет корректного манифеста',
  awaiting_sync:'Ожидает синхронизации',no_authorized_original:'Нет разрешённого оригинала',
  processing_not_granted:'Нет разрешения на обработку',metadata_only:'Только каталог',
  ready:'Готов',waiting:'В ожидании',not_final:'Эфир ещё идёт'
};
const describe=x=>queueMessages[x]??x;
let busy=false;
let selected=null;
function logout() {
  sessionStorage.removeItem(auth);
  el('panel').hidden=el('logout').hidden=true;
  el('login').hidden=false;
  el('login').reset();
  for (const id of ['decisionResult','experimentResult','sources','usage','metrics','reviews','experiments','feedback','matches','pending']) show(id,'');
  el('decision').reset();
  el('released').replaceChildren();
  selected=null;
  show('cloudStats','');
  show('cloudLog','');
  el('openTask').hidden=true;
}
async function request(path,data) {
  const token=sessionStorage.getItem(auth);
  if (!token) throw Error('Введите токен владельца.');
  const headers={Authorization:'Bearer '+token};
  const options={cache:'no-store',mode:'same-origin',redirect:'error',headers};
  if (data) {
    options.method='POST';
    headers['Content-Type']='application/json';
    options.body=JSON.stringify(data);
  }
  let response;
  try {response=await fetch('/api/owner/'+path,options)}
  catch {throw Error('Сервер недоступен. Проверьте соединение.')}
  if (!response.ok) {
    if ([401,403].includes(response.status)) {logout();throw Error('Нет доступа. Проверьте токен владельца.')}
    if (response.status===409) throw Error('Версия изменилась. Уточните revision и повторите.');
    if (response.status===429) throw Error('Лимит запросов исчерпан. Повторите позже.');
    throw Error('Запрос отклонён ('+response.status+'). Проверьте поля и состояние очереди.');
  }
  return response.json();
}
async function status() {
  const {catalog,reviews,budget,experiments,matches,pending,counters,released,cloud_reviews=[]}=await request('status');
  show('cloudLog',cloud_reviews);
  const latest=cloud_reviews[0];
  if (!latest) show('cloudStats','Нет отчётов.');
  else if (latest.status==='measured') {
    const {before,after,visual_only}=latest.scores;
    show('cloudStats','По скорости '+before.correct+'/'+before.n+' · По внешнему виду '+
      visual_only.correct+'/'+before.n+' · После обучения '+after.correct+'/'+after.n);
  } else show('cloudStats','Последняя проверка остановлена · '+latest.reason);
  el('login').hidden=true;
  el('panel').hidden=el('logout').hidden=false;
  const counts=[
    ['Найдено записей',catalog.discovered],['Доступно оригиналов',catalog.authorized],
    ['Полные матчи',catalog.full_matches+' / 500'],['С эталоном',catalog.with_reference],
    ['Задания',reviews.tasks],['Метки обучения',reviews.train_labels],
    ['Спорные эпизоды',counters.disputed_tasks],['Использовано меток',counters.used_train_labels]
  ];
  el('metrics').replaceChildren();
  for (const [label,value] of counts) {
    const cell=document.createElement('div'),number=document.createElement('strong');
    number.textContent=value;
    cell.append(number,label);
    el('metrics').append(cell);
  }
  show('budget',budget.status==='verified'?'Тариф проверен':'Запуск приостановлен');
  show('limits',[describe(budget.reason),'Лимит задач — '+(budget.limit_jobs??'не задан'),
    'Лимит в байтах — '+(budget.limit_bytes??'не задан')].filter(Boolean).join(' · '));
  show('usage',{queue:catalog.queue,usage:catalog.usage,durations:catalog.durations,
    duration_seconds:catalog.duration_seconds,counters});
  show('reviews',reviews);
  show('matches',matches);
  el('pending').replaceChildren();
  selected=null;
  el('released').replaceChildren();
  for (const clip of released) {
    const item=document.createElement('li'),withdraw=document.createElement('button');
    withdraw.type='button';
    withdraw.textContent='Закрыть показ № '+clip.episode;
    withdraw.onclick=()=>run(async()=>{
      await request('release',{task_id:clip.id,revision:clip.revision,approve:false});
      await status();
      return 'Доступ к эпизоду закрыт.';
    });
    item.append(withdraw);
    el('released').append(item);
  }
  for (const task of pending) {
    const item=document.createElement('li'),choose=document.createElement('button');
    choose.type='button';
    choose.textContent='№ '+task.episode+' · '+task.question+' · '+task.state+' · ответов '+(task.summary.substantive??0);
    choose.onclick=()=>{
      el('taskId').value=task.id;
      el('taskId').oninput();
      selected=task;
      el('release').disabled=!!task.public;
      el('json').value=JSON.stringify({answer:'',revision:task.revision},null,2);
      el('openTask').focus();
    };
    item.append(choose);
    el('pending').append(item);
  }
  show('experiments',experiments??{});
  el('sources').replaceChildren();
  for (const src of catalog.sources) {
    const row=document.createElement('li'), name=document.createElement('strong');
    name.textContent=src.locator;
    row.append(name,document.createElement('br'),[describe(src.status),describe(src.reason),src.manifest,
      describe(src.manifest_status),describe(src.manifest_reason)].filter(Boolean).join(' · '));
    if (src.grant) row.append(document.createElement('br'),[
      src.grant.process?'Обработка разрешена':'Обработка закрыта',
      src.grant.training?'Обучение разрешено':'Обучение закрыто',
      src.grant.public?'Публичный показ разрешён':'Без публичного показа'
    ].join(' · '));
    el('sources').append(row);
  }
  if (!catalog.sources.length) show('sources','Источников пока нет.');
}
async function run(action) {
  if (busy) return;
  busy=true;
  for (const item of document.querySelectorAll('button')) item.disabled=true;
  show('feedback','Обновляем данные…');
  try {
    const message=await action();
    show('feedback',message||'');
  } catch (error) {
    show('feedback',error.message);
    el('feedback').scrollIntoView({block:'center'});
  } finally {
    busy=false;
    for (const item of document.querySelectorAll('button')) item.disabled=false;
    el('release').disabled=!selected||!!selected.public;
  }
}
el('login').onsubmit=event=>{
  event.preventDefault();
  sessionStorage.setItem(auth,el('token').value.trim());
  el('token').value='';
  run(status);
};
el('logout').onclick=logout;
el('refresh').onclick=()=>run(status);
el('type').onchange=()=>{
  const vk=el('type').value==='vk';
  el('locator').value=vk?'https://vkvideo.ru/@plai.sport':'';
  el('locator').placeholder=vk?'':'plai-2026';
  show('sourceLabel',vk?'Канал, плейлист или видео':'Имя источника');
};
el('add').onsubmit=event=>{
  event.preventDefault();
  run(async()=>{
    const type=el('type').value,alias=el('locator').value.trim(),manifest=el('manifest').value.trim()||null;
    const locator=type==='vk'?alias:type+':'+alias;
    if (type==='vk'?!/^https:\/\/vkvideo\.ru\/(?:@[\w.]+|video-?\d+_\d+|playlist\/-?\d+_\d+)$/.test(alias):
      !/^[\w.-]+$/.test(alias)) throw Error('Укажите ссылку VK Видео без параметров или имя источника.');
    if (manifest && !/^[\w.-]+$/.test(manifest)) throw Error('Укажите имя манифеста без URL.');
    const {id}=await request('sources',{locator,manifest});
    await status();
    return 'Источник сохранён · '+id;
  });
};
el('taskId').oninput=()=>{
  selected=null;
  el('release').disabled=true;
  const id=el('taskId').value.trim();
  el('openTask').hidden=!id;
  el('openTask').href='/?private=1&id='+encodeURIComponent(id);
  show('decisionResult','');
};
el('release').onclick=()=>run(async()=>{
  const task=selected;
  if (!task || task.public || task.id!==el('taskId').value.trim()) return;
  if (!confirm('Вы просмотрели весь фрагмент № '+task.episode+', проверили маски и права? Разрешить доступ всем по ссылке?')) return;
  await request('release',{task_id:task.id,revision:task.release_revision,approve:true,mask_checked:true});
  await status();
  return 'Ссылка на эпизод — '+location.origin+'/?id='+encodeURIComponent(task.id);
});
function decide(revoke) {
  run(async()=>{
    const task_id=el('taskId').value.trim();
    if (!task_id) throw Error('Укажите ID задания.');
    let body;
    try {body=JSON.parse(el('json').value||'{}')}
    catch {throw Error('Проверьте синтаксис JSON.')}
    if (!body || typeof body!=='object' || Array.isArray(body)) throw Error('Ожидается объект JSON.');
    if (revoke) body={answer:'revoke',revision:body.revision};
    else if (!body.answer || body.answer==='revoke') throw Error('Укажите ответ в поле answer. Для отзыва есть отдельная кнопка.');
    if (!confirm((revoke?'Отозвать решение для ':'Подтвердить решение для ')+task_id+'?')) return;
    const result=await request('adjudicate',{...body,task_id});
    show('decisionResult',result);
    if (Number.isInteger(result.revision)) el('json').value=JSON.stringify({...body,revision:result.revision},null,2);
    await status();
    return revoke?'Решение отозвано.':'Решение сохранено.';
  });
}
el('decision').onsubmit=event=>{event.preventDefault();decide(false)};
el('revoke').onclick=()=>decide(true);
el('run').onclick=()=>run(async()=>{
  show('experimentResult',await request('experiment',{}));
  await status();
  return 'Результат запроса показан в разделе экспериментов.';
});
if (sessionStorage.getItem(auth)) run(status);
