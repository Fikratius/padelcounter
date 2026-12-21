"""Build the offline, post-evaluation PARI viewer with relative paths to the four MP4s."""
import argparse
import hashlib
import json
from pathlib import Path


def build(root,clip='pari',refined=False):
    def read(name):
        return json.loads((root/name).read_text())
    if clip not in ('pari','next','control','game28','holdout'):
        raise ValueError('unsupported clip')
    prefix = clip+('.refined' if refined else '')
    check = read(prefix+'.check.json')
    if hashlib.sha256((root/(prefix+'.pred.json')).read_bytes()).hexdigest()!=check['predictionSha256']:
        raise ValueError('PARI prediction changed since scoring')
    pred = read(prefix+'.pred.json')
    video = read(clip+'/video.json')
    tracks = read(clip+'-tracks.jsonl')
    if (len(tracks['frames'])!=video['count'] or tracks['fps']!=video['fps']
            or tracks['id']!=clip or (check['end']-check['start'])*video['fps']!=video['count']):
        raise ValueError('video length mismatch')
    for k in range(1,5):
        if not (root/f'{clip}/C{k}.mp4').is_file():
            raise ValueError('missing channel')
    data = dict(clip=clip,refined=refined,fps=tracks['fps'],frames=tracks['frames'],start=check['start'],
                rallies=[dict({k:r.get(k) for k in ('t','readyAt','start','confidence','credited',
                         'reason','displayPoints','games','winnerSide')},
                         attempts=[p['start'] for p in r.get('serve',{}).get('attempts',[])])
                         for r in pred['rallies']],
                scores=[r for r in check['rows'] if r['event'] is not None],
                matched=check['correctStates'],total=check['referencePoints'])
    encoded = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    target = root/(prefix+'.html')
    target.write_text(PAGE.replace('/*DATA*/',encoded))
    return target


PAGE = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SWOOSH · PARI · Проверка гейма</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;background:#0e161b;color:#eff8fa;font:15px system-ui;max-width:1320px;padding:20px}
h1{font-size:clamp(21px,3vw,32px);letter-spacing:-.05em;margin:4px 0} header,.actions{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
small,p{color:#afc6ce}p{line-height:1.55;margin:6px 0 16px}b,output{font-variant-numeric:tabular-nums}
#result{color:#b5ed95;font-size:19px}#grid,#points{display:grid;grid-template-columns:repeat(2,1fr);gap:5px}
#points{grid-template-columns:repeat(4,1fr);margin:12px 0}button,select{background:#1b2b34;color:#e3f0f3;border:1px solid #38515e;border-radius:8px;padding:9px 13px;font:inherit;cursor:pointer}
button:hover,button[aria-current=true]{border-color:#b9fa84;background:#233b36}#points button{text-align:left;line-height:1.5}
#points span{color:#ffcb84;font-size:14px}#points .ok{color:#b5ed95}article{position:relative;overflow:hidden;border-radius:6px;background:black}
video{width:100%;display:block;aspect-ratio:8/5}strong{position:absolute;top:3%;left:2%;padding:5px 8px;background:#0b141ddb;border-radius:3px;color:#99dbf8;font-size:clamp(10px,1.3vw,14px)}
article:nth-child(n+3) strong{color:#adf0bc}i{position:absolute;width:4.5%;aspect-ratio:1;border:2px solid #ffe158;box-shadow:0 0 0 1px #111;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none}
input{accent-color:#b9fa84}#seek{width:100%;display:block;margin:4px 0 12px}#chart{width:100%;height:26px;margin-top:8px}#error{color:#ffcb84}
@media(max-width:750px){body{padding:10px}#points{grid-template-columns:repeat(2,1fr)}button,select{padding:6px 8px}.actions{gap:6px}}
</style>
<header><div><small>SWOOSH &nbsp; / &nbsp; 2+2 &nbsp; / &nbsp; СИМУЛЯЦИЯ</small><h1>PARI · повтор гейма</h1></div><b id="result"></b></header>
<p>Четыре виртуальные камеры под белой лентой. Игроки и мяч восстановлены по одной трансляции. Короткие пропуски внутри траектории заполнены по модели полёта. Все решения предварительные.</p>
<div id="points"></div>
<header><b id="board"></b><small id="phase"></small></header>
<p id="details"></p>
<div id="grid"></div>
<canvas id="chart" width="1600" height="32"></canvas>
<input type="range" id="seek" min="0" step="1" value="0" aria-label="Кадр">
<div class="actions"><button id="play">Пуск</button><button id="back">−1 кадр</button><button id="next">+1 кадр</button>
<select aria-label="Скорость" id="rate"><option value=".25">¼×</option><option value=".5">½×</option><option selected value="1">1×</option></select>
<label><input id="overlay" type="checkbox" checked> Детекции</label><output id="clock"></output></div><p id="error"></p>
<p>Жёлтое кольцо показывает отметку детектора. Верхняя полоска показывает детекции через сетку, нижняя — прямые. Белая риска отмечает обновление табло трансляции. Кнопка розыгрыша открывает первую найденную попытку подачи. Если подача не найдена, показано начало видимого движения. Табло использовано только для разбора готового прогноза.</p>
<script>
const data=/*DATA*/;
const $=id=>document.getElementById(id), max=data.frames.length-1, fps=data.fps, cams=[],buttons=[];
const stamp=s=>[Math.floor(s/3600),Math.floor(s/60)%60,Math.floor(s)%60].map(v=>String(v).padStart(2,'0')).join(':');
$('result').textContent='Верный счёт после '+data.matched+' из '+data.total+' очков';
$('phase').textContent=(data.refined?'С калибровкой':'Исходный прогон')+' · '+(['pari','next','control','game28'].includes(data.clip)?'Гейм для отладки':'Контрольный гейм');
const why={descending_net_reappearance:'снижение у сетки после потери стерео',
  two_low_turns:'два вероятных отскока',side_before_floor:'вероятное касание стенки до пола',
  low_turn_then_deep_descent:'низкий отскок и повторное снижение у задней линии',
  low_net_exit:'низкий подход к сетке с потерей мяча',
  short_stereo_net_drop:'падение у сетки после потери стерео',
  back_glass_before_floor:'возможное попадание в заднее стекло до пола',
  deep_floor_no_return:'глубокий отскок без видимого ответа',
  second_serve_towards_fence:'вероятная ошибка второй подачи у боковой решётки',
  net_approach_and_drop:'падение у сетки',deep_seam_reversal:'разворот у заднего стекла',
  high_lateral_reversal:'резкая смена бокового направления',attack_then_apparent_reset:'атака и смена расстановки',
  unknown_ending:'неизвестная концовка',competing_outcomes:'неоднозначная концовка'};
const level={low:'низкая',medium:'средняя',high:'высокая'};
const board=r=>r.games.some(Boolean)?'гейм '+r.games.join('–'):r.displayPoints.join('–');
$('seek').max=max;
let tick=0,playing=false,anim=null;
for(let j=0;j<4;j++){
 const tile=document.createElement('article'),v=document.createElement('video'),tag=document.createElement('strong'),target=document.createElement('i');
 v.muted=true;v.playsInline=true;v.preload='auto';v.src=data.clip+'/C'+(j+1)+'.mp4';
 v.onerror=()=>{$('error').textContent='Не удалось открыть '+v.src+'. Папка с видео должна лежать рядом с файлом просмотра.'};
 v.onloadedmetadata=()=>{v.currentTime=tick/fps};
 tile.append(v,tag,target);$('grid').appendChild(tile);cams.push({v,tag,target});
}
function paint(n){
 tick=Math.max(0,Math.min(max,n));$('seek').value=tick;
 const current=data.start+tick/fps;
 const last=data.rallies.filter(r=>r.readyAt<=current).at(-1);
 $('board').textContent='Свуш · оценка в гейме '+(last?board(last):'0–0');
 $('details').textContent=last?(last.credited?'Начислено':'Требуется проверка')+' · '+(why[last.reason]||last.reason)+
  (last.confidence?' · уверенность '+level[last.confidence]:''):'Ожидание решения по первому розыгрышу';
 $('clock').textContent=stamp(data.start+tick/fps)+' · '+(tick/fps).toFixed(2)+' с · '+tick+' / '+max;
 cams.forEach(({v,tag,target},j)=>{
  const at=playing?Math.max(0,Math.min(max,Math.floor(v.currentTime*fps))):tick;
  const [u,y,p]=data.frames[at][j];
  tag.textContent='C'+(j+1)+(j<2?' · Сетка':' · Прямо')+($('overlay').checked?' · '+(p?p.toFixed(2):'—'):'');
  target.hidden=!p||!$('overlay').checked;target.style.left=u*100+'%';target.style.top=y*100+'%';
 });
 buttons.forEach(b=>b.el.setAttribute('aria-current',String(tick>=b.lo&&tick<b.hi)));
}
function pause(){playing=false;cancelAnimationFrame(anim);cams.forEach(c=>c.v.pause());$('play').textContent='Пуск'}
function go(n){pause();paint(n);cams.forEach(c=>{if(c.v.readyState)c.v.currentTime=(tick+.05)/fps})}
function step(){
 if(!playing)return;
 const t=cams[0].v.currentTime;
 paint(Math.floor(t*fps));
 if(tick===max||cams[0].v.ended){go(max);return}
 for(const {v} of cams.slice(1))if(!v.seeking&&Math.abs(v.currentTime-t)>2/fps)v.currentTime=t;
 anim=requestAnimationFrame(step);
}
$('play').onclick=async()=>{
 if(playing){go(tick);return}
 if(tick===max)go(0);
 playing=true;$('play').textContent='Пауза';
 try{await Promise.all(cams.map(c=>c.v.play()));if(playing)step()}catch(e){pause();$('error').textContent='Ошибка запуска видео. '+e.message}
};
$('back').onclick=()=>go(tick-1);$('next').onclick=()=>go(tick+1);
$('seek').oninput=e=>go(+e.target.value);$('overlay').onchange=()=>paint(tick);
$('rate').onchange=e=>cams.forEach(c=>c.v.playbackRate=+e.target.value);
let lo=0;const g=$('chart').getContext('2d');
data.frames.forEach((f,i)=>f.forEach((a,j)=>{if(a[2]){g.fillStyle=j<2?'#99dbf8':'#adf0bc';g.fillRect(i*1600/max,j<2?0:18,1,13)}}));
data.scores.forEach((r,i)=>{
 const hi=Math.round((r.scoreUpdate-data.start)*fps);
 g.fillStyle='white';g.fillRect(hi*1600/max,0,2,32);
 let pos=lo;
 for(let k=lo;k<hi-10;k++){
  if(data.frames.slice(k,k+10).filter(f=>f.some(a=>a[2])).length>=6){pos=Math.max(lo,k-15);break}
 }
 const el=document.createElement('button'),title=document.createElement('b'),status=document.createElement('span');
 title.textContent='№ '+(i+1)+' · '+stamp(r.scoreUpdate);
 status.textContent=r.credited?('Свуш '+board(r)+(r.correct?' ✓':' · ошибка')):'Нет начисления';
 if(r.correct)status.className='ok';
 el.append(title,document.createElement('br'),'Эталон '+r.referenceScore,document.createElement('br'),status);
 const play=r.matched?data.rallies[r.candidate-1]:null;
 if(play){
  const first=play.attempts[0]??play.start;
  pos=Math.max(lo,Math.round((first-data.start)*fps)-15);
  if(play.attempts.length>1)title.textContent+=' · 2 подачи';
 }
 el.onclick=()=>go(pos);$('points').appendChild(el);buttons.push({el,lo,hi});lo=hi;
});
go(0);
</script></html>"""


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--clip',default='pari')
    parser.add_argument('--refined',action='store_true')
    print(build(**vars(parser.parse_args())))
