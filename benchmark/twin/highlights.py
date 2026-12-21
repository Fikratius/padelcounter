"""Post-inference review reel of the endings identified by the experimental scorer."""
import argparse
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .review import NAMES,compose,load_tracks


@lru_cache(maxsize=12)
def font(size,bold=False):
    for name in ('Arial Bold.ttf' if bold else 'Arial.ttf',
                 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    raise RuntimeError('install a font with Cyrillic support, e.g. DejaVu Sans')


def score(row):
    if not row:
        return '0 – 0'
    if any(row['games']):
        return 'ГЕЙМ   '+' – '.join(str(x) for x in row['games'])
    return ' – '.join(row['displayPoints'])


def banner(number,prior,row,t):
    bar=Image.new('RGB',(1280,108),'#0c1820')
    draw=ImageDraw.Draw(bar)
    ready=t>=row['readyAt']
    board=row if ready else prior
    reason={'descending_net_reappearance':'Снижение у сетки',
            'two_low_turns':'Два вероятных отскока',
            'side_before_floor':'Стенка до пола',
            'low_turn_then_deep_descent':'Два снижения без возврата',
            'low_net_exit':'Низкий подход к сетке',
            'short_stereo_net_drop':'Падение у сетки',
            'back_glass_before_floor':'Вероятно, сначала заднее стекло',
            'deep_floor_no_return':'Глубокий отскок без видимого ответа',
            'second_serve_towards_fence':'Вторая подача к решётке',
            'net_approach_and_drop':'Падение у сетки',
            'deep_seam_reversal':'Разворот у заднего стекла',
            'high_lateral_reversal':'Резкая смена направления',
            'attack_then_apparent_reset':'Атака и смена расстановки'}.get(row['reason'],'Проверка эпизода')
    level={'medium':'средняя','low':'низкая','high':'высокая'}.get(row.get('confidence'),'нет оценки')
    accent='#b8f797' if ready and row['credited'] else '#f7d071'
    def label(x,y,s,size=18,c='#b6c8d1',bold=False):
        draw.text((x,y),s,font=font(size,bold),fill=c,anchor='lm')
    label(26,27,'SWOOSH    /    PARI    /    СИМУЛЯЦИЯ  2+2',16,'#92d8ee',True)
    label(26,69,'Розыгрыш '+str(number),30,'white',True)
    label(261,69,f'{int(t//3600)}:{int(t//60)%60:02d}:{t%60:05.2f}',21)
    label(445,27,'ОЦЕНКА ДВИЖКА',16)
    label(445,57,reason if ready else 'Наблюдение за мячом',24,'white',True)
    if ready:
        label(445,87,'Уверенность '+level if row['credited'] else 'Очко не начислено',18,accent)
    elif row['t'] is not None and t>=row['t']:
        label(445,87,'Проверка продолжения игры',18,accent)
    label(977,27,'СЧЁТ В ГЕЙМЕ',16)
    label(977,69,score(board),36,accent if ready else 'white',True)
    return cv2.cvtColor(np.asarray(bar),cv2.COLOR_RGB2BGR)


@lru_cache(maxsize=1)
def labels():
    head=Image.new('RGB',(1920,66),'#0c1820')
    d=ImageDraw.Draw(head)
    d.text((32,33),'PARI PADEL    /    ИСХОДНАЯ ЗАПИСЬ',fill='white',font=font(24,True),anchor='lm')
    d.text((990,33),'SWOOSH    /    ЧЕТЫРЕ ВИРТУАЛЬНЫЕ КАМЕРЫ',fill='#92d8ee',font=font(24,True),anchor='lm')
    mask=Image.new('RGB',(290,128),'#0c1820')
    d=ImageDraw.Draw(mask)
    d.text((24,49),'Табло скрыто',fill='white',font=font(23,True),anchor='lm')
    d.text((24,82),'Звук отключён',fill='#b6c8d1',font=font(19),anchor='lm')
    return tuple(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR) for im in (head,mask))


def compare_stream(source,frames,origin,fps,start):
    """Only for review after scoring. Match the broadcast by absolute PTS."""
    header,mask=labels()
    with av.open(str(source)) as video:
        stream=video.streams.video[0]
        if (stream.codec_context.width,stream.codec_context.height)!=(1920,1080):
            raise ValueError('the PARI mask requires the original 1080p recording')
        stream.codec_context.thread_count=2
        # A seek right on a keyframe can land a few presentation frames
        # late. Decode a short pre-roll so both neighbours are available.
        video.seek(int(max(0.,origin+start/fps-.5)/stream.time_base),stream=stream)
        decoded=video.decode(stream)
        current=next(decoded,None)
        previous=None
        for i,img in frames:
            if (i-start)%(fps//25):
                continue
            t=origin+i/fps
            while current is not None and current.time<t:
                previous,current=current,next(decoded,None)
            sample=min((f for f in (previous,current) if f is not None),
                       key=lambda f:abs(f.time-t),default=None)
            if sample is None or abs(sample.time-t)>.05:
                raise ValueError(f'no broadcast frame near {t:.3f}')
            left=np.full((600,960,3),(32,24,12),np.uint8)
            left[30:570]=cv2.resize(sample.to_ndarray(format='bgr24'),(960,540),interpolation=cv2.INTER_AREA)
            left[30:158,:290]=mask
            right=cv2.resize(img,(960,600),interpolation=cv2.INTER_AREA)
            yield i,np.vstack([header,np.hstack([left,right])])


def make(root,clip='pari',full=False,source_video=None):
    episode=root/clip
    spec=json.loads((episode/'video.json').read_text())
    pred=json.loads((root/(clip+'.refined.pred.json')).read_text())
    tracks=load_tracks(root/(clip+'-tracks.jsonl'),clip,spec)
    inputs=[episode/(name+'.mp4') for name in NAMES]
    fps=spec['fps']
    if fps%25:
        raise ValueError('expected footage at a multiple of 25 Hz')
    cv2.setNumThreads(1)
    target=root/(clip+('-rallies.mp4' if full else '-endings.mp4'))
    if source_video:
        target=target.with_name(target.stem+'-compare.mp4')
        if source_video.resolve()==target.resolve():
            raise ValueError('source and review must be different files')
    n=0
    prior=None
    with TemporaryDirectory(dir=root) as tmp:
        tmp=Path(tmp)/target.name
        with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as out:
            stream=out.add_stream('libx264',rate=25)
            codec=stream.codec_context
            codec.width,codec.height=(1920,828) if source_video else (1280,908)
            codec.thread_count=1
            codec.pix_fmt='yuv420p'
            codec.options={'preset':'veryfast','crf':'18','g':'25'}
            for j,row in enumerate(pred['rallies'],1):
                if row['t'] is None and not full:
                    prior=row
                    continue
                attempts=row.get('serve',{}).get('attempts') or [row]
                begin=attempts[0]['start']-.8 if full else max(row['start'],row['t']-1.6)
                start=max(0,round((begin-pred['start'])*fps))
                end=min(spec['count'],round((row['readyAt']-pred['start']+1.6)*fps))
                print('rally',j,'ticks',start,end,flush=True)
                frames=compose(inputs,spec,tracks,start=start,stop=end)
                if source_video:
                    frames=compare_stream(source_video,frames,pred['start'],fps,start)
                for i,img in frames:
                    if (i-start)%(fps//25):
                        continue
                    bar=banner(j,prior,row,pred['start']+i/fps)
                    if source_video:
                        bar=cv2.resize(bar,(1920,162))
                    frame=av.VideoFrame.from_ndarray(np.vstack([img,bar]),format='bgr24')
                    frame.pts=n
                    frame.time_base=Fraction(1,25)
                    n+=1
                    for packet in stream.encode(frame):
                        out.mux(packet)
                prior=row
            if not n:
                raise ValueError('no endings to review')
            for packet in stream.encode():
                out.mux(packet)
        tmp.replace(target)
    print(target,n,'frames',n/25,'seconds')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--clip',default='pari',choices=['pari','next','control','game28','holdout'])
    parser.add_argument('--full',action='store_true',help='show each rally from before the first detected attempt')
    parser.add_argument('--source-video',type=Path,help='show masked PARI footage alongside the four views')
    make(**vars(parser.parse_args()))
