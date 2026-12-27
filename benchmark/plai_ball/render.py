"""Burn two private masks and a sealed experimental PLAI 219 score into silent MP4.

Requires FFmpeg/FFprobe, libx264, Pillow and DejaVu Sans. Only the locally
recomputed consensus fields and counted camera sides are rendered. The source
is read-only and all generated board images are temporary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from benchmark.plai_blind.verify import _validate
from benchmark.plai_input.intake import private_path
from .scorecard import build

SOURCE = '4c876f5263ac353c921136c7cb80b699bf52a72791cea74e8c4180b5bd041086'
FPS = 15
# Fixed filter text. No input paths, labels, scores or timestamps enter it.
FILTER = ('[in]drawbox=x=0:y=0:w=672:h=304:color=black:t=fill,'
          'drawbox=x=1248:y=0:w=672:h=162:color=black:t=fill,'
          'setpts=PTS-STARTPTS,fps=15,scale=960:540:flags=area,setsar=1,format=yuv420p[base];'
          'movie=boards.ffconcat:f=concat:dec_threads=1,format=yuva420p[board];'
          '[base][board]overlay=0:0:repeatlast=1[out]')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(video, forecast, expected):
    raw = forecast.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('forecast SHA-256 mismatch')
    doc = json.loads(raw)
    _validate(doc, 'prediction')
    if (doc['videoSha256']!=SOURCE or doc.get('method') not in (
            'plai-rally-v1','plai-transfer-v1','plai-partners-v1','plai-position-v1')
            or doc.get('audioUsed') is not False or doc.get('scoreEligible') is not False
            or doc.get('overlayMasked') is not True or doc.get('referenceProvided') is not False
            or doc.get('scoreCertified') is not False or doc.get('manual') is not False
            or doc.get('changeEnds') is not False or doc.get('cuts')!=[]
            or doc.get('mask')!=[0,0,.35,.28] or doc.get('wallMask')!=[.65,0,.35,.15]
            or abs(doc['duration']-2781.503033)>.001 or not 0<len(doc['points'])<=999):
        raise ValueError('requires a double-masked, silent, fixed-end PLAI 219 forecast')
    if doc['method'] in ('plai-partners-v1','plai-position-v1') and doc.get('scenarioOnly') is not True:
        raise ValueError('missing experimental scenario flag')
    if digest(video)!=SOURCE:
        raise ValueError('recording SHA-256 mismatch')
    card = build(doc['points'],doc['rules'],change_ends=False)
    if doc.get('scorecard')!=card:
        raise ValueError('inconsistent scorecard')
    return doc,card


def states(points, card):
    """Episode counts continue even if no common score survives."""
    counts = [0,0,0]
    yield 0.,tuple(counts),dict(sets=[0,0],games=[0,0],points=['0','0'],distinctScores=1)
    for i,p in enumerate(points):
        counts[('near','far',None).index(p['side'])] += 1
        row = card['timeline'][i] if i<len(card['timeline']) else {}
        yield p['t'],tuple(counts),row


def board(counts, total, row, *, scenario=False):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGBA',(960,152))
    draw = ImageDraw.Draw(im)
    dark, panel, rule = '#0B1921','#102630','#27414A'
    white, muted = '#F3F9F9','#B4C6CB'
    lime, blue, gold = '#BCFA72','#81D6FF','#FFD27C'
    def text(x,y,value,size,colour=white,anchor='lm'):
        font = ImageFont.truetype('DejaVuSans-Bold.ttf',size)
        draw.text((x,y),str(value),font=font,anchor=anchor,fill=colour)

    draw.rectangle((0,0,335,151),fill=dark)
    draw.rectangle((0,34,335,122),fill=panel)
    for x in (14,21,28):
        draw.polygon([(x,24),(x+6,10),(x+11,10),(x+5,24)],fill=lime)
    text(47,17,'SWOOSH',17)
    draw.rounded_rectangle((167,6,324,28),radius=6,fill='#3A3226')
    text(246,17,'Гипотеза' if scenario else 'Предварительно',14,gold,'mm')
    text(15,48,'ПАРА',12,muted)
    cols = [(158,'СЕТЫ','sets'),(225,'ГЕЙМЫ','games'),(296,'ОЧКИ','points')]
    for x,label,key in cols:
        text(x,48,label,12,muted,'mm')
    draw.line((14,90,321,90),fill=rule)
    for j,(name,colour) in enumerate((('Ближняя',lime),('Дальняя',blue))):
        y = 74+32*j
        draw.rounded_rectangle((15,y-8,19,y+8),radius=2,fill=colour)
        text(28,y,name,17)
        for x,_,key in cols:
            pair = row.get(key)
            text(x,y,pair[j] if pair else '—',20,white if pair else muted,'mm')
    variants = row.get('distinctScores')
    status = 'Старт с нуля' if not sum(counts) else 'Счёт по оценке модели'
    if variants is None:
        status = 'Подсчёт остановлен' if scenario else 'Счёт не определён'
    elif variants>1:
        status = 'Вариантов счёта  '+str(variants)
    text(15,137,status,13,gold if variants!=1 else muted)
    if variants!=1:
        text(321,137,'Ранний финиш' if scenario and not row else '—  нет согласия',12,muted,'rm')

    draw.rectangle((624,0,959,81),fill=dark)
    draw.rectangle((624,30,959,81),fill=panel)
    text(640,15,'ЭПИЗОДЫ',13)
    text(944,15,f'{sum(counts)} / {total}',15,white,'rm')
    draw.rounded_rectangle((731,13,840,16),radius=2,fill=rule)
    length = int(110*sum(counts)/max(1,total))
    if length:
        draw.rectangle((731,13,730+length,16),fill=lime)
    for x in (736,848):
        draw.line((x,39,x,73),fill=rule)
    for j,(label,colour) in enumerate((('Ближняя',lime),('Дальняя',blue),('Неясно',gold))):
        x = 680+112*j
        text(x,44,label,13,muted,'mm')
        text(x,66,counts[j],21,colour,'mm')
    return im


def panels(work, doc, card):
    # ffconcat uses only generated simple file names and positive durations.
    timeline = ['ffconcat version 1.0']
    prev = 0.
    for i,(t,counts,row) in enumerate(states(doc['points'],card)):
        if i:
            timeline.append(f'duration {t-prev:.6f}')
        filename = f'p{i:04d}.png'
        board(counts,len(doc['points']),row,scenario=doc.get('scenarioOnly',False)).save(work/filename)
        timeline.append('file '+filename)
        prev = t
    (work/'boards.ffconcat').write_text('\n'.join(timeline)+'\n',encoding='ascii')


def command(video):
    return ['ffmpeg','-nostdin','-hide_banner','-v','error','-xerror','-n','-threads','2',
            '-protocol_whitelist','file','-f','mov','-noautorotate','-i',str(video),
            '-map','0:v:0','-an','-sn','-dn','-map_metadata','-1','-map_chapters','-1',
            '-filter_threads','1','-vf',FILTER,'-c:v','libx264','-threads','4',
            '-preset','veryfast','-crf','25','-maxrate','438k','-bufsize','1752k',
            '-pix_fmt','yuv420p','-movflags','+faststart','replay.mp4']


def check_output(path,duration):
    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json',
        '-show_entries','stream=codec_name,codec_type,width,height,duration,nb_frames,avg_frame_rate',
        str(path)]))
    streams = info['streams']
    if (len(streams)!=1 or streams[0]['codec_name']!='h264' or streams[0]['codec_type']!='video'
            or (streams[0]['width'],streams[0]['height'])!=(960,540)
            or streams[0]['avg_frame_rate']!='15/1'
            or abs(float(streams[0]['duration'])-duration)>.15
            or abs(int(streams[0]['nb_frames'])-duration*FPS)>2):
        raise ValueError('incomplete silent render')
    return streams[0]


def render(video,forecast,expected,out):
    if Path(out).is_symlink():
        raise ValueError('new MP4 output required')
    video,forecast,out = map(private_path,(video,forecast,out))
    if out.exists() or out.suffix.lower()!='.mp4':
        raise ValueError('new MP4 output required')
    doc,card = verify(video,forecast,expected)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        panels(work,doc,card)
        subprocess.run(command(video.resolve()),cwd=work,check=True)
        result = work/'replay.mp4'
        info = check_output(result,doc['duration'])
        if digest(video)!=SOURCE or digest(forecast)!=expected:
            raise ValueError('inputs changed during render')
        result.chmod(0o600)
        os.link(result,out)
    return dict(**info,bytes=out.stat().st_size,episodes=len(doc['points']),scoreCertified=False)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video',type=Path)
    cli.add_argument('forecast',type=Path)
    cli.add_argument('--sha256',required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    print(json.dumps(render(args.video,args.forecast,args.sha256,args.out)))
