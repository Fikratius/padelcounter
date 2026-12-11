import json,re
from pathlib import Path
src=Path('../swoosh-real-match/SWOOSH-real-referee-v6.html').read_text()
D=json.load(open('track1.json'));audit=json.load(open('replay.json'))
# Retain tested/reviewed V6 as it was, with a separate PadelVic review panel.
D['rallies']=D['rallies'][:20]
D['audit']=audit
bulk=Path('bulk/replay.json')
if bulk.is_file():
 B=json.load(open('bulk/track.json')); pre=json.loads(bulk.read_text())
 D['audit']+=pre
 D['tracks']+=[r for r in B['tracks'] if r['frame']>=D['rallies'][2]['startframe']]
 D['bulk']={'video_sample_hz':25,'offset_frames_at_25':B['offset_frames'], 'ranges_with_scores_not_validation':True,
            'note':'These are exploratory runs using sparse unverified candidates; without player positions the noPlayer mode is geometry only.'}

D['manualReview']={2:{'winner':'дальняя пара (красный/оранжевый)','reason':'мяч после удара ближнего игрока попадает в сетку и остаётся на его стороне','anchorSeconds':[36.40,37.13],'method':'отдельный визуальный просмотр кадров Panasonic и GoPro; в судью эта метка не подаётся'}}
D['sparseVisualChecks']=[651,655,661,667,673,1265,1267,1270,1275,1451,1487,1578,1829,1841,1842,1845,1848,1850]
D['status']='pilot; tracks are noisy candidate estimates; one manual review, no official scoring log'
D['source']='https://github.com/UPC-ViRVIG/PadelVic'
src=src.replace('</main><script>',Path('panel.html').read_text()+'</main><script>',1)
src=src.replace('<main>', '<main><p><a href="#padelvic">К новому тесту: PadelVic · 3D по двум реальным видео ↓</a></p>',1)
src=src.replace('</body></html>','<script type="application/json" id="pvData">'+json.dumps(D,separators=(',',':'),ensure_ascii=False)+'</script><script>'+Path('panel.js').read_text()+'</script></body></html>',1)
Path('SWOOSH-PadelVic-v7.html').write_text(src)
