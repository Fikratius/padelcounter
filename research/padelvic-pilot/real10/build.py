from pathlib import Path
import json,re
root=Path('.')
src=(root/'SWOOSH-PadelVic-v9.html').read_text()
fn=(root/'real10/native.js').read_text()
i=src.index('function refereeObservationOnly(frames,cameras,context={}){')
src=src[:i]+fn+'\n'+src[i:]
src=src.replace(' const r=reconstruction(frames,cameras);\n const fps=', ''' const r=context.nativeTrack??reconstruction(frames,cameras);
 const fps=''',1)
src=src.replace('const glassResult=classifyRearGlassV9({event:e,rebuilt:r,events,turnPoints,frames,cameras,gapLimit});','const glassResult=context.nativeTrack?nativeGlass10(r,e,turnPoints,events,gapLimit):classifyRearGlassV9({event:e,rebuilt:r,events,turnPoints,frames,cameras,gapLimit});',1)
src=src.replace('const netCheck=netEndFromObservations(frames,cameras,r);','const netCheck=context.nativeTrack?nativeNet10(r):netEndFromObservations(frames,cameras,r);',1)
src=src.replace('К проверке: SWOOSH v9 · подача и стекло ↓','К проверке: SWOOSH v9 · подача и стекло ↓')
anchor='<main>'
src=src.replace(anchor,anchor+'<p><a href="#real10">Реальный матч Panasonic + GoPro · результаты ↓</a></p>',1)
if (root/'real10/panel.html').is_file():
 src=src.replace('<title>SWOOSH v9 · SWOOSH // Виртуальный корт</title>','<title>SWOOSH · Реальный матч PadelVic</title>',1)
 native=(root/'real10/panel.html').read_text()
 i=src.index('<main>')+len('<main>')
 j=src.index('<p><a href="#swoosh9">',i)
 src=src[:i]+native+'\n<details class="panel"><summary>Предыдущий стенд и синтетические сценарии</summary>'+src[j:]
 src=src.replace('</main><script>','</details></main><script>',1)
 cal=json.loads((root/'calibration.json').read_text())
 e={'calibration':cal,'replay':json.loads((root/'real10/results.json').read_text()),'reference':json.loads((root/'real10/reference.json').read_text())}
 extra=root/'real10/extra-tracks.json'
 if len(e['replay'])>20 and extra.is_file():e['extraTracks']=json.loads(extra.read_text())
 src=src.replace('</body></html>','<script type="application/json" id="real10Data">'+json.dumps(e,ensure_ascii=False,separators=(',',':'))+'</script><script>'+(root/'real10/panel.js').read_text()+'</script></body></html>',1)
(root/'SWOOSH-PadelVic-real-match.html').write_text(src)
