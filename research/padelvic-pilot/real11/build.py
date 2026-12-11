from pathlib import Path
src=Path('SWOOSH-PadelVic-real-match.html').read_text()
root=Path('real11')
src=src.replace('<title>SWOOSH · Реальный матч PadelVic</title>','<title>SWOOSH 2+2 · Реальный матч PadelVic</title>',1)
src=src.replace('<main>','<main>'+(root/'panel.html').read_text()+'<details class="panel"><summary>Исходные видео и диагностика Panasonic + GoPro (не счёт SWOOSH)</summary>',1)
src=src.replace('<details class="panel"><summary>Предыдущий стенд и синтетические сценарии','</details><details class="panel"><summary>Предыдущий стенд и синтетические сценарии',1)
src=src.replace('context.nativeTrack??reconstruction(frames,cameras)','context.pairStereo11??context.nativeTrack??reconstruction(frames,cameras)',1)
src=src.replace('</body></html>', '<script type="application/json" id="sw11Data">'+(root/'replay.json').read_text()+'</script><script>'+(root/'core.js').read_text()+(root/'panel.js').read_text()+'</script></body></html>',1)
Path('SWOOSH-PadelVic-2plus2.html').write_text(src)
