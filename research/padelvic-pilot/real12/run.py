from pathlib import Path
import subprocess as s
root=Path('real12')
s.run(['python',str(root/'merge.py')],check=True)
a=Path('real11/audit.js').read_text().replace("fs.readFileSync('SWOOSH-PadelVic-real-match.html'", "fs.readFileSync('SWOOSH-PadelVic-real-match.html'")
a=a.replace("const packed=[];", "const packed=[]; const players=require('./positions.json');")
a=a.replace("const source=r.id<=2?data:r.id<=20?bulk:full;", "const src=r.id<=2?data:r.id<=20?bulk:full; const source={...src,positions:players};")
a=a.replace("'real11/replay.json'","'real12/replay.json'")
a=a.replace("reference:require('../real10/reference.json')","reference:require('../real10/reference.json'),coverage:require('./coverage.json'),positions:Object.fromEntries(Object.entries(players).map(([k,v])=>[k,v.slice(8)]))")
a=a[:a.index('for(const b of [.12,.22])')]+'''for(const b of [.12,.22]){
 const t=packed.filter(r=>r.modes[b].tested);
 console.log('baseline',b,'tested',t.length,'scored',t.filter(r=>r.modes[b].verdict.decision).map(r=>[r.id,r.modes[b].verdict.decision]));
 console.log('controls', [2,10,12,17,20,54].map(i=>[i,packed[i-1].modes[b].tested,packed[i-1].modes[b].stats]));
}
'''
(root/'audit.js').write_text(a)
s.run(['node',str(root/'audit.js')],check=True)
build=Path('real11/build.py').read_text().replace("root=Path('real11')","root=Path('real11')\nwork=Path('real12')").replace("(root/'replay.json').read_text()", "(work/'replay.json').read_text()")
build=build.replace("(root/'panel.html').read_text()", "(work/'panel.html').read_text()")
build=build.replace("+(root/'panel.js').read_text()", "+(work/'panel.js').read_text()")
build=build.replace("SWOOSH-PadelVic-2plus2.html","SWOOSH-PadelVic-2plus2-player-tracks.html")
(root/'build.py').write_text(build)
s.run(['python',str(root/'build.py')],check=True)
