"""Synthetic offline checks. No browser, sports footage, network or saved media."""
import hashlib
import json
import re
import shutil
import subprocess
import unittest

from .scorecard import build
from .view import render


def demo(sides=('near', None, 'far')):
    rules = dict(format='golden', setsToWin=2)
    points = [dict(t=i+1, side=s, reason='weak_vote') for i, s in enumerate(sides)]
    return dict(videoSha256=hashlib.sha256(b'local test').hexdigest(), duration=4,
                points=points, rules=rules, scorecard=build(points, rules))


class Viewer(unittest.TestCase):
    def test_private_fields_and_injection(self):
        doc = demo()
        evil = '</script><img src=x onerror=alert(1)>'
        doc.update(file='/private/owner/path', comment=evil)
        doc['points'][1].update(reason=evil, other='/secret')
        page = render(doc)
        for forbidden in (evil, '/private/owner', '/secret', '<video', 'http://', 'https://',
                          'innerHTML', 'fetch(', 'XMLHttpRequest'):
            self.assertNotIn(forbidden, page)
        self.assertIn("connect-src 'none'", page)
        data = json.loads(re.search('application/json">(.*?)</script>', page)[1])
        self.assertEqual(data['card']['uniquePrefix'], 1)
        self.assertIn('Исход не определён', data['events'][1])
        self.assertIn('нет', render(demo(())))

    def test_fixed_ends_are_explicit(self):
        doc = demo(('near',) * 4)
        doc['changeEnds'] = False
        with self.assertRaises(ValueError):
            render(doc)
        doc['scorecard'] = build(doc['points'], doc['rules'], change_ends=False)
        page = render(doc)
        data = json.loads(re.search('application/json">(.*?)</script>', page)[1])
        self.assertFalse(data['card']['assumptions']['changeEnds'])
        self.assertEqual(data['card']['end']['nearTeam'], 0)
        self.assertIn('остаются на своих сторонах', page)

    def test_compare_on_one_video_only(self):
        src=demo()
        alt=demo(('far',)*3)
        alt.update(method='plai-position-v1',scenarioOnly=True)
        page=render(src,comparisons=[alt],previews=['a'*64])
        data=json.loads(re.search('application/json">(.*?)</script>',page)[1])
        self.assertTrue(data['alternatives'][0]['scenario'])
        self.assertEqual(data['alternatives'][0]['events'][0][1],'far')
        for update in [dict(duration=6),dict(videoSha256='b'*64)]:
            with self.assertRaises(ValueError):
                render(src,comparisons=[dict(alt,**update)])
        with self.assertRaises(ValueError):
            render(src,previews=['</script>'])

    def test_reject_mismatch(self):
        for change in (dict(duration=2), dict(duration=float('inf')), dict(videoSha256='evil'),
                       dict(scorecard={}), dict(cuts=[2])):
            with self.assertRaises(ValueError):
                render(dict(demo(), **change))

    @unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
    def test_navigation_hash_muting_and_masks(self):
        page = render(demo(),comparisons=[demo(('far',)*3)])
        data = re.search('application/json">(.*?)</script>', page)[1]
        script = page.split('<script>')[1].split('</script>')[0]
        harness = r"""
const assert=require('node:assert/strict');
const objects={},blits=[],videoLog=[];
globalThis.window={addEventListener(){}};
globalThis.crypto=require('node:crypto').webcrypto;
globalThis.URL={createObjectURL(){videoLog.push(1);return 'blob:private'}, revokeObjectURL(){}};
globalThis.cancelAnimationFrame=()=>{};
function node(id){
  return {id,style:{},children:[],classList:{add(){}},getBoundingClientRect(){return {top:0,bottom:0}},
    append(child){assert.notEqual(child.id,'video');this.children.push(child);objects[child.id]=child},
    getContext(){return {fillRect(){},drawImage(v,...args){blits.push(args)}}},
    removeAttribute(){},setAttribute(){},pause(){},load(){},replaceChildren(){this.children=[]}};
}
globalThis.document={createElement:node,getElementById:k=>objects[k]??=node(k)};
document.getElementById('data').textContent=JSON.stringify(__JSON__);
"""
        assertions = r"""
(async()=>{
  assert.match(el('ends').textContent,/меняются сторонами/);
  assert.equal(selected,-1);
  el('next').onclick();assert.equal(selected,0);
  buttons[1].onclick();assert.equal(selected,1);
  assert.match(el('decision').textContent,/вариантов/);
  el('unclear').checked=true;listRows();assert(buttons[0].hidden&&!buttons[1].hidden);
  async function pick(text){
    await el('local').onchange({target:{files:[{arrayBuffer:async()=>Buffer.from(text)}]}});
  }
  await pick('wrong'); assert.equal(videoLog.length,0);assert.equal(ready,false);
  await pick('local test');assert.equal(videoLog.length,1);
  Object.assign(video,{currentSrc:video.src,duration:4,readyState:2,videoWidth:1920,videoHeight:1080});
  video.onloadedmetadata();assert(ready&&video.muted&&video.defaultMuted&&!video.controls);
  video.muted=false;video.volume=1;video.onvolumechange();assert(video.muted&&video.volume===0);
  paint();assert.equal(blits.length,3);
  for(const [x,y,w,h] of blits){
    assert(w>0&&h>0&&x+w<=1920&&y+h<=1080);
    assert(x>=1920*.35||y>=1080*.28);
    assert(x+w<=1920*.65||y>=1080*.15);
  }
  assert.equal(video.currentTime,2);
  tabs[1].onclick();assert.equal(position,2);assert.equal(selected,1);assert.equal(buttons.length,3);
  assert.equal(events[1][1],'far');assert.equal(el('unclear').checked,false);
  tabs[0].onclick();assert.equal(events[1][1],null);assert.equal(video.currentTime,2);
})().catch(e=>{console.error(e);process.exitCode=1});
"""
        result = subprocess.run(['node'], input=harness.replace('__JSON__', data)+script+assertions,
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
