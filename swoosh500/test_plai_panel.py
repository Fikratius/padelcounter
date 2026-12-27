"""Local checks of the trial panel, without media, a server, or a live match."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .plai_display import Display
from .plai_panel import main, render


def publication(display, t, side):
    return dict(published=round(t, 4), endEstimate=t-2, score=display.push(t, side))


def data(page):
    return json.loads(re.search(r'<script type="application/json" id="data">(.+?)</script>', page)[1])


class PanelTests(unittest.TestCase):
    def test_cli_embeds_only_public_display_fields(self):
        event = publication(Display(), 1/3, 'near')
        attack = '</script><script>document.body.remove()</script>'
        event['private'] = event['score']['extra'] = attack
        event['nearScore'] = 0.89213
        with tempfile.TemporaryDirectory() as root:
            log = Path(root)/'private.jsonl'
            target = Path(root)/'public.html'
            log.write_text(json.dumps(event) + '\n', encoding='utf-8')
            with patch.object(sys, 'argv', ['plai_panel', str(log), str(target)]):
                main()
            page = target.read_text(encoding='utf-8')
        self.assertNotIn(attack, page)
        self.assertNotIn('nearScore', page)
        self.assertNotIn('endEstimate', page)
        self.assertNotIn('innerHTML', page)
        self.assertIn("default-src 'none'", page)
        self.assertNotRegex(page, r'(?i)<(?:video|audio|iframe|link)\b|\bsrc=')
        self.assertEqual(data(page)['events'][0]['published'], .3333)
        self.assertEqual(data(page)['events'][0]['points'], ['15', '0'])
        self.assertFalse(data(page)['initial']['scoreCertified'])

    def test_reject_injection_order_errors_and_false_certification(self):
        event = publication(Display(), 42.25, 'far')
        for key, value in (('points', ['0', '</script>']), ('scoreCertified', True),
                           ('estimated', False), ('t', 41.0), ('nearTeam', True),
                           ('setScores', [[1, '2']]), ('status', 'custom')):
            bad = dict(event, score={**event['score'], key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'line 1'):
                render([json.dumps(bad)])
        for bad in (event, publication(Display(), 31, 'far'), dict(event, published=float('nan'))):
            with self.assertRaisesRegex(ValueError, 'line 2'):
                render([json.dumps(event), json.dumps(bad)])
        self.assertEqual(data(render([]))['events'], [])
        self.assertEqual(data(render([json.dumps(event)], 60))['duration'], 60)
        with self.assertRaises(ValueError):
            render([json.dumps(event)], 41)

    @unittest.skipUnless(shutil.which('node'), 'needs Node for playback')
    def test_timeline_uses_publication_clock_and_handles_side_changes_and_finish(self):
        display = Display(sets_to_win=1, change_ends=True)
        events = []
        for t in range(10, 260, 10):
            side = 'near' if display.snapshot()['nearTeam'] == 0 else 'far'
            events.append(json.dumps(publication(display, t, side)))
        page = render(events)
        logic = page.split('<script>')[1].split('</script>')[0]
        # Run the exported script with a tiny DOM and controlled animation clock.
        setup = r"""
const assert = require('node:assert/strict');
const nodes = new Map();
function node(key){
  if(!nodes.has(key)) nodes.set(key, {dataset:{}, classList:{toggle(){}}, setAttribute(){},
    querySelector:sel => node(key+sel)});
  return nodes.get(key);
}
const document = {getElementById:node};
const performance = {now:()=>0};
let tick;
function requestAnimationFrame(f){ tick = f; }
function cancelAnimationFrame(){ tick = null; }
node('speed').value = '10';
"""
        checks = r"""
assert.equal(node('near.points').textContent,'0');
const seekTo = seconds => node('seek').oninput({target:{value:seconds * 10000}});
seekTo(9.9999);
assert.equal(node('near.points').textContent,'0');
node('next').onclick();
assert.equal(node('near.points').textContent,'15');
node('prev').onclick();
assert.equal(node('near.points').textContent,'0');
node('play').onclick();
tick(1000);
assert.equal(node('near.points').textContent,'15');
node('play').onclick();
assert.equal(tick,null);
seekTo(40);
assert.equal(node('near.team').textContent,'Пара Б');
assert.equal(node('far.games').textContent,'1');
seekTo(240);
assert.match(node('state').textContent,/завершила/);
assert.match(node('event').textContent,/победила пара А/);
assert.match(node('sets').textContent,/6 : 0/);
node('next').onclick();
assert.match(node('state').textContent,/Противоречие/);
assert.equal(node('next').disabled,true);
node('prev').onclick();
assert.match(node('state').textContent,/завершила/);
seekTo(0);
assert.equal(node('near.team').textContent,'Пара А');
assert.equal(node('sets').textContent,'—');
"""
        init = "node('data').textContent = " + json.dumps(json.dumps(data(page))) + ";\n"
        subprocess.run(['node'], input=setup + init + logic + checks, text=True, check=True)
