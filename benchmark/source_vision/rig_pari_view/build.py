"""Build a read-only local replay after scoring and checking the masked PARI clip."""
from pathlib import Path
import json
import hashlib
import sys

base = Path(__file__).resolve().parent


def build(root):
    pred_bytes = (root / 'primary.pred.json').read_bytes()
    pred = json.loads(pred_bytes)
    check = json.loads((root / 'primary.check.json').read_bytes())
    if hashlib.sha256(pred_bytes).hexdigest() != check['predictionSha256']:
        raise ValueError('check and prediction differ, rerun check_rig_pari.py')
    if not (check['success'] and check['engineJournalMatches'] and pred['complete']
            and not pred['physicalCapture'] and not pred['scoreEligible']
            and pred['nearTeam'] == 0 and check['clip'] == 'primary'):
        raise ValueError('this view requires a matched estimated PARI primary game')
    view = json.loads((root / 'primary.view.json').read_bytes())
    cams = sorted(view['cameras'], key=lambda c: (not c['mesh'], c['o'][1]))
    if ([c['mesh'] for c in cams] != [True, True, False, False]
            or pred['mountSide'] != view['opt']['mountSide']):
        raise ValueError('mismatched rig')
    rows = []
    for t, xyz, feet, obs in view['rows']:
        if not (pred['start'] <= t < pred['end'] and (not rows or t > rows[-1][0])):
            raise ValueError('invalid timestamps')
        marks = []
        for c in cams:
            d = obs[c['id']]
            marks.append([d['reason'], d['u'], d['v']] if d['reason']=='visible' else [d['reason']])
        rows.append([t, xyz, feet or [], marks])
    if len(pred['rallies']) != len(check['rows']):
        raise ValueError('rally count mismatch')
    for p in pred['rallies']:
        for obs in p['evidence']['rayIds'] + p['serve']['rayIds']:
            tick, cam, _ = obs.split('/')
            if view['rows'][int(tick)][3][cam]['reason'] != 'visible':
                raise ValueError('missing ray in this view')
    if not (root / 'primary.mp4').is_file():
        raise ValueError('missing masked companion clip primary.mp4')
    # Optional post-inference evidence. Use the actual frame time, not
    # the operator's update time, to label each scoreboard crop.
    snaps = sorted((float(p.stem.split('-')[1]), p.name) for p in root.glob('table-*.png'))
    data = dict(rows=rows, cameras=cams, opt=view['opt'], pred=pred, check=check, snaps=snaps)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<',r'\u003c')
    shared = (base.parent / 'rig_view/player.tpl').read_text(encoding='utf-8')
    # Reuse the original rig's canvas renderer, excluding its own player and timebase.
    canvas = shared[shared.index('const fx='):shared.index('function plan(')]
    template = (base / 'game.tpl').read_text(encoding='utf-8')
    html = template.replace('/*RENDERER*/', canvas).replace('/*DATA*/', payload)
    (root / 'game.html').write_text(html, encoding='utf-8')
    print(root / 'game.html', len(rows), 'frames', len(pred['rallies']), 'points')


if __name__ == '__main__':
    build(Path(sys.argv[1]))
