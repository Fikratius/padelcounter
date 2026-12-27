"""Offline PARI scene reconstruction from masked visual candidates (no ledger)."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess
import numpy as np
from benchmark.source_vision.plai_visual import require_court_mask
from .serve_fit import fit_serve, project, _planes, _CENTER
from .physics import R

SOURCE = Path(__file__).resolve().parents[1] / 'source_vision'


def extract_tracks(path):
    script = """
    const data=JSON.parse(require('node:fs').readFileSync(process.argv[1]));
    const {trackPixels}=require('../../engine/vision/end-court');
    process.stdout.write(JSON.stringify(trackPixels(data.rows).map(
        tr=>tr.map(p=>[p.t,p.x,p.y,p.cb,p.contrast]))));
    """
    return json.loads(subprocess.check_output(['node', '-e', script, str(path.resolve())], cwd=SOURCE))


def formation(people, t, far=False):
    """Use a stable forward partner and deep receivers, tolerating a cropped server."""
    servers = []
    ready = 0
    for a, feet in people:
        if not t-1.6 <= a <= t+.15:
            continue
        # Measure depth from the serving baseline, then return world XY.
        local = [(x, y if far else 20-y) for x,y in feet]
        own = [(x,y) for x,y in local if y < 10]
        if (any(y > 5 for x, y in own) and
                sum(y > 15.2 for x, y in local) == 2):
            ready += 1
            servers.extend((abs(t-a), f) for f in own if f[1] < 3.2)
    if ready >= 2 and servers and min(servers)[0] < .6:
        x,y = min(servers)[1]
        return (x,20-y if far else y)


def candidates(raw):
    """Use the native far crop too. Tiny balls lose their chroma in YUV420."""
    require_court_mask(raw)
    if raw['schema'] != 'court-pixels-v1' or raw['featureWidth'] != 960:
        raise ValueError('expected masked PARI features')
    frames = {}
    for (t, _, _, cs), (tr, rear) in zip(raw['rows'], raw['rear'], strict=True):
        if t != tr:
            raise ValueError('unsynchronised pixels')
        dots = [[x, y] for x, y, area, cb, contrast, *_ in cs
                if cb <= 133 and contrast >= 33 and area <= 52 and y < 175]
        dots += [[x/2, y/2] for x, y, contrast, area in rear if contrast >= 36 and area <= 85]
        frames[t] = np.asarray(dots, dtype=float).reshape(-1, 2)
    return frames


def extend(seed, frames, times):
    """Continue a departing track by image velocity, including dim far-side pixels."""
    rows = list(seed)
    for t in times[bisect_right(times, seed[-1][0]):]:
        a, b = rows[-3], rows[-1]
        dt = t-b[0]
        if dt > .105 or t-rows[0][0] > 1.4 or b[2] > 173:
            break
        if not len(frames[t]):
            continue
        velocity = (np.array(b[1:])-a[1:]) / (b[0]-a[0])
        # A single displaced centroid on the white tape must not set the
        # outgoing bearing. Estimate velocity over two steps and damp it
        # for the decreasing scale as the ball moves away from the camera.
        predicted = b[1:] + velocity * dt * .84
        error = np.linalg.norm(frames[t] - predicted, axis=1)
        j = error.argmin()
        if error[j] < 3.5 + 32*dt + .25*np.linalg.norm(velocity)*dt:
            rows.append([t, *frames[t][j]])
    return rows


def far_paths(tracks, people, frames):
    """Track backwards from the receiver's view to the smaller far ball.

    The point of greatest colour reliability is often AFTER the net. Use
    the expanding lower arc as a seed, and follow image motion backwards
    into the native far crop. Do not copy the near camera projection.
    """
    times = sorted(frames, reverse=True)
    for tr in tracks:
        # Find a sustained descent, ignoring any spliced head (e.g. shirt).
        for i in range(len(tr)-4):
            anchor = tr[i]
            if not 105 <= anchor[2] <= 146:
                continue
            sub = [anchor[:3]]
            for q in tr[i+1:]:
                t,x,y = sub[-1]
                if q[0]-t>.105 or q[2]-y<2 or q[2]>400:
                    break
                sub.append(q[:3])
            if len(sub)<5 or sub[-1][2]-anchor[2]<55:
                continue
            foot = formation(people, anchor[0]-.55, far=True)
            if foot is None:
                continue
            history = sub[:4][::-1]
            for t in times:
                if t>=anchor[0]:
                    continue
                a,b = history[-3],history[-1]
                dt = b[0]-t
                if dt>.105 or anchor[0]-t>.86 or b[2]<40:
                    break
                if not len(frames[t]):
                    continue
                velocity = (np.array(b[1:])-a[1:])/(a[0]-b[0])
                # The backward vertical rate drops rapidly near the apex.
                uv = b[1:] + velocity*dt*.75
                err = np.linalg.norm(frames[t]-uv,axis=1)
                k = err.argmin()
                if err[k] < 2.8+30*dt+.15*np.linalg.norm(velocity)*dt:
                    history.append([t,*frames[t][k]])
            path = history[4:][::-1]+sub
            if len(history)>=9:
                yield path, len(history)-4, foot
            break


def far_flights(tracks, people, frames):
    for path, anchor, foot in far_paths(tracks,people,frames):
        # Trim occlusion clutter at the racket and truncate at the end of
        # supported free flight. Require measurements in both halves.
        valid = []
        for i in range(0,anchor-4):
            if path[i][2]>92:
                continue
            for j in range(len(path),anchor+3,-1):
                fit = fit_serve(path[i:j],foot)
                if fit and fit.crossing_t is not None and fit.crossing_t-fit.start>=.16:
                    valid.append((fit,path[i:j]))
        if valid:
            fit,pixels = max(valid,key=lambda a:a[0].inliers*(.5+a[0].confidence))
            yield fit,pixels,foot


def flights(tracks, people, frames):
    times = sorted(frames)
    for tr in tracks:
        if (len(tr) < 6 or tr[0][2] < 190 or tr[0][2]-min(p[2] for p in tr) < 85
                or min(p[2] for p in tr) > 160):
            continue
        foot = formation(people, tr[0][0])
        if foot is None:
            continue
        # The last coloured pixel may belong to a racket or a player. Branch
        # before chroma vanishes, and let the reprojection error select the fit.
        points = [p[:3] for p in tr]
        k = next((i+1 for i, p in enumerate(points) if p[2] <= 142), len(points))
        paths = [points, extend(points[:max(k, 6)], frames, times)]
        valid = []
        for path in paths:
            for i in range(3):
                for j in range(len(path), i+5, -1):
                    fit = fit_serve(path[i:j], foot)
                    if fit:
                        valid.append((fit, path[i:j]))
        if valid:
            fit, pixels = max(valid, key=lambda a: a[0].inliers * (.5+a[0].confidence))
            yield fit, pixels, foot


def net_fall(fit, frames, times):
    """Localise a visible downward turn near the tape, stopping at the first floor minimum."""
    last = fit.sample([fit.end])[0]
    if fit.crossing_t is not None or not (9.1 <= last[1] < 10 and .45 < last[2] < 1.2):
        return []
    uv = project(last)
    span = []
    for t in times[bisect_right(times, fit.end):]:
        if t-fit.end > .44 or t-(span[-1][0] if span else fit.end) > .073:
            break
        if not len(frames[t]):
            continue
        dist = np.linalg.norm(frames[t]-uv, axis=1)
        if min(dist) > 8:
            continue
        nxt = frames[t][dist.argmin()]
        if nxt[1] < uv[1]-.5:
            break
        uv = nxt
        span.append((t, uv))
    if len(span)<6 or not 141 <= uv[1] <= 150:
        return []
    # The depth after hitting the mesh is poorly constrained. Use the
    # serving face of the net as an approximate plane for the short drop.
    planes = _planes(np.array([p for t, p in span]))
    rays = np.cross(planes[:, 0], planes[:, 1])
    xyz = _CENTER + rays*((10-R-_CENTER[1])/rays[:, 1:2])
    if abs(xyz[-1, 2]-R)>.15 or xyz[0, 2]-xyz[-1, 2]<.55 or np.any(abs(xyz[:, 0]-5)>5-R):
        return []
    xyz[:, 2] = np.maximum(R, xyz[:, 2])
    return [(t, p.tolist()) for (t,_),p in zip(span,xyz)]


def recover(scene, raw, people, tracks, returns=False):
    frames = candidates(raw)
    fixes = sorted([*flights(tracks, people, frames),*far_flights(tracks,people,frames)],
                   key=lambda row:row[0].start)
    falls = [net_fall(fit, frames, sorted(frames)) for fit, _, _ in fixes]
    protected = [(fit.start, fall[-1][0] if fall else fit.end)
                 for (fit, _, _), fall in zip(fixes, falls)]
    diagnostics = {'flights': [], 'source': 'masked-pixels', 'physicalCapture': False}
    if returns:
        from .return_fit import refine
        from .rear_gap import refine as fit_gaps
        from .far_rebound import rebounds
        scene, diagnostics['returns'] = refine(scene, tracks, people, raw=raw, protected=protected)
        occupied = protected + [(r['start'],r['end']) for r in diagnostics['returns']]
        scene, diagnostics['gaps'] = fit_gaps(scene, tracks, occupied)
        occupied.extend((r['start'],r['end']) for r in diagnostics['gaps'])
        index = {t: i for i,(t,_) in enumerate(scene['positions'])}
        for ts,xyz in rebounds(tracks,frames,extend):
            if any(ts[0]<=b and ts[-1]>=a for a,b in occupied):
                continue
            for t,p in zip(ts,xyz):
                scene['positions'][index[t]][1] = p.tolist()
            occupied.append((ts[0],ts[-1]))
            diagnostics['returns'].append(dict(kind='far_glass_arc',start=ts[0],
                                                end=ts[-1],count=len(ts)))
    rows = [[t, p] for t, p in scene['positions']]
    if list(frames) != [t for t, _ in rows]:
        raise ValueError('incompatible scene clock')
    by_time = dict(zip(frames, rows))
    for (fit, pixels, foot), fall in zip(fixes, falls):
        samples = [r for r in rows if fit.start <= r[0] <= fit.end]
        for row, xyz in zip(samples, fit.sample([t for t, p in samples])):
            row[1] = xyz
        for t, xyz in fall:
            by_time[t][1] = xyz
        # Do not let the 50 Hz interpolator join a stray earlier track to
        # an occluded strike across a physically impossible one-frame jump.
        for edge, step in ((fit.start, -1), (fall[-1][0] if fall else fit.end, 1)):
            i = bisect_right(list(frames), edge)-1
            if 0 <= i+step < len(rows):
                t, p = rows[i+step]
                if p is not None and np.linalg.norm(np.subtract(p, rows[i][1])) > 45*abs(t-edge):
                    rows[i+step][1] = None
        diagnostics['flights'].append(dict(**fit.as_dict(), foot=foot, pixels=pixels, net_drop=fall,
                                           direction='far_to_near' if foot[1]>10 else 'near_to_far',
                                           last=samples[-1][1], samples=len(samples)))
    return {**scene, 'positions': rows}, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw', 'scene', 'people', 'output', 'diagnostics'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--returns', action='store_true')
    args = parser.parse_args()
    tracks = extract_tracks(args.raw)
    scene, report = recover(*(json.loads(p.read_text()) for p in (args.scene, args.raw, args.people)),
                            tracks, args.returns)
    args.output.write_text(json.dumps(scene, separators=(',', ':'), allow_nan=False)+'\n')
    args.diagnostics.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for f in report['flights']:
        print(f['start'], f['end'], f['inliers'], round(f['rmse'], 2),
              np.round(f['last'], 2), 'net', f['crossing_t'], 'bounce', f['bounce_t'])


if __name__ == '__main__':
    main()
