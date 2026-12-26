"""One bounded, reproducible Kaggle step for archived PLAI. Submission requires explicit authorization."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from benchmark.source_vision.plai_visual import metadata as visual_metadata, require_visual
from .plai_modal_check import _trainer, TRAINER

ROOT = Path(__file__).resolve().parents[1]
OWNER = 'filippgezalov'
VK = '-227334855_'
KNOWN = {'456242152': '0b538471853d0deb6719af6bcadceb0dab3d3cfb4ff6c26aeb32114b69e6c401'}
SCHEMA = 'swoosh-plai-step-v1'
STEP = 60
METRICS = ('n', 'tp', 'fp', 'fn', 'tn')
INPUTS = ('swoosh-plai-ten-v3', 'swoosh-plai-twin-six', 'swoosh-plai-pose')


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def one(paths):
    found = list(paths)
    check(len(found) == 1 and found[0].is_file(), 'expected exactly one matching input')
    return found[0]


def preview_metadata():
    """Read the standalone trainer's split and pins without executing ML imports.

    Modal ships resume.py on its own. Keep it the single source of truth, and
    reject any nonliteral or missing pin rather than guessing a fallback.
    """
    import ast
    from types import SimpleNamespace

    fields = {'PREFIX', 'EVAL_SHA', 'V3_SHA'}
    values = {}
    for node in ast.parse((ROOT/TRAINER).read_bytes()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            key = getattr(node.targets[0], 'id', None)
            if key in fields:
                check(key not in values, 'duplicate trainer metadata')
                values[key] = ast.literal_eval(node.value)
    check(values.keys() == fields, 'missing trainer metadata')
    pins = SimpleNamespace(**values)
    check(sha(pins.V3_SHA) and isinstance(pins.PREFIX, dict) and pins.PREFIX
          and isinstance(pins.EVAL_SHA, dict) and len(pins.EVAL_SHA) == 2
          and pins.PREFIX.keys().isdisjoint(pins.EVAL_SHA)
          and all(sha(v) for v in pins.EVAL_SHA.values())
          and all(type(s) is int and s > 0 and s % STEP == 0 for s in pins.PREFIX.values()),
          'invalid trainer metadata')
    return pins


def check_metrics(run, report, trainer):
    """Modal must actually reproduce both Kaggle confusion matrices for this candidate."""
    check(run['schema'] == SCHEMA and run['scoreEligible'] is False
          and run['productionEligible'] is False and run['trainingPerformed'] is True and run['synthetic'] is False,
          'unverified previous step')
    check(report['schema'] == 'swoosh-plai-modal-check-v1'
          and report['candidateSha256'] == run['candidateSha256']
          and report['baselineSha256'] == trainer.V3_SHA
          and report['trainingPerformed'] is False and report['threshold'] == .5 and report['scoreEligible'] is False
          and report['productionEligible'] is False, 'wrong validation receipt')
    for key, pin in trainer.EVAL_SHA.items():
        row = report['sources'][key.split('-')[-1]]
        check(row['sha256'] == pin, 'wrong control export')
        for phase, actual in [('after', 'candidate'), ('baselineV3', 'baselineV3')]:
            a, b = run[phase][key], row[actual]
            check(all(a[k] == b[k] for k in METRICS), 'control counts differ')
            check(a['n'] > 0 and a['n'] == sum(a[k] for k in METRICS[1:]), 'bad counts')
            check(abs(a['f1'] - b['f1']) < 1e-6 and abs(a['brier'] - b['brier']) < 1e-5,
                  'control measurements differ')
        check(run['after'][key]['f1'] >= run['before'][key]['f1'],
              'control F1 regressed: keep the previous checkpoint and review')


def plan(trainer, source, video_sha, previous=None, modal=None, seconds=None):
    key = 'plai-' + source
    check(key in trainer.PREFIX, 'not a V3 training video')
    check(sha(video_sha) and KNOWN.get(source, video_sha) == video_sha, 'unverified original')
    check(bool(previous) == bool(modal), 'previous step and Modal report must be supplied together')
    cursor = trainer.PREFIX[key]
    parent = trainer.V3_SHA
    prior = []
    if previous:
        check_metrics(previous, modal, trainer)
        prev = previous['request']
        check(prev['source'] == source and prev['videoSha256'] == video_sha,
              'different recording, start a separate series')
        check(prev['start'] >= cursor and prev['start'] % STEP == 0 and
              prev['end'] == prev['start']+STEP, 'bad cursor')
        cursor, parent = prev['end'], previous['candidateSha256']
        check(sha(parent), 'invalid parent digest')
        check(previous['id'] == name(prev), 'step identity mismatch')
        prior = [previous['id']]
    if seconds is not None:
        check(cursor+STEP <= seconds, 'no complete segment left')
    return dict(schema=SCHEMA, source=source, videoSha256=video_sha,
                start=cursor, end=cursor+STEP, parentSha256=parent, previous=prior,
                poseSha256=previous['poseSha256'] if previous else None,
                controls=trainer.EVAL_SHA)


def name(request):
    return 'swoosh-plai-' + request['source'] + '-' + str(request['start']) + '-' + fingerprint(request)[:10]


def locate_control(root, key, expected):
    # Both are in the six-video kernel. A filename can also occur in other kernels.
    paths = []
    for p in root.rglob('candidates.npz'):
        if p.parent.name == 'pseudo' and p.parent.parent.name == key.split('-')[-1]:
            if digest(p) == expected:
                paths.append(p)
    p = one(paths)
    m = json.loads(p.with_name('manifest.json').read_bytes())
    check(m['match_id'] == key and m.get('synthetic', False) is False, 'wrong export provenance')
    return p.parent


def extract(video, pose, out, request, deadline):
    """Preserve absolute time on the original. Render just the requested span."""
    def call(*args):
        remaining = int(deadline-time.time())
        check(remaining > 0, 'expired budget')
        subprocess.run([sys.executable, *map(str,args)], cwd=ROOT, check=True, timeout=remaining)
    recon, rendered = out/'scene', out/'render'
    call('benchmark/source_vision/run_plai_pipeline.py', video, pose, recon, '--segment-start',
         request['start'], '--end', request['end'], '--geometry',
         ROOT/'benchmark/source_vision/plai_geometry_experimental.json',
         '--near-team', '0', '--reconstruct-only')
    require_visual(json.loads((recon/'report.json').read_bytes()))
    scene = json.loads((recon/'scene.json').read_bytes())
    check(scene['start'] == request['start'] and scene['end'] == request['end']
          and scene['positions'] and all(scene['start'] <= t < scene['end']+.001
                                         for t, _ in scene['positions']), 'stream time mismatch')
    call('-m','benchmark.twin.pari',rendered,'--scene',recon/'scene.json','--people',recon/'people.json',
         '--mount','1','--workers','2')
    check(json.loads((rendered/'video.json').read_bytes())['count'] == 50*(scene['end']-scene['start']),
          'clock mismatch')
    pixels = out/'pixels'
    pixels.mkdir()
    for f in ('video.json','clock.json','C1.mp4','C2.mp4','C3.mp4','C4.mp4'):
        (pixels/f).hardlink_to(rendered/f)
    call('-m','swoosh500.twin_pseudo_labels',pixels,rendered/'truth.json',out/'pseudo',
         '--match-id','plai-'+request['source'])
    path = out/'pseudo/manifest.json'
    meta = json.loads(path.read_bytes())
    meta.update(start_frame=request['start']*50, fps=50, video_sha256=request['videoSha256'],
                split='train', group_id='plai-'+request['source'], **visual_metadata())
    path.write_text(json.dumps(meta,sort_keys=True)+'\n')
    return path.parent


def validate_permit(permit, request):
    # Never take the presence of a provider login or a free account as evidence of quota.
    check(permit.get('provider') == 'kaggle' and permit.get('requestSha256') == fingerprint(request)
          and permit.get('process') is True and permit.get('training') is True
          and permit.get('camera_reviewed') is True and sha(permit.get('poseSha256'))
          and permit.get('max_charge_usd') == 0 and type(permit['max_charge_usd']) is int
          and permit.get('overage_blocked') is True and permit.get('quota_verified') is True
          and type(permit.get('expires')) in (int,float)
          and time.time() < permit.get('expires',0) <= time.time()+86400
          and isinstance(permit.get('evidence_id'),str) and permit['evidence_id'].strip(), 'missing or expired zero-cost permission')
    if request['poseSha256']:
        check(permit['poseSha256'] == request['poseSha256'], 'calibration changed')


def runtime(inputs, tmp, wheel=None):
    """Optional pinned offline PyAV wheel from the owner's private dataset."""
    if wheel:
        path = one(inputs.rglob(wheel['filename']))
        check(digest(path) == wheel['sha256'], 'offline wheel SHA256 mismatch')
        target = tmp/'wheel'
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',
                        '--target',str(target),str(path)], check=True, timeout=90)
        os.environ['PYTHONPATH'] = os.pathsep.join([str(target),os.environ.get('PYTHONPATH','')])
    check(shutil.which('node'), 'Node.js required')
    subprocess.run([sys.executable,'-c',
                    'import av,scipy.signal,cv2,numpy,torch; av.codec.Codec("libx264", "w")'],
                   check=True, timeout=90)


def run_step(inputs, out, request, permit, source_sha=None):
    validate_permit(permit, request)
    trainer = _trainer()
    source, start, end = request['source'], request['start'], request['end']
    key = 'plai-'+source
    check(request['schema']==SCHEMA and key in trainer.PREFIX and start >= trainer.PREFIX[key]
          and start%STEP == 0 and end == start+STEP and request['controls']==trainer.EVAL_SHA,
          'invalid time window or split')
    check(not (out/'receipt.json').exists(), 'step already completed')
    video = one(inputs.rglob(VK+source+'.mp4'))
    check(digest(video) == request['videoSha256'] == KNOWN.get(source,request['videoSha256']),
          'source identity changed')
    pose = one(inputs.rglob('pose.json'))
    check(digest(pose) == permit['poseSha256'], 'pose does not match the reviewed file')
    controls = [locate_control(inputs,k,v) for k,v in trainer.EVAL_SHA.items()]
    for folder in controls:
        trainer.read_export(folder/'candidates.npz')
    parent = None
    if request['previous']:
        prev = one(p for p in inputs.rglob('receipt.json') if
                   json.loads(p.read_bytes()).get('id') == request['previous'][0])
        record = json.loads(prev.read_bytes())
        check(record['id'] == name(record['request']) and record['request']['end'] == start
              and record['request']['source'] == source and record['schema'] == SCHEMA
              and record['trainingPerformed'] is True and record['synthetic'] is False
              and record['scoreEligible'] is False and record['productionEligible'] is False
              and record['poseSha256'] == request['poseSha256']
              and record['request']['videoSha256'] == request['videoSha256']
              and record['candidateSha256'] == request['parentSha256'], 'broken chain')
        parent = (prev.with_name('candidate.pt'), request['parentSha256'])
        trainer.load_weights(*parent)
    else:
        check(start==trainer.PREFIX[key] and request['parentSha256']==trainer.V3_SHA,
              'unverified first step')
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        runtime(inputs,tmp,permit.get('av_wheel'))
        export = extract(video,pose,tmp,request,permit['expires'])
        validate_permit(permit,request)
        data, _, _, ticks = trainer.read_export(export/'candidates.npz',extra=True)
        check(data['match_id']==key and not data['synthetic'] and len(ticks)
              and ticks.min() >= start*50 and ticks.max() < end*50, 'empty or misaligned segment')
        q = trainer.run(controls,tmp/'train',extra=[export],parent_checkpoint=parent)
        check(not q['synthetic'] and q['data']['trainRows']==len(ticks)
              and set(q['after']) == set(trainer.EVAL_SHA), 'wrong training set')
        validate_permit(permit,request)
        dest = out/'candidate.pt'
        shutil.copyfile(tmp/'train'/q['file'],dest)
        check(digest(dest)==q['sha256'],'candidate changed')
        r = dict(schema=SCHEMA,id=name(request),request=request,poseSha256=permit['poseSha256'],
                 candidateSha256=q['sha256'],parentSha256=q['parentSha256'],sourceSha256=source_sha,
                 exportSha256=data['sha256'],datasetSha256=q['datasetSha256'],
                 trainingPerformed=True,synthetic=False,trainRows=len(ticks),**visual_metadata(),
                 baselineV3=q['baselineV3'],before=q['before'],after=q['after'],
                 independentGroundTruth=False,physicalCapture=False,scoreEligible=False,
                 productionEligible=False)
        trainer.save_json(out/'receipt.json',r)
    return r


def package():
    """Package the exact sources in this checkout, never a private data directory."""
    names = ['swoosh500/plai_cycle.py', 'swoosh500/plai_modal_check.py',
             'swoosh500/twin_pseudo_labels.py', 'engine/vision/end-court.js', TRAINER,
             'research/plai-cloud-dec24/extended-learning/v3/v3-shadow-ball.pt']
    names += ['benchmark/source_vision/'+p for p in (
        'rig_pari_scene.js','rig_pari_camera.js','camera_adapter.js','rig_pari_calibration.json',
        'run_plai_pipeline.py','rig_pari_people.py','court_video.py','plai_visual.py','plai_geometry_experimental.json')]
    names += ['benchmark/twin/'+p+'.py' for p in (
        'actors','court','optics','physics','render','pari','proposals')]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for item in sorted(names+['swoosh500/__init__.py','benchmark/__init__.py','benchmark/twin/__init__.py']):
            raw = b'' if item.endswith('/__init__.py') else (ROOT/item).read_bytes()
            z.writestr(zipfile.ZipInfo(item), raw, compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


def build(out, request, permit):
    """A kernel without a valid grant is deliberately non-executable."""
    wheel = permit.get('av_wheel') if permit else None
    if permit:
        validate_permit(permit,request)
        if wheel is not None:
            check(isinstance(wheel,dict) and set(wheel)=={'dataset','filename','sha256'}
                  and re.fullmatch(OWNER+r'/[a-z0-9-]{3,64}',wheel['dataset'])
                  and re.fullmatch(r'av-[a-zA-Z0-9._-]+[.]whl',wheel['filename'])
                  and sha(wheel['sha256']), 'invalid private wheel specification')
        permit = {k:permit[k] for k in ('provider','requestSha256','process','training','camera_reviewed',
                  'poseSha256','max_charge_usd','overage_blocked','quota_verified','expires')}
        permit['evidence_id'] = 'attested-by-private-controller'
        if wheel:
            permit['av_wheel'] = wheel
    out.mkdir(parents=True,exist_ok=False)
    job = name(request)
    raw = package()
    filehash = hashlib.sha256(raw).hexdigest()
    metadata = dict(id=OWNER+'/'+job, title=job, code_file='run.py',language='python',
                    kernel_type='script',is_private=True,enable_internet=False,enable_gpu=False,
                    enable_tpu=False,competition_sources=[],
                    dataset_sources=[wheel['dataset']] if wheel else [],
                    kernel_sources=[OWNER+'/'+s for s in (*INPUTS,*request['previous'])])
    script = """# Private CPU job. No network, no raw video or crops in outputs.
import base64,hashlib,io,json,os,sys,tempfile,zipfile
from pathlib import Path
REQUEST = %r
PERMIT = %r
SOURCE_SHA = %r
ARCHIVE = %r
if __name__ == '__main__':
    if not PERMIT:
        raise PermissionError('preview only: no processing and zero-budget permission')
    data=base64.b64decode(ARCHIVE)
    if hashlib.sha256(data).hexdigest()!=SOURCE_SHA:
        raise ValueError('source checksum')
    with tempfile.TemporaryDirectory() as root:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(root)
        sys.path.insert(0, root)
        from swoosh500.plai_cycle import run_step
        report=run_step(Path('/kaggle/input'), Path('/kaggle/working'), REQUEST, PERMIT, SOURCE_SHA)
        print(report['id'],report['candidateSha256'],report['trainRows'])
""" % (request,permit,filehash,base64.b64encode(raw).decode('ascii'))
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'run.py').write_text(script)
    return dict(job=job,sourceSha256=filehash,ready=bool(permit),submitted=False)


def submit(directory, job, permit, quota):
    """One explicit submission from a quota-attested, persistent cloud controller."""
    from . import worker
    from contextlib import closing
    check(permit and quota and job['ready'],'submission requires private permit and quota')
    policy = worker.budget(quota)
    check(policy['status']=='verified' and policy['expires']>=permit['expires']>time.time()+600,
          'insufficient verified quota time')
    check(shutil.which('kaggle') is not None, 'kaggle CLI required')
    with closing(worker.init(quota)) as db:
        # Reserve before any paid-capable operation. A lost response must never auto-resubmit.
        marker = quota/(job['job']+'.submitted')
        check(not marker.exists(), 'submission already attempted, reconcile provider status')
        reserved = worker.reserve(db,dict(id=job['job'],lease=''),policy,permit['reserved_bytes'])
        check(reserved,'quota exhausted')
        with marker.open('x') as f:
            f.write(job['sourceSha256']+'\n')
        p = subprocess.run(['kaggle','kernels','push','-p',str(directory)],capture_output=True,
                           timeout=120,stdin=subprocess.DEVNULL)
        check(p.returncode==0,'submission unconfirmed, inspect provider before retrying')
    return dict(job,submitted=True,completed=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', default='456242152')
    cli.add_argument('--video-sha256')
    cli.add_argument('--previous',type=Path,help='prior receipt.json')
    cli.add_argument('--modal',type=Path,help='validation of that exact candidate')
    cli.add_argument('--out',type=Path,help='new private Kaggle job directory')
    cli.add_argument('--permit',type=Path)
    cli.add_argument('--quota-dir',type=Path)
    cli.add_argument('--submit',action='store_true')
    a = cli.parse_args()
    if a.submit and not (a.out and a.permit and a.quota_dir):
        cli.error('--submit requires --out, --permit and --quota-dir')
    read = lambda p: json.loads(p.read_bytes()) if p else None
    records = read(ROOT/'research/plai-cloud-dec24/scoreboard-screen/screen.json')
    durations = {r['video']:r['duration'] for r in records}
    trainer = _trainer() if a.permit or a.submit else preview_metadata()
    request = plan(trainer, a.source, a.video_sha256 or KNOWN.get(a.source), read(a.previous),
                   read(a.modal), durations[VK+a.source+'.mp4'])
    grant = read(a.permit)
    status = dict(request=request,requestSha256=fingerprint(request),job=name(request),submitted=False)
    if a.out:
        if grant:
            check(type(grant.get('reserved_bytes')) is int and grant['reserved_bytes'] > 0,
                  'operator must reserve an explicit byte allowance')
        status.update(build(a.out,request,grant))
        if a.submit:
            status.update(submit(a.out,status,grant,a.quota_dir))
    print(json.dumps(status,indent=2))


if __name__=='__main__':
    main()
