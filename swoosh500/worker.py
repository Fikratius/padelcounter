"""Persistent single-worker pilot. Processing is disabled until an external zero-cost
attestation is both complete and current. No automatic provisioning or paid fallback.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sqlite3
import tempfile
import time

from . import catalog, clips, events, experiment, providers, reviews, screen

REQUIRED = {'compute','storage','transfer','scheduler','api','site'}
DAY = 86400


def budget(root, now=None):
    """External operator verifies the account and zero-overage lock outside this process."""
    now = time.time() if now is None else now
    waiting = dict(status='waiting',reason='free_quota_unverified',limit_bytes=0,limit_jobs=0)
    try:
        row=json.loads((Path(root)/'quota.json').read_text())
        if (row.get('environment')!='cloud' or type(row.get('max_charge_usd')) is not int
                or row.get('max_charge_usd')!=0
                or row.get('overage_blocked') is not True or not row.get('evidence_id')
                or set(row.get('free',[]))!=REQUIRED or not now<row['expires']<=now+DAY
                or not all(type(row.get(k)) is int and row[k]>0 for k in ('limit_bytes','limit_jobs'))):
            return waiting
        if platform.system()!='Linux' or os.environ.get('SWOOSH_CLOUD_WORKER')!='1':
            return dict(waiting, reason='cloud_worker_only')
        return dict(status='verified',reason='operator_verified_zero_cap',
                    limit_bytes=row['limit_bytes'],limit_jobs=row['limit_jobs'],expires=row['expires'])
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        return waiting


def init(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    for name in ('media','manifests','scratch','signals'):
        (root/name).mkdir(exist_ok=True,mode=0o700)
    db=catalog.connect(root/'state.sqlite')
    reviews.init(db)
    from . import matches
    experiment.init(db)
    matches.init(db)
    db.executescript("""
      CREATE TABLE IF NOT EXISTS grants(source_id TEXT PRIMARY KEY,process INTEGER,
        training INTEGER, public INTEGER, basis TEXT);
      CREATE TABLE IF NOT EXISTS limits(bucket TEXT PRIMARY KEY,n INTEGER,expires REAL);
      CREATE TABLE IF NOT EXISTS receipts(job_id TEXT PRIMARY KEY,key TEXT,cache_hit INTEGER,
        seconds_sampled REAL,tasks TEXT);
      CREATE TABLE IF NOT EXISTS calibrations(inputs TEXT PRIMARY KEY, run_id TEXT, cpu_seconds REAL);
      CREATE TABLE IF NOT EXISTS cloud_reviews(run_id INTEGER,attempt INTEGER,summary TEXT,
        PRIMARY KEY(run_id,attempt));
    """)
    return db


def seed_plai(db):
    sid=catalog.add_source(db,catalog.PLAI)
    with db:
        db.execute("""INSERT OR IGNORE INTO grants VALUES(?,1,1,0,'owner_processing_and_training')""",(sid,))
        if not os.environ.get('SWOOSH_VK_TOKEN'):
            db.execute("""UPDATE sources SET status='blocked',reason='vk_token_required'
                          WHERE id=? AND manifest IS NULL AND synced=0 AND status!='metadata_only'""",(sid,))
    return sid


def sync_local(db,root):
    """Apply owner withdrawals from the private volume even when networking is disabled."""
    for row in db.execute('SELECT * FROM sources WHERE manifest IS NOT NULL').fetchall():
        try:
            catalog.sync_inventory(db,dict(row),Path(root)/'manifests')
        except (ValueError,TypeError,KeyError,OSError,sqlite3.IntegrityError):
            catalog.block(db,row['id'],'blocked','manifest_missing_or_invalid')


def sync(db,root):
    for row in db.execute('SELECT * FROM sources').fetchall():
        src=dict(row)
        if src['kind']=='vk':
            try:
                providers.sync_vk(db,src)
            except Exception:
                catalog.block(db,src['id'],'blocked','catalog_unavailable')
    sync_local(db,root)


def reserve(db,job,policy,nbytes):
    """Reserve the full declared size before any read. Failed reads spend the reservation."""
    day=time.strftime('%Y-%m-%d',time.gmtime())
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('INSERT OR IGNORE INTO usage VALUES(?,0,0,0,0)',(day,))
        used=db.execute('SELECT * FROM usage WHERE day=?',(day,)).fetchone()
        if (policy['status']!='verified' or time.time()>=policy['expires'] or
                used['jobs']>=policy['limit_jobs'] or nbytes+used['reserved_bytes']>policy['limit_bytes']):
            db.execute("""UPDATE jobs SET state='waiting',attempts=attempts-1,reason='quota_exhausted',
                          lease=NULL WHERE id=? AND lease=?""",(job['id'],job['lease']))
            return None
        db.execute('UPDATE usage SET jobs=jobs+1,reserved_bytes=reserved_bytes+? WHERE day=?',(nbytes,day))
    return day


def digest(path):
    with open(path,'rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def _decoder_key():
    return {name:digest(path) if (path:=shutil.which(name)) else None
            for name in ('ffmpeg','ffprobe')}


def process(db,job,record,local_file,root,*,guard=None):
    """Same private path for cloud processing and explicitly synthetic test fixtures."""
    if digest(local_file)!=record['sha']:
        raise ValueError('checksum_mismatch')
    if not record['process']:
        raise ValueError('no_processing_permission')
    cache=catalog.uid('screen',record['sha'],record['version'],digest(screen.__file__),
                      _decoder_key(),{'seed':0,'model':'motion-heuristic-v2'})
    row=db.execute('SELECT data FROM stages WHERE cache_key=?',(cache,)).fetchone()
    result=json.loads(row[0]) if row else screen.screen_file(local_file,0)
    if guard:
        guard(force=True)
    if not row:
        result['audit']=screen.audit_sample(result['intervals'],seed=0)
        catalog.checkpoint(db,job,'screen',cache,result)
    signals=events.load(root,record,result['metadata']['duration_s']) if record['split'] in ('train','val') else []
    review_input=dict(result,anomalies=signals) if signals else result
    tasks=clips.propose(db,record,local_file,review_input,Path(root)/'media')
    final=catalog.uid('review',record['id'],cache,digest(clips.__file__),digest(events.__file__),
                      record['split'],record['training'],signals)
    if guard:
        guard(force=True)
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('INSERT OR REPLACE INTO receipts VALUES(?,?,?,?,?)',
                   (job['id'],cache,int(bool(row)),result['metadata'].get('sampled_seconds',0),json.dumps(tasks)))
        db.execute('UPDATE recordings SET duration=? WHERE id=?',(result['metadata']['duration_s'],record['id']))
        # checkpoint commits the receipt, measured duration and job together or rolls them all back.
        catalog.checkpoint(db,job,'review',final,dict(screen=cache,tasks=tasks,signals=signals),done=True)
    return dict(status='done',cache_hit=bool(row),tasks=tasks)


def _cpu_time():
    children=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+children.ru_utime+children.ru_stime


def calibrate(db):
    """CPU calibration is idempotent. Do not review the test split or promote a model."""
    inputs=[tuple(r) for r in db.execute("""SELECT t.split,l.label_id,p.model_version
           FROM review_labels l JOIN review_access t ON t.id=l.task_id
           JOIN review_predictions p ON p.task_id=l.task_id
           WHERE t.split IN ('train','val') AND t.can_train AND json_extract(t.spec,'$.training')
           AND t.question IN ('serve','net') AND l.revoked_at IS NULL
           AND json_extract(l.body,'$.answer') IN ('yes','no')
           AND json_type(p.prediction,'$.probability') IN ('integer','real')
           ORDER BY l.label_id""")]
    if {r[0] for r in inputs}!={'train','val'}:
        return
    key=catalog.uid(inputs,digest(experiment.__file__))
    if db.execute('SELECT 1 FROM calibrations WHERE inputs=?',(key,)).fetchone():
        return
    started=_cpu_time()
    run=experiment.run(db)
    with db:
        db.execute('INSERT OR IGNORE INTO calibrations VALUES(?,?,?)',
                   (key,run['run_id'],_cpu_time()-started))
    return run['run_id']


def tick(db,root,*,refresh=True):
    policy=budget(root)
    if policy['status']!='verified':
        sync_local(db,root)
        return policy
    usage=db.execute('SELECT * FROM usage WHERE day=?',
                     (time.strftime('%Y-%m-%d',time.gmtime()),)).fetchone()
    if usage and (usage['jobs']>=policy['limit_jobs'] or
                  usage['reserved_bytes']>=policy['limit_bytes']):
        sync_local(db,root)
        return dict(status='waiting',reason='quota_exhausted')
    if refresh:
        sync(db,root)
    else:
        sync_local(db,root)
    if time.time()<policy['expires']:
        calibrate(db)
    deferred=set()
    while True:
        job=catalog.claim(db,skip=deferred)
        if not job:
            return result if deferred else {'status':'idle'}
        result=_run_job(db,root,policy,job)
        if result['status']!='waiting':
            return result
        deferred.add(job['id'])


def _run_job(db,root,policy,job):
    started=_cpu_time()
    day=None
    received=0
    try:
        rec=dict(db.execute('SELECT * FROM recordings WHERE id=?',(job['recording'],)).fetchone())
        source=dict(db.execute('SELECT * FROM sources WHERE id=?',(rec['source_id'],)).fetchone())
        directory=Path(root)/'manifests'
        doc=catalog.read_inventory(directory,source['manifest'])
        asset=doc['assets'][rec['asset']]
        size=asset['bytes']
        if type(size) is not int or size<=0:
            raise ValueError('missing_size')
        if shutil.disk_usage(Path(root)/'scratch').free<size+64*1024**2:
            with db:
                db.execute("""UPDATE jobs SET state='waiting',attempts=attempts-1,reason='disk_full',
                              lease=NULL WHERE id=? AND lease=?""",(job['id'],job['lease']))
            return dict(status='waiting',reason='disk_full')
        day=reserve(db,job,policy,size)
        if day is None:
            return dict(status='waiting',reason='quota_exhausted')
        checked=0
        def guard(force=False):
            nonlocal checked
            if time.time()>=policy['expires']:
                raise providers.ProviderError('quota_expired')
            if force or time.monotonic()-checked>=30:
                if budget(root)!=policy:
                    raise providers.ProviderError('quota_changed')
                providers._authorized_asset(directory,source,rec)
                try:
                    catalog.renew(db,job)
                except ValueError:
                    raise providers.ProviderError('lease_lost') from None
                checked=time.monotonic()

        with tempfile.TemporaryDirectory(dir=Path(root)/'scratch') as tmp:
            file=Path(tmp)/'input.media'
            guard(force=True)
            received=providers.fetch(directory,source,rec,file,size,guard=guard)
            if received!=size or file.stat().st_size!=size:
                raise ValueError('incomplete_download')
            guard(force=True)
            return process(db,job,rec,file,root,guard=guard)
    except Exception as exc:
        # Never surface provider URLs, signed query strings, credentials or decoder stderr.
        reason='media_unavailable'
        if isinstance(exc,providers.ProviderError):
            reason=str(exc)
            received=max(received,exc.bytes_read)
        if isinstance(exc,screen.ScreenError):
            reason='decoder_rejected_input'
        if isinstance(exc,ValueError) and str(exc) in ('missing_size','checksum_mismatch','incomplete_download','invalid_signal'):
            reason=str(exc)
        state='failed' if job['attempts']>=3 else 'queued'
        with db:
            db.execute('UPDATE jobs SET state=?,reason=?,lease=NULL WHERE id=? AND lease=?',
                       (state,reason,job['id'],job['lease']))
        return dict(status=state,reason=reason)
    finally:
        if day is not None:
            with db:
                db.execute('UPDATE usage SET actual_bytes=actual_bytes+?,cpu_seconds=cpu_seconds+? WHERE day=?',
                           (received,_cpu_time()-started,day))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--loop',action='store_true')
    args=parser.parse_args()
    with contextlib.closing(init(args.root)) as db:
        seed_plai(db)
        refresh_at=0
        while True:
            refresh=time.monotonic()>=refresh_at
            result=tick(db,args.root,refresh=refresh)
            print(json.dumps(result),flush=True)
            if not args.loop:
                return
            if refresh and result.get('reason') not in ('cloud_worker_only','free_quota_unverified'):
                refresh_at=time.monotonic()+3600
            time.sleep(30 if result['status']=='done' else 300)


if __name__=='__main__':
    main()
