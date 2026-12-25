"""Small, durable catalogue and checkpoint store. URLs with credentials never enter SQLite."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import secrets
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlsplit

PLAI = "https://vkvideo.ru/@plai.sport"
KEY = re.compile(r"[a-zA-Z0-9._:@-]{1,140}")
SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(
 id TEXT PRIMARY KEY, locator TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, manifest TEXT,
 cursor TEXT, status TEXT, reason TEXT, synced REAL DEFAULT 0,
 manifest_status TEXT, manifest_reason TEXT, manifest_synced REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS recordings(
 id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id), external_id TEXT,
 version TEXT, stamp TEXT, duration REAL, state TEXT, reason TEXT, sha TEXT, asset TEXT,
 process INTEGER, training INTEGER, public INTEGER, split TEXT, group_id TEXT, camera TEXT,
 unique(source_id,external_id,version));
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, recording TEXT REFERENCES recordings(id), state TEXT,
 attempts INTEGER DEFAULT 0, lease TEXT, expires REAL, checkpoint TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS stages(
 cache_key TEXT PRIMARY KEY, stage TEXT NOT NULL, data TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS usage(
 day TEXT PRIMARY KEY, jobs INTEGER, reserved_bytes INTEGER, actual_bytes INTEGER, cpu_seconds REAL);
CREATE TABLE IF NOT EXISTS matches(
 id TEXT PRIMARY KEY, group_id TEXT NOT NULL, confirmed INTEGER NOT NULL,
 continuous INTEGER NOT NULL, independent INTEGER NOT NULL, evidence TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS segments(
 match_id TEXT REFERENCES matches(id), recording TEXT REFERENCES recordings(id),
 t0 REAL NOT NULL, t1 REAL NOT NULL, PRIMARY KEY(match_id,recording,t0));
"""


def uid(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(',', ':'),
                                      allow_nan=False).encode()).hexdigest()


def connect(path):
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript(SCHEMA)
    # Upgrade existing pilot stores without rebuilding tables referenced by jobs.
    if 'manifest_status' not in {r[1] for r in db.execute('PRAGMA table_info(sources)')}:
        with db:
            db.execute('BEGIN IMMEDIATE')
            if 'manifest_status' not in {r[1] for r in db.execute('PRAGMA table_info(sources)')}:
                db.execute('ALTER TABLE sources ADD COLUMN manifest_status TEXT')
                db.execute('ALTER TABLE sources ADD COLUMN manifest_reason TEXT')
                db.execute('ALTER TABLE sources ADD COLUMN manifest_synced REAL DEFAULT 0')
                db.execute("""UPDATE sources SET manifest_status=status,manifest_reason=reason,
                              manifest_synced=synced WHERE kind<>'vk'""")
                db.execute("""UPDATE sources SET manifest_status='waiting',
                              manifest_reason='awaiting_sync' WHERE kind='vk' AND manifest IS NOT NULL""")
    return db


def key(value):
    if not isinstance(value, str) or not KEY.fullmatch(value) or value in {'.', '..'}:
        raise ValueError('invalid identifier')
    return value


def bounded(root, name):
    root = Path(root).resolve(strict=True)
    file = (root/name).resolve(strict=True)
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError('outside source directory')
    return file


def add_source(db, locator, manifest=None):
    """Owner-only. The locator names a channel or an owner-controlled inventory."""
    if not isinstance(locator, str):
        raise ValueError('missing locator')
    if manifest is not None:
        manifest = key(manifest)
    if locator.startswith('https://vkvideo.ru/'):
        parsed = urlsplit(locator)
        if parsed.query or parsed.fragment or not re.fullmatch(r'/(@[\w.]+|video-?\d+_\d+|playlist/-?\d+_\d+)', parsed.path):
            raise ValueError('unsupported VK locator')
        kind = 'vk'
    else:
        kind, _, alias = locator.partition(':')
        if kind not in ('manifest', 'folder', 'drive', 'dropbox', 'file', 'multicam'):
            raise ValueError('use a VK channel or a named owner manifest')
        manifest = manifest or key(alias)
        key(alias)
    sid = uid('source', locator)[:24]
    with db:
        db.execute("""INSERT OR IGNORE INTO sources(id,locator,kind,status,reason)
                      VALUES(?,?,?,'waiting','awaiting_sync')""", (sid,locator,kind))
        if manifest is not None:
            db.execute("""UPDATE sources SET manifest=?,manifest_status='waiting',
                          manifest_reason='awaiting_sync',manifest_synced=0
                          WHERE id=? AND manifest IS NOT ?""", (manifest,sid,manifest))
    return sid


def block(db, sid, status, reason):
    with db:
        if reason == 'manifest_missing_or_invalid':
            db.execute('UPDATE sources SET manifest_status=?,manifest_reason=? WHERE id=?',
                       (status,reason,sid))
            db.execute("UPDATE sources SET status=?,reason=? WHERE id=? AND kind<>'vk'",
                       (status,reason,sid))
        else:
            db.execute('UPDATE sources SET status=?,reason=? WHERE id=?',(status,reason,sid))


def _withdraw(db, old):
    """Keep immutable identity and checkpoints when a complete export drops an original."""
    db.execute("""UPDATE recordings SET state='metadata_only',reason='original_not_listed',
                  process=0,training=0,public=0 WHERE id=?""", (old['id'],))
    db.execute("""UPDATE jobs SET state='revoked',lease=NULL,expires=NULL,reason='original_not_listed'
                  WHERE recording=?""", (old['id'],))


def ingest_page(db, sid, rows, cursor=None, *, snapshot=None, preview=False):
    """A VK page is incremental. Only a complete, validated owner snapshot can withdraw files."""
    if not isinstance(rows, list) or len(rows)>1000:
        raise ValueError('bad catalogue page')
    if cursor is not None:
        cursor=key(str(cursor))
    with db:
        if not db.in_transaction:
            db.execute('BEGIN IMMEDIATE')
        source=db.execute('SELECT * FROM sources WHERE id=?',(sid,)).fetchone()
        if not source or (snapshot is not None and snapshot != source['manifest']):
            raise ValueError('source changed')
        vk_page=source['kind']=='vk' and snapshot is None
        if preview and not vk_page:
            raise ValueError('only public VK identifiers can be previewed')
        seen=set()
        for item in rows:
            if not isinstance(item,dict) or not isinstance(item.get('rights',{}),dict):
                raise ValueError('invalid catalogue entry')
            rid = key(str(item['id']))
            if preview:
                # The date in a title is not the API publication timestamp.
                if (not re.fullmatch(r'-?\d+_\d+',rid) or set(item)-{'id','date','duration'}):
                    raise ValueError('invalid public listing')
                if db.execute('SELECT 1 FROM recordings WHERE source_id=? AND external_id=?',
                              (sid,rid)).fetchone():
                    continue
                version='listing-only'
            else:
                version=key(str(item['version']))
                if version=='listing-only':
                    raise ValueError('reserved version')
                # The pending listing has no file, tasks or verified release version.
                db.execute("""DELETE FROM recordings WHERE source_id=? AND external_id=?
                              AND version='listing-only' AND asset IS NULL""",(sid,rid))
            ident = uid(sid,rid,version)
            if snapshot is not None and ident in seen:
                raise ValueError('duplicate original')
            seen.add(ident)
            old=db.execute('SELECT * FROM recordings WHERE id=?',(ident,)).fetchone()
            if old and old['asset'] and not item.get('asset'):
                if snapshot is not None:
                    _withdraw(db,old)
                # A VK refresh without a file does not erase an owner's mapping.
                continue
            duration = float(item.get('duration',old['duration'] if old else 0))
            if not math.isfinite(duration) or duration<0:
                raise ValueError('bad duration')
            stamp = str(item.get('date',old['stamp'] if old else ''))
            if not re.fullmatch(r'[\dTtZz+: .-]{0,40}',stamp):
                raise ValueError('bad date')
            rights = item.get('rights',{})
            flags = [int(rights.get(k) is True) for k in ('process','training','public')]
            asset, sha = item.get('asset'),item.get('sha256')
            if asset is not None:
                asset=key(asset)
                if not isinstance(sha,str) or not re.fullmatch(r'[0-9a-f]{64}',sha):
                    raise ValueError('a verified original requires sha256')
            group = key(item.get('group_id') or (old['group_id'] if old and old['asset'] else None)
                        or sha or uid(sid,rid))
            split = item.get('split',old['split'] if old else 'unassigned')
            if split not in ('train','val','test','unassigned'):
                raise ValueError('unknown split')
            conflict = db.execute("""SELECT 1 FROM recordings WHERE (group_id=? OR
                (sha IS NOT NULL AND sha=? ) OR (source_id=? AND external_id=?))
                AND split!=? AND split!='unassigned' AND ?!='unassigned' LIMIT 1""",
                (group,sha,sid,rid,split,split)).fetchone()
            if conflict:
                raise ValueError('related recordings must share one split')
            state, reason = ('queued',None)
            if item.get('live'):
                state,reason='live','not_final'
            elif not asset or not flags[0]:
                state,reason='metadata_only','no_authorized_original' if not asset else 'processing_not_granted'
            if old and old['sha'] and old['sha']!=sha:
                raise ValueError('content changed without a new version')
            if old and old['split']!='unassigned' and split=='unassigned':
                raise ValueError('cannot drop an assigned split')
            if old and old['state']=='done':
                duration=old['duration']
            if old and old['state']=='done' and state=='queued':
                state='done'
            db.execute("""INSERT INTO recordings VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET state=excluded.state,reason=excluded.reason,
                duration=excluded.duration,stamp=excluded.stamp,asset=excluded.asset,
                sha=excluded.sha,process=excluded.process,training=excluded.training,
                public=excluded.public,split=excluded.split,group_id=excluded.group_id,camera=excluded.camera""",
                (ident,sid,rid,version,stamp,duration,state,reason,sha,asset,*flags,split,group,
                 key(item.get('camera',old['camera'] if old else 'single'))))
            if state=='queued':
                db.execute("""INSERT INTO jobs(id,recording,state) VALUES(?,?,'queued')
                   ON CONFLICT(id) DO UPDATE SET state='queued',reason=NULL,attempts=0,
                     lease=NULL,expires=NULL WHERE jobs.state='revoked'""",
                   (uid('screen',ident),ident))
            elif state!='done':
                db.execute("""UPDATE jobs SET state='revoked',lease=NULL,expires=NULL,reason=?
                              WHERE recording=?""",(reason,ident))
        if preview:
            db.execute("""UPDATE sources SET status='metadata_only',reason='public_listing_only'
                          WHERE id=? AND synced=0""",(sid,))
            return
        if snapshot is not None:
            previous=db.execute("""SELECT * FROM recordings WHERE source_id=? AND asset IS NOT NULL
                                   AND (process OR training OR public)""",(sid,)).fetchall()
            for old in previous:
                if old['id'] not in seen:
                    _withdraw(db,old)
        available=db.execute("""SELECT 1 FROM recordings WHERE source_id=? AND process=1
                               AND asset IS NOT NULL AND state IN ('queued','done') LIMIT 1""",(sid,)).fetchone()
        status=('ready' if available else 'metadata_only',
                None if available else 'no_authorized_original',time.time(),sid)
        if not vk_page:
            db.execute('UPDATE sources SET manifest_status=?,manifest_reason=?,manifest_synced=? WHERE id=?',
                       status)
        if vk_page and source['manifest']:
            status=('metadata_only','vk_catalog_only',status[2],sid)
        if vk_page or source['kind']!='vk':
            db.execute('UPDATE sources SET cursor=?,status=?,reason=?,synced=? WHERE id=?',
                       (cursor,*status))


def read_inventory(directory,alias):
    """Only trusted owner exports may contain transient media URLs. Reopen before each read."""
    path=bounded(directory,key(alias)+'.json')
    limit=4*1024**2
    with path.open('rb') as stream:
        body=stream.read(limit+1)
    if len(body)>limit:
        raise ValueError('inventory too large')
    try:
        data=json.loads(body)
    except RecursionError:
        raise ValueError('bad inventory') from None
    if not isinstance(data,dict) or not isinstance(data.get('items'),list):
        raise ValueError('bad inventory')
    return data


def sync_inventory(db, source, directory):
    doc=read_inventory(directory,source['manifest'])
    if len(doc['items'])>1000:
        raise ValueError('use separate sources for inventories exceeding 1000 entries')
    # A missing asset map is a malformed export, not three failed media attempts.
    assets=doc.get('assets',{})
    if not isinstance(assets,dict):
        raise ValueError('invalid asset map')
    for item in doc['items']:
        if not isinstance(item,dict) or not isinstance(item.get('rights',{}),dict):
            raise ValueError('invalid catalogue entry')
        if item.get('asset') is not None and item.get('rights',{}).get('process') is True:
            asset=assets.get(key(item['asset']))
            if (not isinstance(asset,dict) or type(asset.get('bytes')) is not int
                    or not 0<asset['bytes']<2**63
                    or sum(k in asset for k in ('url','drive_id','dropbox_path'))!=1):
                raise ValueError('invalid asset map')
    # One owner snapshot is atomic. Re-read all recent entries on the next poll.
    try:
        ingest_page(db,source['id'],doc['items'],snapshot=source['manifest'])
    except (sqlite3.IntegrityError,OverflowError) as error:
        raise ValueError('invalid inventory') from error


def claim(db, *, lease_seconds=1800, now=None, skip=(), only=None):
    """Lease an eligible job, optionally restricting both cleanup and claim to one ID."""
    if only is not None:
        only=key(only)
    # Bind one JSON array so a large skipped batch cannot hit SQLite's variable limit.
    omitted=json.dumps([key(job_id) for job_id in (skip or ())])
    with db:
        db.execute('BEGIN IMMEDIATE')
        t=time.time() if now is None else now
        db.execute("""UPDATE jobs SET state='failed', reason='retry_limit' WHERE
          state='running' AND expires<=? AND attempts>=3 AND (? IS NULL OR id=?)""",(t,only,only))
        row=db.execute("""SELECT j.id FROM jobs j JOIN recordings r ON j.recording=r.id
          JOIN sources s ON s.id=r.source_id
          WHERE r.process=1 AND coalesce(s.manifest_status,'') NOT IN ('blocked','waiting')
          AND (? IS NULL OR j.id=?) AND j.id NOT IN (SELECT value FROM json_each(?))
          AND j.attempts<3 AND (j.state IN ('queued','waiting') OR
          (j.state='running' AND j.expires<=?)) ORDER BY j.attempts,j.rowid LIMIT 1""",
          (only,only,omitted,t)).fetchone()
        if not row:
            return
        token=secrets.token_hex(16)
        db.execute("""UPDATE jobs SET state='running',attempts=attempts+1,expires=?,lease=?,reason=NULL
                      WHERE id=?""",(t+lease_seconds,token,row[0]))
        return dict(db.execute('SELECT * FROM jobs WHERE id=?',(row[0],)).fetchone())


def renew(db, job, lease_seconds=1800, *, now=None):
    """Return the new expiry. An expired or superseded token cannot revive a job."""
    if type(lease_seconds) not in (int,float) or not math.isfinite(lease_seconds) or lease_seconds<=0:
        raise ValueError('invalid lease duration')
    with db:
        db.execute('BEGIN IMMEDIATE')
        t=time.time() if now is None else now
        result=db.execute("""UPDATE jobs SET expires=max(expires,?)
              WHERE id=? AND lease=? AND state='running' AND expires>?""",
              (t+lease_seconds,job['id'],job['lease'],t))
        if result.rowcount!=1:
            raise ValueError('lease lost')
        return db.execute('SELECT expires FROM jobs WHERE id=?',(job['id'],)).fetchone()[0]


def checkpoint(db,job,stage,cache_key,data,*,done=False):
    with db:
        result=db.execute("""UPDATE jobs SET state=?,checkpoint=? WHERE id=? AND lease=?
                      AND state='running' AND expires>?""",
                      ('done' if done else 'running',cache_key,job['id'],job['lease'],time.time()))
        if result.rowcount!=1:
            raise ValueError('lease lost')
        db.execute('INSERT OR IGNORE INTO stages VALUES(?,?,?,?)',
                   (cache_key,stage,json.dumps(data,allow_nan=False),time.time()))
        if done:
            db.execute("UPDATE recordings SET state='done',reason=NULL WHERE id=?",(job['recording'],))


def overview(db):
    def allrows(sql):
        return [dict(r) for r in db.execute(sql)]
    rec=allrows('SELECT duration,state,asset,process FROM recordings')
    groups=['short' if r['duration']<300 else 'medium' if r['duration']<1800 else 'long' for r in rec]
    return dict(sources=allrows('SELECT * FROM sources ORDER BY rowid DESC'),
        discovered=len(rec), duration_seconds=sum(r['duration'] for r in rec),
        authorized=sum(bool(r['process'] and r['asset'] and
                                             r['state'] in ('queued','done')) for r in rec),
        durations={k:groups.count(k) for k in ('short','medium','long')},
        full_matches=db.execute('SELECT count(*) FROM matches WHERE confirmed AND continuous').fetchone()[0],
        with_reference=db.execute('SELECT count(*) FROM matches WHERE confirmed AND continuous AND independent').fetchone()[0],
        queue=allrows('SELECT state,reason,count(*) AS n FROM jobs GROUP BY state,reason'),
        usage=allrows('SELECT * FROM usage ORDER BY day DESC LIMIT 10'))


def random_sample(db,seed=0):
    """Simple random sample for prevalence. Include all if fewer than thirty."""
    rows=[r[0] for r in db.execute("""SELECT id FROM recordings WHERE process=1 AND asset IS NOT NULL
                                     AND state IN ('queued','done') ORDER BY id""")]
    return random.Random(seed).sample(rows,min(30,len(rows)))
