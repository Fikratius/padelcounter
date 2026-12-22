"""Coordinator-side provider reservations for the existing catalogue queue.
No remote worker receives the SQLite database. Deployment/API is separate.
"""
import time
from . import catalog

def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS federation_quota(
      provider TEXT PRIMARY KEY, expires REAL NOT NULL, remaining_jobs INTEGER NOT NULL,
      evidence TEXT NOT NULL, zero_overage INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS federation_dispatch(
      job_id TEXT NOT NULL, lease TEXT PRIMARY KEY, provider TEXT NOT NULL,
      worker TEXT NOT NULL, created REAL NOT NULL);
    """)

def authorize(db, provider, *, expires, jobs, evidence, zero_overage):
    if provider not in ('kaggle','modal') or not evidence or zero_overage is not True or type(jobs) is not int or jobs<1 or not time.time()<expires<=time.time()+86400:
        raise ValueError('invalid quota attestation')
    with db:
        db.execute('INSERT OR REPLACE INTO federation_quota VALUES(?,?,?,?,1)',(provider,expires,jobs,evidence))

def claim(db, provider, worker):
    if not worker or provider not in ('kaggle','modal'):
        raise ValueError('invalid worker')
    # Reserve first, fail closed. A crash may waste a reservation but never overspend it.
    with db:
        db.execute('BEGIN IMMEDIATE')
        r=db.execute('UPDATE federation_quota SET remaining_jobs=remaining_jobs-1 WHERE provider=? AND expires>? AND remaining_jobs>0 AND zero_overage=1',(provider,time.time()))
        if r.rowcount!=1:return None
    job=catalog.claim(db)
    if not job:return None
    with db:
        db.execute('INSERT INTO federation_dispatch VALUES(?,?,?,?,?)',(job['id'],job['lease'],provider,worker,time.time()))
    return job

def verify(db, provider, worker, job):
    row=db.execute('SELECT 1 FROM federation_dispatch d JOIN jobs j ON j.id=d.job_id AND j.lease=d.lease JOIN federation_quota q ON q.provider=d.provider JOIN recordings r ON r.id=j.recording JOIN sources s ON s.id=r.source_id WHERE d.job_id=? AND d.lease=? AND d.provider=? AND d.worker=? AND j.state=\'running\' AND j.expires>? AND q.expires>? AND q.zero_overage=1 AND r.process=1 AND coalesce(s.manifest_status,\'\') NOT IN (\'blocked\',\'waiting\')',(job['id'],job['lease'],provider,worker,time.time(),time.time())).fetchone()
    if not row:raise ValueError('dispatch no longer authorized')

def heartbeat(db,provider,worker,job):
    verify(db,provider,worker,job)
    return catalog.renew(db,job)
