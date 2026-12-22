"""Shared restricted PostgreSQL queue client; no provider credentials in code."""
import json
import psycopg
from psycopg.rows import dict_row

class Queue:
    def __init__(self, worker):
        if worker not in ("modal-01","kaggle-01"):
            raise ValueError("unknown worker")
        self.worker=worker
    def call(self,sql,args):
        with psycopg.connect(connect_timeout=15,row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(sql,args)
                return cur.fetchone()
    def claim(self):
        return self.call("SELECT * FROM swoosh.claim_job(%s)",(self.worker,))
    def heartbeat(self,job):
        return self.call("SELECT swoosh.heartbeat(%s,%s) AS ok",(job["id"],job["lease_token"]))["ok"]
    def complete(self,job,result):
        return self.call("SELECT swoosh.complete_job(%s,%s,%s::jsonb) AS ok",(job["id"],job["lease_token"],json.dumps(result,allow_nan=False)))["ok"]
    def fail(self,job,error):
        return self.call("SELECT swoosh.fail_job(%s,%s,%s) AS ok",(job["id"],job["lease_token"],str(error)[:4000]))["ok"]
