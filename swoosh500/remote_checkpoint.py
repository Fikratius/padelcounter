"""Private object storage transport; credentials are supplied by cloud workers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from .checkpoint_transfer import publish, verify
from .learning_registry import manifest_id

class SupabaseObjects:
    def __init__(self, url, token, bucket, session=None):
        import requests
        if not url.startswith("https://") or not token or not bucket:
            raise ValueError("private storage configuration required")
        self.base=url.rstrip("/")+"/storage/v1/object"
        self.bucket=quote(bucket,safe="")
        self.headers={"Authorization":"Bearer "+token,"apikey":token}
        self.session=session or requests.Session()
    def url(self,key,read=False):
        return self.base+("/authenticated" if read else "")+"/"+self.bucket+"/"+quote(key,safe="/")
    def put(self,key,data):
        r=self.session.post(self.url(key),headers={**self.headers,"x-upsert":"false","Content-Type":"application/octet-stream"},data=data,timeout=60)
        if r.status_code==409:
            if self.get(key)!=data:
                raise ValueError("immutable object conflict")
        else:
            r.raise_for_status()
    def get(self,key):
        r=self.session.get(self.url(key,True),headers=self.headers,timeout=60)
        r.raise_for_status()
        return r.content

def upload(store,root,record):
    ident=verify(root,record)
    prefix="checkpoints/"+ident+"/"
    for a in record["artifacts"]:
        store.put(prefix+a["name"],(Path(root)/ident/a["name"]).read_bytes())
    store.put(prefix+"manifest.json",json.dumps(record,sort_keys=True).encode())
    return ident

def download(store,root,ident):
    if len(ident)!=64 or any(c not in "0123456789abcdef" for c in ident):
        raise ValueError("invalid checkpoint id")
    prefix="checkpoints/"+ident+"/"
    record=json.loads(store.get(prefix+"manifest.json"))
    if manifest_id(record)!=ident or record["kind"]!="checkpoint":
        raise ValueError("manifest mismatch")
    with TemporaryDirectory() as tmp:
        for a in record["artifacts"]:
            (Path(tmp)/a["name"]).write_bytes(store.get(prefix+a["name"]))
        publish(root,record,tmp)
    return record
