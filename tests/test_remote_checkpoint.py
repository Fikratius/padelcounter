import hashlib
import tempfile
import unittest
from pathlib import Path
from swoosh500.checkpoint_transfer import publish
from swoosh500.remote_checkpoint import upload,download

class Store:
    def __init__(self): self.data={}
    def put(self,k,v):
        if k in self.data and self.data[k]!=v: raise ValueError("conflict")
        self.data[k]=v
    def get(self,k): return self.data[k]

class RemoteTest(unittest.TestCase):
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"src"; src.mkdir()
            a=[]
            for role in ("weights","optimizer","scheduler","rng","data_cursor"):
                data=role.encode(); (src/role).write_bytes(data)
                a.append(dict(name=role,role=role,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            r=dict(kind="checkpoint",schema_version=1,code_commit="a"*40,config_sha256="b"*64,environment_sha256="c"*64,dataset_id="d"*64,global_step=2,artifacts=a)
            first=Path(tmp)/"kaggle"; second=Path(tmp)/"modal"
            ident=publish(first,r,src); store=Store()
            self.assertEqual(upload(store,first,r),ident)
            self.assertEqual(download(store,second,ident),r)
            store.data["checkpoints/"+ident+"/weights"]=b"corrupt"
            with self.assertRaises(ValueError): download(store,Path(tmp)/"bad",ident)
