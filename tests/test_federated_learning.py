import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from swoosh500.federated_learning import remote_handler

class Store:
    def __init__(self): self.data={}
    def put(self,k,v): self.data[k]=v
    def get(self,k): return self.data[k]

class FederatedTest(unittest.TestCase):
    def test_independent_provider_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=root/"src"; src.mkdir()
            store=Store()
            artifacts=[]
            for role in ("weights","optimizer","scheduler","rng","data_cursor"):
                data=role.encode(); (src/role).write_bytes(data)
                artifacts.append(dict(name=role,role=role,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            base=dict(kind="checkpoint",schema_version=1,code_commit="a"*40,config_sha256="b"*64,environment_sha256="c"*64,dataset_id="d"*64,artifacts=artifacts)
            permit=lambda p,j:dict(max_charge_usd=0,overage_blocked=True,expires=time.time()+60)
            job=dict(dataset_id="d"*64)
            lost=threading.Event()
            first=remote_handler(root/"kaggle",store,lambda j,r,l:(dict(base,global_step=2),src),permit,"kaggle")(job,lost)
            def resume(j,r,l):
                self.assertEqual((r/"weights").read_bytes(),b"weights")
                return dict(base,global_step=4,parents=[first["checkpoint_id"]]),src
            second=remote_handler(root/"modal",store,resume,permit,"modal")(dict(job,checkpoint_id=first["checkpoint_id"]),lost)
            self.assertEqual(second["checkpoint"]["global_step"],4)
            self.assertIn("checkpoints/"+second["checkpoint_id"]+"/manifest.json",store.data)
