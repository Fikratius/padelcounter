import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from swoosh500.cloud_learning_stage import learning_handler

class LearningStageTest(unittest.TestCase):
    def test_handoff_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"shared"
            src=Path(tmp)/"source"
            src.mkdir()
            artifacts=[]
            for role in ("weights","optimizer","scheduler","rng","data_cursor"):
                data=role.encode()
                (src/role).write_bytes(data)
                artifacts.append(dict(name=role,role=role,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            base=dict(kind="checkpoint",schema_version=1,code_commit="a"*40,config_sha256="b"*64,environment_sha256="c"*64,dataset_id="d"*64,artifacts=artifacts)
            permit=lambda p,j:dict(max_charge_usd=0,overage_blocked=True,expires=time.time()+60)
            job=dict(dataset_id="d"*64)
            lost=threading.Event()
            first=learning_handler(root,lambda j,r,l:(dict(base,global_step=2),src),permit,"kaggle")(job,lost)
            def resume(j,r,l):
                self.assertEqual(r.name,first["checkpoint_id"])
                return dict(base,global_step=4,parents=[first["checkpoint_id"]]),src
            second=learning_handler(root,resume,permit,"modal")(dict(job,checkpoint=first["checkpoint"]),lost)
            self.assertEqual(second["checkpoint"]["global_step"],4)
            self.assertFalse(second["promotion_eligible"])
            with self.assertRaises(PermissionError):
                learning_handler(root,resume,lambda p,j:{}, "modal")(job,lost)
