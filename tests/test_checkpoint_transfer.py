import hashlib
import tempfile
import unittest
from pathlib import Path
from swoosh500.checkpoint_transfer import publish, verify

class TransferTest(unittest.TestCase):
    def test_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"source"
            src.mkdir()
            root = Path(tmp)/"shared"
            artifacts = []
            for role in ("weights","optimizer","scheduler","rng","data_cursor"):
                data = role.encode()
                (src/role).write_bytes(data)
                artifacts.append(dict(name=role,role=role,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            record = dict(kind="checkpoint",schema_version=1,code_commit="a"*40,config_sha256="b"*64,environment_sha256="c"*64,dataset_id="d"*64,global_step=2,artifacts=artifacts)
            ident = publish(root,record,src)
            self.assertEqual(publish(root,record,src),ident)
            self.assertEqual(verify(root,record),ident)
            (root/ident/"weights").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify(root,record)
