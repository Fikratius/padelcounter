"""Build a self-contained private CPU notebook from an explicit list of source files."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'benchmark/plai_blind/activity.py', 'benchmark/plai_blind/replay.py',
    'benchmark/plai_blind/verify.py', 'benchmark/plai_flow/activity.py', 'benchmark/plai_flow/learned.py',
    'benchmark/plai_flow/__main__.py', 'benchmark/plai_input/intake.py',
    'benchmark/plai_crossfit/motion.py', 'benchmark/plai_review/audit.py',
    'benchmark/source_vision/plai_geometry_experimental.json',
    'benchmark/wpt_rallies/motion_features.py', 'benchmark/wpt_rallies/weights/context.json',
    'swoosh500/scoreboard_rules.py', 'swoosh500/scoreboard_transitions.py',
    'swoosh500/screen.py', 'swoosh500/plai_silent.py'
)


def bundle():
    buf = BytesIO()
    files = {p:(ROOT/p).read_bytes() for p in FILES}
    for path in FILES:
        for parent in Path(path).parents:
            if parent != Path('.'):
                files[str(parent/'__init__.py')] = b''
    with zipfile.ZipFile(buf,'w') as z:
        for path, raw in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(path), raw, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def build():
    raw = bundle()
    data = '\n'.join(textwrap.wrap(base64.b64encode(raw).decode(), 100))
    code = f'''# SWOOSH PLAI Silent Cycle | private Kaggle CPU only | input: SWOOSH PLAI Ten V3
import base64, hashlib, io, os, pathlib, subprocess, sys, tempfile, zipfile
payload = base64.b64decode("""
{data}
""")
if hashlib.sha256(payload).hexdigest() != "{hashlib.sha256(raw).hexdigest()}":
    raise ValueError("incomplete notebook")
print("SWOOSH silent CPU", hashlib.sha256(payload).hexdigest(), flush=True)
'''
    run = '''# Only video frames are decoded. Outputs are derived files in silent/.
with tempfile.TemporaryDirectory() as code_dir:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(code_dir)
    proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", "swoosh500.plai_silent"],
                            cwd=code_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    if proc.wait():
        raise RuntimeError("PLAI cycle failed")
'''
    cells = [dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                  source=src.splitlines(True)) for src in (code, run)]
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', name='python3',
                                                           language='python')), nbformat=4,nbformat_minor=4)


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(build()))
