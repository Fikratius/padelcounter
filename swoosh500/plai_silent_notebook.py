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
    'swoosh500/screen.py', 'swoosh500/plai_silent.py', 'swoosh500/plai_score.py',
    'benchmark/plai_ball/__main__.py', 'benchmark/plai_ball/drive.py',
    'benchmark/plai_ball/partners.py', 'benchmark/plai_review/journal.py',
    'benchmark/plai_ball/ends.py', 'benchmark/plai_ball/joint.py',
    'benchmark/plai_ball/outcome.py', 'benchmark/plai_ball/pixels.py',
    'benchmark/plai_ball/rally.py', 'benchmark/plai_ball/scorecard.py',
    'benchmark/plai_ball/tempo.py', 'benchmark/plai_ball/tracks.py',
    'benchmark/plai_ball/view.py', 'benchmark/plai_review/point_audit.py',
    'benchmark/plai_review/referee.py', 'benchmark/source_vision/plai_visual.py',
    'benchmark/wpt_rallies/detector.py', 'benchmark/wpt_rallies/extract.py',
    'benchmark/wpt_rallies/rallies.py', 'benchmark/wpt_rallies/weights/detector.json',
    'benchmark/wpt_rallies/weights/side.json', 'benchmark/track_recovery/model.py',
    'benchmark/track_recovery/train.py', 'benchmark/plai_review/coverage.py',
    'swoosh500/plai_transfer.py', 'research/plai-referee-dec27/stops-152.json',
    'research/plai-referee-dec27/stops-152-extended.json',
)


def bundle(annotations=None):
    buf = BytesIO()
    files = {p:(ROOT/p).read_bytes() for p in FILES}
    if annotations is not None:
        from .plai_live_fit import SOURCES
        for stem in ('plai_display', 'plai_flight', 'plai_optics', 'plai_live', 'plai_live_fit', 'plai_live_cycle'):
            path = 'swoosh500/'+stem+'.py'
            files[path] = (ROOT/path).read_bytes()
        for source in SOURCES:
            # Explicitly strip any notes, names and out-of-scope records.
            labels = json.loads((annotations/(source+'.json')).read_text())
            rows = []
            for row in labels:
                if (row.get('kind', 'point') != 'point' or row['side'] not in ('near','far',None)
                        or type(row['t']) not in (int,float)
                        or row['confidence'] not in ('high','medium','low')):
                    raise ValueError('invalid private point label')
                rows.append({k:row[k] for k in ('t','side','confidence')})
            files['annotations/'+source+'.json'] = json.dumps(rows,allow_nan=False).encode()
    for path in FILES:
        for parent in Path(path).parents:
            if parent != Path('.'):
                files[str(parent/'__init__.py')] = b''
    with zipfile.ZipFile(buf,'w') as z:
        for path, raw in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(path), raw, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def build(annotations=None):
    raw = bundle(annotations)
    data = '\n'.join(textwrap.wrap(base64.b64encode(raw).decode(), 100))
    code = f'''# SWOOSH PLAI Silent Cycle | private Kaggle CPU only | input: SWOOSH PLAI Ten V3
import base64, hashlib, importlib.util, io, os, pathlib, subprocess, sys, tempfile, zipfile
payload = base64.b64decode("""
{data}
""")
if hashlib.sha256(payload).hexdigest() != "{hashlib.sha256(raw).hexdigest()}":
    raise ValueError("incomplete notebook")
print("SWOOSH silent CPU", hashlib.sha256(payload).hexdigest(), flush=True)
'''
    run = '''# Only video frames are decoded. Outputs are derived files in silent/.
missing = [pkg for mod, pkg in (("av", "av==19.1.0"), ("cv2", "opencv-python-headless"),
                                ("scipy", "scipy"), ("sklearn", "scikit-learn")) if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--only-binary=:all:", "--no-cache-dir", "-q", *missing],
                   check=True, timeout=180)
if importlib.util.find_spec("torch") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--only-binary=:all:", "--no-cache-dir", "-q", "torch",
                    "--index-url", "https://download.pytorch.org/whl/cpu"],
                   check=True, timeout=300)
with tempfile.TemporaryDirectory() as code_dir:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(code_dir)
    proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", "swoosh500.plai_silent", "--native"],
                            cwd=code_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1",
                                                OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""))
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    if proc.wait():
        raise RuntimeError("PLAI cycle failed")
'''
    if annotations is not None:
        # Train before any of the older methods read their post-seal diagnostics.
        marker = '    proc = subprocess.Popen'
        run = run.replace(marker, '''    subprocess.run([sys.executable, "-B", "-u", "-m", "swoosh500.plai_live_cycle",
                    "/kaggle/input", "annotations", "/kaggle/working/live"], cwd=code_dir,
                   check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1",
                                        OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""))
''' + marker)
    cells = [dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                  source=src.splitlines(True)) for src in (code, run)]
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', name='python3',
                                                           language='python')), nbformat=4,nbformat_minor=4)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--private-labels", type=Path)
    args = parser.parse_args()
    args.destination.write_text(json.dumps(build(args.private_labels)))
