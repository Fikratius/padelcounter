"""Run the existing PARI engine without replacing its optics or referee."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmark/source_vision"

def evaluate(job, lost):
    # Archived regression only. Never use fixture people for a new video.
    if job.get("mode") not in ("pari_archived_regression", "pari_fresh_regression"):
        raise ValueError("unsupported source: fresh video needs independent calibration")
    with tempfile.TemporaryDirectory(prefix="pari-cloud-") as tmp:
        out = Path(tmp) / "result"
        if lost.is_set():
            raise RuntimeError("lease lost")
        cmd = [sys.executable, str(BENCH / "run_rig_pari.py"), "--out", str(out)]
        if job["mode"] == "pari_fresh_regression":
            for key, flag in (("video_path","--video"),("clip_path","--clip"),("pose_path","--pose"),("weights_path","--appearance-weights")):
                p = Path(job[key])
                if not p.is_file():
                    raise ValueError("missing input: " + key)
                cmd.extend([flag,str(p)])
            cmd.extend(["--appearance-device",job.get("device","cpu")])
        proc = subprocess.Popen(cmd, cwd=REPO)
        try:
            while proc.poll() is None:
                if lost.wait(1):
                    raise RuntimeError("lease lost")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if proc.returncode not in (0, 1):
            raise RuntimeError("PARI pipeline failed")
        report = json.loads((out / "primary.check.json").read_text())
        prediction = json.loads((out / "primary.pred.json").read_text())
        return dict(mode=job["mode"], report=report,
                    prediction=prediction, scoreCertified=False,
                    trainingPerformed=False, promotion_eligible=False)
