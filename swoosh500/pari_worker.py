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
    if job.get("mode") != "pari_archived_regression":
        raise ValueError("unsupported source: fresh video needs independent calibration")
    with tempfile.TemporaryDirectory(prefix="pari-cloud-") as tmp:
        out = Path(tmp) / "result"
        if lost.is_set():
            raise RuntimeError("lease lost")
        proc = subprocess.Popen([sys.executable, str(BENCH / "run_rig_pari.py"),
                                 "--out", str(out)], cwd=REPO)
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
        return dict(mode="pari_archived_regression", report=report,
                    prediction=prediction, scoreCertified=False,
                    trainingPerformed=False, promotion_eligible=False)
