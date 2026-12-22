"""Post-inference evaluation using the existing PARI comparator.
Run separately from inference. Expected hashes must be registered before evaluation.
This adapter supports fixed team mapping within a clip, not full-match side changes.
"""
import argparse, csv, hashlib, io, json
from pathlib import Path
from check_rig_pari import compare

def evaluate(prediction, reference, prediction_sha, reference_sha):
    p=prediction.read_bytes()
    r=reference.read_bytes()
    if hashlib.sha256(p).hexdigest()!=prediction_sha:
        raise ValueError("prediction hash mismatch")
    if hashlib.sha256(r).hexdigest()!=reference_sha:
        raise ValueError("reference hash mismatch")
    report=compare(json.loads(p),csv.DictReader(io.StringIO(r.decode("utf-8-sig"),newline="")))
    report.update(predictionSha256=prediction_sha,referenceSha256=reference_sha,
                  certified=False,scope="fixed-team-map clip",referenceSource="external scoreboard ledger")
    return report

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("prediction","reference","output"): a.add_argument(n,type=Path)
    a.add_argument("--prediction-sha",required=True)
    a.add_argument("--reference-sha",required=True)
    x=a.parse_args()
    if x.output.resolve() in (x.prediction.resolve(),x.reference.resolve()): a.error("separate output required")
    result=evaluate(x.prediction,x.reference,x.prediction_sha,x.reference_sha)
    x.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
