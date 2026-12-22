"""Reproduce the PARI development game. Run the ledger check in a separate process."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parents[1]
FIXTURE = BENCH / "results" / "rig-pari-20261218"


def run(*cmd):
    subprocess.run([str(x) for x in cmd], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory, default is a unique temporary directory")
    parser.add_argument("--video", type=Path, help="full original PARI 8 Marta MP4 for fresh ball extraction")
    parser.add_argument("--clip", type=Path, help="masked 960x540 game clip for the optional HTML replay")
    parser.add_argument("--pose", type=Path, help="local YOLO pose checkpoint to re-detect feet from --clip")
    parser.add_argument("--mount", type=int, choices=[-1, 1], default=1)
    parser.add_argument("--diameter", type=float, default=2.5)
    parser.add_argument("--defer-low", action="store_true")
    parser.add_argument("--appearance-weights", type=Path)
    parser.add_argument("--appearance-device", default="cpu")
    args = parser.parse_args()
    if args.appearance_weights and not args.video:
        parser.error("appearance weights require fresh video extraction")
    if args.pose and not args.clip:
        parser.error("--pose requires the masked clip")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    out = args.out or Path(tempfile.mkdtemp(prefix="swoosh-"))
    print(out.resolve(), flush=True)
    scene = FIXTURE / "primary.scene.json"
    people = FIXTURE / "primary.enhanced.people.json"
    if args.video:
        pixels = out / "primary.pixels.json"
        scene = out / "primary.scene.json"
        run(sys.executable, BENCH / "court_video.py", args.video, 3740, 3850, pixels, "--visual-only",
            *(["--appearance-weights", args.appearance_weights, "--appearance-device", args.appearance_device] if args.appearance_weights else []))
        run("node", BENCH / "rig_pari_scene.js", pixels, scene)
    if args.pose:
        people = out / "primary.enhanced.people.json"
        run(sys.executable, BENCH / "rig_pari_people.py", args.clip, 3740, args.pose,
            BENCH / "rig_pari_calibration.json", people, "--silhouettes")
    run("node", BENCH / "rig_pari_replay.js", scene, people, out / "primary", args.mount, args.diameter)
    prediction = out / "primary.pred.json"
    run("node", REPO / "engine/integration/rig-game.js", out / "primary.rays.json", 0, prediction,
        *(["--defer-low"] if args.defer_low else []))
    checked = out / "primary.check.json"
    run(sys.executable, BENCH / "check_rig_pari.py", prediction, FIXTURE / "score_events.csv", checked)
    report = json.loads(checked.read_bytes())
    if not report["success"]:
        print("Incomplete game. Review", checked)
        return 1
    if args.clip:
        shutil.copyfile(args.clip, out / "primary.mp4")
        if args.video:
            # Evidence images are produced strictly after prediction and validation.
            times = [report["rows"][0]["start"] - 2] + [
                row["scoreUpdate"] + 1 for row in report["rows"]]
            for t in map(int, times):
                run("ffmpeg", "-v", "error", "-ss", t, "-i", args.video, "-frames:v", 1,
                    "-vf", "scale=1920:1080,crop=566:236:0:0", out / f"table-{t}.png")
        run(sys.executable, BENCH / "rig_pari_view/build.py", out)
        run("node", BENCH / "rig_pari_view/check.js", out / "game.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
