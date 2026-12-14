# Ball identity and racket evidence — stage 3

Standalone streaming audit of completed original stereo fusion and both merged CNN scored archives. It uses exact pixel/frame matches, same-camera 32-D crop embeddings, score margins against all distinct stored candidates, bounded displacement and adjacent observed frames. Candidate-ball segment IDs are provisional and stop on ambiguity, weak appearance, missing evidence, gaps or incompatible motion. No linking across occlusion is certified and CNN scores are not calibrated probabilities. No cross-camera descriptor comparison.

Racket impulse: seven original stereo samples, independent gravity-corrected pre/post arcs, interior location, change of velocity. A racket-supported candidate additionally needs unique racket-head pixel segments in both original images at the exact matched frames, same observed player identity. Optional racket inputs are gzip JSONL {frame,rackets:[{observed:true,source:"original_racket_pixels",playerId,proof,a:[u,v],b:[u,v],pixelError}]} in calibrated pixel coordinates. They must come from an actual independent observation producer. Existing HOG player boxes are not racket measurements. No automatic racket pixel detector or legality classifier is introduced. All outputs remain unconfirmed; synthetic tests do not establish accuracy.

Run after fusion, using existing local outputs:
```sh
node benchmark/source_vision/ball_racket_audit.js FUSION_DIR PANASONIC_TRACK_DIR GOPRO_TRACK_DIR OUTPUT_DIR
# optionally append PANASONIC_RACKETS.jsonl.gz GOPRO_RACKETS.jsonl.gz
```
Both *-scored.jsonl.gz files are created by full_neural_tracks.py; old CI final tracks artifact excludes them. Preserve them on the Mac or reconstruct the merged files from saved inference shards; no CNN inference rerun needed. Output ball-racket-evidence.json includes identity segments, reasons, racket candidates, availability of actual racket inputs. It does not award points or change source tracker/geometry. Next: validate independent original-image racket detections and ball identity on held-out clips, including occlusions, reflections and competing balls; only then implement verified observation producer.
