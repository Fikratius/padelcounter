# Unified SWOOSH experimental build

Build: `python3 tools/build.py --v2`. Open `dist/SWOOSH-v2.html`. The legacy build remains unchanged.

## One entry point

`engine/index.js` exports `runSwoosh`, also available as `globalThis.SWOOSHCore` in the offline HTML. The default path is virtual optical packets → calibrated stereo rays → optical tracking, monocular gap diagnostics, serve/player/racket/net candidates → bounded MHT V2 → advisory physical contacts → verified-event FIP adapter. The adaptive MHT is an explicitly selectable experiment. The legacy optical verdict is separate, not an FIP verdict. No automatic match score is created from archive clips.

Coordinates: optical signed longitudinal x and transverse y map to MHT [y+5,x+10,z]. External source stereo frames already use width/length/height [0..10,0..20,z]. Do not merge them with virtual optical packets. For offline source import, use `python3 benchmark/export-stereo-candidates.py ARCHIVE_PILOT 12 clip12.json`, then import JSON in the panel and select clip 12. The exporter uses motion ranking and fixed archived offsets, not manual labels; a conservative 80 ms source delay is added to MHT readiness.

Optional API inputs: observed player/racket/serve context, source frames, recovery audit, occlusion queries, independently verified event coverage and witnesses. FIP receives only caller-certified witness facts supported by MHT. The witness generator from actual sensor images, complete coverage certification, team identity, and automatic live match scoring are NOT implemented. FIP service facts are externally supplied. The UI provides none of these trusted facts. Provisional candidate contacts may join different hypotheses and must not be used as evidence. The offline source recovery and occlusion-envelope diagnostics are opt-in, not scoring inputs.

## Tests and limitations

CI runs component tests, Python metric tests, legacy regression, unified browser build and mock-DOM UI tests. A CI upload of the build is available only when checks pass. See `benchmark/stereo-mht-ab-summary.json`, `benchmark/panasonic-latest-ab-results.json` and `benchmark/fip-mht-stress-100k-results.json` for prior development results. They are not new independent match accuracy measurements. The original Panasonic MP4, neural weights, complete reference and target device are not included. No pixel-level or hardware inference is implied. The batch replay stores full episode history; streaming device integration is future work.
