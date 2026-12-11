# Panasonic player–ball fusion experiment

Reproduced from the recovered continuous checkpoint and player coordinate CSV. Run:

```sh
python benchmark/swoosh_fusion_benchmark.py /path/to/recovered /path/to/player-coordinates.csv /tmp/fusion-results.json
```

Inputs are external research artifacts, not bundled: recovered/SWOOSH/research/padelvic-pilot/bulk/track.json; recovered/real24/run.json and track chunk JSONs; player coordinates CSV. Respect PADELVIC research-use restrictions. The original MP4 and the recovered continuous HTML are not included in this commit.

The archived experiment covers a 4388-second clock with 8477 ball-track candidates and 17208 player position rows. Player coverage is sparse; 82.1% of position rows are interpolated. Results: ball-only 75 candidates, 2/4 approximate manual matches; causal fusion and strict causal fusion 0; retrospective and strict retrospective fusion 5 candidates each, 2/4 matches. Four approximate manual reference times (64, 67, 104, 112 seconds), tolerance 1.5 seconds, not complete truth. No precision, legal serve, point award or full score claims. Retrospective position window 0.5 seconds requires delayed confirmation. Candidate rows across modes repeat and are not unique attempts.

Next: continuous four-player tracking, temporal pose/action recognition, delayed event confirmation, common held-out model comparison, independently annotated full match. Do not feed candidate attempts or reference labels directly into scoring. Model inference and full original video replay remain outstanding.
