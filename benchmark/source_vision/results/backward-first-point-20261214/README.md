# First-point acceptance, 2026-12-14
Targeted development clips #12 (176.5–197.5s) and #2 (21–39s).
Nomination uses previously reviewed intervals, but no winner, marked
coordinates, or terminal timestamp enters raw stereo association.
Four under-net 2+2 optics unchanged. All new outputs advisory.

Two raw stereo beam widths (24 and 48) run in overlapping short
offline windows. Require exact pair agreement and then agreement
within 2px with at least one original selected monocular observation.
Those lanes share original evidence; they are not independent sensors.
Only previously missing source rows filled. No future scoring labels
or fabricated pixels. Readiness is an offline window bound, not a
measured latency.

#12 original 245 pairs -> 325 with unfiltered agreement -> 291
filtered pairs. Historical 51 marks: 22 correct/0 wrong/29 missing
baseline; 27/2/22 unfiltered; 27/0/24 filtered. These are development
marks, not an independent holdout of the recovery policy. #2 208->274
pairs; no corresponding pixel marks, so no accuracy conclusion.
Targeted virtual #12 ray frames 156->195, stereo positions 99->110,
maximum gap 7.72->5.22s. #2 124->153 ray frames, 79->94 stereo positions,
max gap 6.72->4.70s. Independent racket proxy on original Panasonic:
one box overlap at 177.64s with red shirt; none in return and final-hit
windows. A generic tennis-racket box is not a racket-head witness.
Floor candidate 178.66s (5.995,3.845,.0325), training chi 39.71,
held-out normalized ray RMS 13.10, rejected. No physically admissible
net fit after stricter source filtering. No legal serve, last hit,
terminal, or winner independently verified.

Full 07 A/B (same player journal and old topology flags):
219402 frames completed; source 39027->39139, rays 27912->27980,
stereo 11894->11920, selected 9166->9189. Leading events 630->633,
unique candidates 1638->1648, zero confirmed points, score null.
#12 terminal +/-0.75s: rays 13->19, selected 5->6, contacts 0->0.
#2 unchanged (17 rays, 8 selected, 0 contacts). Experimental archive
kept separate. No change to production default or scoring gate.

Reproduction: first_point_recovery.py, first_point_pair_filter.py,
first_point_virtual.js (optional fifth argument filter JSON),
first_point_contact_fit.js, first_point_racket_probe.py,
first_point_export.py, latest_mht_score.js. Synthetic floor and net
ray-fit controls and existing referee tests pass. No generalization
claim. Next evidence needed: ball identity across multi-second gaps,
actual racket head association, near-net ray coverage and terminal
order. First autonomous point not achieved.
