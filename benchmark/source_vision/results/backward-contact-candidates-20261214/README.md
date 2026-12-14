# Backward validation: 04 -> 03 -> 02 -> 07
2026-12-14. Diagnostic only. Fixed SWOOSH 2+2 under-net geometry.

Surface competition uses two approximate source calibrations and three clock
perturbations, with interleaved original-image samples held out from fitting.
Point 12 and 52 are consistent with net contact, point 36 with near end-glass
contact using the joint calibration. Unconstrained kinks fit equally well or
better; legacy calibration yields different surface interpretations in 36.
No contact is verified.

Source gap A/B on every frame: 1517 short missing-frame spans retained under
same local pair IDs, 1 -> 3 advisory racket impulses, zero verified contacts.
Default strict audit unchanged. No missing pixels fabricated.

02: raw archived candidate bank includes 192/201 historical marks (15 px).
Selected 2D tracks include 146/201. Existing refusion selects 62/201.
Two target windows (10,20) produced 45 additional source pairs, but 10
additional marked observations were wrong; correct count did not increase.
Reject this replay as an improvement. The full experimental run processed
219402 frames, source pairs 38988, virtual ray frames 27922, stereo 11883,
selected MHT frames 9158, score unknown, zero confirmed points.
The score and referee decisions were unchanged.

Funnel audit: 58/62 marks present in generated 2D tracklets; at cap 64,
4/62 have a matching stereo hypothesis and 0/62 selected. At cap 256,
27/62 have a matching stereo hypothesis and 18/62 selected, with 8 wrong,
36 missing. Same historical development windows: not a held-out match.
Increasing cap alone is insufficient. Need stronger joint association,
candidate-level learned ranking, and uncertainty/abstention. Keep prior
refusion as experimental baseline. No complete independent score reference.

Reproduction: surface_competition_audit.py, source_gap_ab.js,
terminal_candidate_refusion.py, candidate_funnel_audit.py and
refusion_mark_audit.py. New tests are in benchmark/source_vision and tests/.
