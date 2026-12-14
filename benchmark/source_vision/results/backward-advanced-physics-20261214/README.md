# Unified padel physics V1 and scoring acceptance
2026-12-14. Fixed 2+2 under-net virtual camera architecture unchanged.
This is experimental physical tracking, not actual B0224 imagery or
verified scoring. No manual outcome used in search or inference.

The optional unified engine models air drag and a bounded Magnus-force
prior, five spin hypotheses, frictional tangential impulses at glass,
mesh, ground and net, restitution variants, spin exchange at impact,
and up to two distinct contacts per integration step. All engineering
parameters are assumed, not measured for this ball or court. Covariance
inflation is approximate; no spin or aerodynamic calibration. Preserve
recent ordered impact paths rather than only the last event.

Out-of-court: bounded exterior position envelope; above-enclosure exit,
explicit surveyed door clearance, reentry and exterior floor dynamics.
No actual door survey supplied; no exit through an unknown opening is
certified. The final optional courtGeometry and racketContext plumbing
has synthetic tests; the real replay has neither surveyed door geometry
nor independent racket-head observations. Nominal stepped/full surfaces
are alternatives. No full outside player tracking or measured outside
return validated. Simultaneous corner remains a competing hypothesis,
not automatic classification from uncertain ordering.

Physical-path interpreter evaluates counterfactual same-ball event
sequences and labels special-shot candidates; no witness manufactured.
Line adapter in verified service facts uses measured contact bounds,
position and timing error and surveyed outer painted edges; uncertified
geometry, straddling a line or conflicting facts return review.
All service and special-shot rule tests pass. A synthetic verified-input
match executes 48 points, 12 games, two sets (6:0,6:0), side changes
and serving order. Removing a necessary service fact blocks final score.
This is NOT a result from the actual recording.

Full A/B using same source and player journals (219402 frames):
old topology 9166 selected, 630 leading events, 1638 unique candidates;
initial advanced 8867 selected, 538 leading events, 1908 candidates;
revised advanced 8868 selected, 540 leading events, 1924 candidates.
39027 source pairs, 27912 virtual ray frames, 11894 stereo frames
unchanged. Both new full runs completed. No improvement in adjudication:
manual broad window candidate-kind presence 2/12 old vs 1/12 revised.
These intervals can include unrelated contacts; not accuracy.
All full runs have zero verified contacts, serves and points; score null.
Keep prior model as default; advanced option SWOOSH_ADVANCED_PHYSICS=1
remains experimental.

Saved revised journal contains 643 quantized ordered hypotheses,
133 floor->glass, 51 glass->floor, 16 floor->fence, 6 fence->floor
and one exterior exit hypothesis. None is a verified contact or point.
Conditional net/own-side fall proposal audit yields zero accepted
proposals on both baseline and advanced. The journal's selected stereo
observations are too sparse to establish required event context.

Event support aggregation fixes a candidate extraction issue:
states agreeing on one local contact contribute a fraction of the
alternative-state population, not independent evidence. Offline replay
of revised archived MHT paths 1901 -> 2769 advisory event candidates
(73 -> 231 net, 20 -> 37 fence, 136 -> 246 wall, 1672 -> 2254 ground,
0 -> 1 exit). Coarse manual-window kind presence 1 -> 3/12 in this IMM
only lane. No accuracy or score certified. SWOOSH_EVENT_SUPPORT=1
optional. Last event normalization, optional geometry/racket plumbing
and aggregation tested with regressions and saved-journal extraction;
not another full MHT replay after those edits.

Score readiness: 9745 player observations, 1296 full formations;
8284/9744 sampling intervals >350ms, roster unverified, 0 serve attempts,
0 verified events. Only 8868/219402 selected positions in revised
experiment (~4.04%); independent reference incomplete. Further physical
complexity alone cannot overcome insufficient original and virtual
observations. Prioritize automatic measured ball and player continuity,
serve and contact evidence, then verified end-to-end referee scoring.
Do not inject human labels or claim official 0:0.
