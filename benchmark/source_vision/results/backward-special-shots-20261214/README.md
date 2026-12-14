# User review and special padel shot coverage
2026-12-14. Fixed 2+2 under-net virtual camera architecture unchanged.
See user-review.json and REVIEW.md for independent human descriptions.
These are not new sensor observations. Historic winner inventory remains
unchanged for reproducibility; point 22's old winner is disputed and must
not be used as independently confirmed truth.

Rule audit: FIP 2026 6–9, 12–16. Existing rule engine handles direct
opponent glass, contrapared, double wall, own ground/mesh, legal bounce
then mesh, exits with outside authorization, partner/body contacts and
service attempt logic. Explicit verified corner now counts as a bounce.
Bounded service-contact line classifier and competing order helper are
advisory; they do not supply independent sensor facts.
21 rally scenarios, 9 boundary checks, 5 service cases and match attempt
transitions pass; previous 26 rally, 23 service, 15 match-intelligence
scenarios pass. Six rapid surface controls, IMM, MHT, event-history and
full replay report regression pass.

Point 22: inspect original Panasonic overview and 40ms samples around
00:06:33–00:06:34. Both cameras' original selected image tracks
(36 Panasonic, 44 GoPro) fit three constrained impact models, no user
outcome used in fit. Nominal joint-calibration held-out RMS: floor-first
16.160 px, glass-first 11.972 px, corner 16.342 px. Glass-first estimate
393.380s wall at z=0.606m, 393.4572s floor; +16ms clock perturbation
floor-first 12.255 vs glass-first 12.945. High residuals and non-unique
order; no confirmed winner. Simplified normal impulses neglect spin
and friction, and camera calibration/clock are not certified.

Rapid transitions experiment: retain distinct physical surfaces within
90ms, suppress same surface. This enables close floor/glass and double
wall contacts across integration substeps. No claim of simultaneous
impact, no mesh or exit physics implemented here. Flag:
SWOOSH_RAPID_SURFACES=1. Full replay using same 39027 archived source
pairs, 27912 ray frames, 11894 stereo frames; 219402 frames completed.
Selected positions 9156 -> 9164, leading events 652 -> 642, unique
window candidates 1727 -> 1666, no new confirmed points. Point 22
diagnostic local counts unchanged. Score null, not 0:0.
Experimental flag remains off by default. Need independently measured
court topology, floor/glass contact order, serve-line contact bounds,
near-net racket, mesh and exits, verified roster and full match reference.
