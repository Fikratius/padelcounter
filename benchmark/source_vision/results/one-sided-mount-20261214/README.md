# Corrected one-sided SWOOSH mount — 2026-12-14

User-confirmed topology: one enclosure fixed on one side of the net
below the white tape. Two cameras look directly onto the housing-side
half; two look through the mesh to the other half. All four entrance
pupils lie on the same side of the net plane. Not a proposed mechanical
redesign. Existing nominal 12cm baseline, 76cm height, +/-25deg yaw,
110x90deg FOV and 1280x800 resolution retained. Actual pupil offsets
unknown: nearest pair assumed 15mm from net, direct pair 75mm from net.
The 47mm mesh pitch and 3.2mm thread diameter are legacy assumptions,
not certified FIP dimensions or measured hardware. No housing
occlusion, net deformation, focus/blur, or real sensor imagery.
In particular, projecting the center of a partially visible ball is
optimistic. Real net optical masks and camera calibration remain open.

Latest full replay and continuous direct-ray audit default to
SWOOSH_MOUNT_SIDE=1; -1 mirrors the complete enclosure, 0 reproduces
historical symmetric fixtures. Gap/depth are configurable in metres.
MHT and net bridge use corresponding per-run origins and reject rays
from a mismatching geometry. Legacy HTML and older standalone optical
diagnostics are retained for historical reproduction only. Previous
symmetric mounting optimization, including 88/104 at net, is not valid
as a one-sided design recommendation.

Ideal trajectory A/B: same 1449 samples, 12 fixtures, 50Hz. Old any
1116, stereo 697, contact any 214/363, blind .70s. Mount +: 1258,
790, 284/363, .46s; mount -: 1252, 800, 285/363, .46s. Both
still 0/104 at exact near-net contact grid with these nominal offsets
and unchanged yaw. Separate eight-rally test: old 22/30 contact
candidates, 3/8 conditional winners; +24/30, 4/8; -26/30, 6/8.
No wrong conditional winners, one false candidate in minus lane.
Service context is supplied in synthetic test, not independently
recognized. Sensitivity over 54 assumed geometry/mesh phase settings:
805–1263/1449 any, 453–792 stereo, .46–1.22s blind intervals.
Not a choice of real hardware or measured performance.

Full 07 same 219402 frames / 39262 source observations in all three
runs. Old 28080 ray frames,11951 two-ray frames,9211 selected;
+31161,14069,10464; -31684,14295,10570. Zero verified points, score
null in all. Near-net source positions (within 1m) 4884; any rays
2131 old,2061 plus,2151 minus; two-ray frames 133,115,96 respectively.
Thus aggregate gains do NOT mean near-net stereo improved. Side
census retains separate direct/through-net observations; source
distribution across halves is unequal, do not interpret as true
camera detection rates. Both full runs use same source archive,
same player journal, no human reference outcomes in inference.
Direct ray serve A/B is a separate offline analysis of the same
source clock, not a confirmed serve or independent winner.
No change to the scoring verification gate.
