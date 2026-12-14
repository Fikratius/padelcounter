# Nominal Score V2 — 2026-12-14

Purpose: pass the same six-point synthetic end-to-end net-drop game
with nominal SWOOSH optics, then progress to a real game. Four cameras
2+2 in a single one-sided under-tape housing; all parameters unchanged.
No changes to reference winners, authored game trajectories, physical
scoring rules, ordinary certified journal, or physical setup.

## Observation bottleneck
For the exact previous six-point control, nominal qualified projection
gives 94 stereo, 72 mono and 62 blind frames (228 source frames).
All six late floor samples are absent. On the through-mesh half
of mount +1, four consecutive mono post-contact bearings remain
at 1.46, 1.48, 1.50 and 1.52 seconds of each repeated fragment.
On the direct-view half, no post-contact bearings in this fixture.
This is the nominal projection model, not actual camera performance.

## New experimental suffix fit
mono-net-drop.js uses 8+ contiguous pre-contact frames including
3+ stereo, 4+ post-contact frames, 80–360ms blind interval, gravity
arcs jointly fit to rays with fixed net plane; free/kink alternatives,
held-out frames, leave-one-post-time-out, temporal-fit competition,
short extrapolation to floor. All uncertainty bounds heuristic.
No 3D measurement manufactured from mono; projected floor explicitly
unobserved. Example: contact 1.23895s, projected floor 1.55724s,
last measured ray 1.52s, 37ms extrapolation, 4 leave-out fits agree
within ~2mm in this idealized repeated fixture. This is not a calibrated
accuracy estimate or proof of ball identity and all possible contacts.

Opt-in monoNetDrop inside automatic-score-flow. Trigger when fourth
post-gap frame arrives, not only regular 100ms scan. Contradictory
opposite-half bearings or new inconsistent late mono bearings veto.
Output video_estimate with floorWitness null and projectedFloor
explicitly marked unobserved, never confirmed or scoreEligible.
No estimate on complete blindness or mere disappearance.
Estimated scoreboard freezes at first unresolved episode; no later
estimates silently repair missing point. Ordinary verified-input
journal and strict referee unaffected.

## Identical game A/B
- Ideal rays: 6/6 correct conditional winners, game completed.
- Prior nominal optics: 0/6, six reviews.
- Nominal + new mono suffix: 4/6 correct conditional winners (points
  1,3,5,6), two unresolved (2,4). One point actually credited to
  estimated display, 0–15 then frozen. No full game.
These are repeated deterministic development trajectories, not a held-out
test set. Mirrored mount control recovers the corresponding opposite half
but is not a second rig used to combine scores.
Tests reject missing post sample, completely blind suffix, free-flight
control. Synthetic ideal game, mixed winners, gap freeze, ordinary
journal, side changes and existing live-runtime tests passed.

## Full 07 real archive
219402 frames / 4388.04s, nominal one-sided projection of imperfect
external-camera source reconstruction, 350ms assumed playout.
Reference-free full integrated replay: 39 exchange-start candidates,
216 local scans, zero net or mono fits, zero estimates, 39 reviews,
unknown initial teams and start, confirmed score null. 100.27s replay
on MacBook, push CPU p95 2.77ms, p99 6.02ms; excludes actual image
inference/network/display. No new decoding of source images.
Separate retrospective audit: 47 deduplicated historical MHT net
proposal seeds, zero mono fits. Four reference-seeded windows:
#2 34 source/13 ray/9 stereo, #12 47/25/16, #20 46/29/0,
#52 43/32/19. All fail contiguous pre/post evidence requirements.
These counts use wider windows than the earlier clipped-point report.
Reference labels loaded only after blind scan; diagnostic not autonomous.
No full independent score. All 8 historical outcomes still unscored.
Do not infer physical hardware quality from virtual rays.

Reproduce tests/mono-net-drop.test.js, auto_game_optics_ab.js,
live_runtime_replay.js <archive> <players> <output> optimistic mono,
mono_net_suffix_audit.js. Real full game criterion remains unmet.
Next priority: recover decisive raw observation suffix and test physical
nominal FOV on a real device; no further referee rule expansion.
