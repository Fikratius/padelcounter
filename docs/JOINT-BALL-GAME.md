# Joint Ball & Game Hypothesis Engine V1

This advisory integration associates a Persistent Game State gap choice with physical path hypotheses covering the same interval and conditionally associated ball ID. Each game choice retains its pre-gap point, ball, receiving side and stable team mapping.

The existing FIP rally judge evaluates private counterfactual physical paths for each supplied initial bounce/crossing state. Unknown racket legality, missing provenance, conflicting identity, unavailable events, missing context or post-terminal events leave the result unknown. Physical candidates never become verified sensor facts. The engine returns conditional support and reverse feedback to the physical paths; neither is a hard pruning decision. All game alternatives remain, including unsupported ones. Multiple correlated paths do not count as repeated independent evidence: support is counted per gap. No probability calibration is claimed. A joint-pair budget of 4096 defaults to review rather than silently dropping histories.

Replay integration:
node benchmark/source_vision/latest_mht_score.js ARCHIVE PLAYERS OUTPUT [JOINT_INPUT_JSON]
Optional input must contain config, events and physicalGroups. Each group has gapId and paths. Each path declares id, source:physical_hypothesis, confirmed:false, scoreEligible:false, ballId, association:conditional_same_ball, start/end/readyAt, observationIds, coverageHypothesis:true, initialStates [{bounces,crossed}], and chronological candidate events with kind,t,readyAt,side,ballId,confirmed:false,observationIds (legalContact for racket when modeled). Candidate observation IDs are checked against the archive frame journal before joining. This verifies membership/availability only, not whether the ball association or event is correct.

The current archived replay still lacks an independently verified roster/start and automatically generated normalized game and physical gap-path inputs. Without the optional input, joint-ball-game.json explicitly reports blocked. The next implementation must generate aligned gap paths automatically from continuous MHT tracks and independent ball/serve observations. Reverse feedback is returned as diagnostics, not yet fed into MHT ranking. No real-match score, accuracy improvement, or complete physical coverage is claimed.

Tests: node tests/joint-ball-game.test.js and node tests/persistent-game-state.test.js. Both committed suites passed in a JavaScript isolate with original repository rule engines. Native CI and full archived match replay not verified. Geometry and main unchanged.
