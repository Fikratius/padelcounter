# Persistent Game State V1

This advisory module reuses the existing match rules engine. It maintains an append-only event journal, replays in acquisition time with an explicit availability cutoff, and keeps alternative histories across observation gaps. It does not award official points.

Input contract: verified roster, initial service order and match start; stable team IDs; normalized independently adjudicated engine events with id, t, readyAt, confirmed:true, source:independent_verified_sensor and proof. This is a contract, not an automatic sensor certification. The module ignores unconfirmed ordinary candidates.

At a gap during a live rally, the four modeled histories are: still live with even or odd parity of unobserved legal returns, team 0 won the point, team 1 won the point. The two live histories represent one scoreboard outcome. A certified single-live-rally bound is needed to treat these alternatives as exhaustive for the scoreboard; otherwise the module preserves an explicit unknown residual. Gaps during service/pause, missing side mapping, and hypothesis budget overflow require review. The branch limit defaults to 64; overflow is not resolved by arbitrary ranking. Hypothetical events are private counterfactual engine transitions and never appear as verified sensor events.

Later verified serves, side maps and adjudicated transitions exclude incompatible modeled histories. Independent gap constraints can retrospectively restrict allowed outcomes, only after their readyAt. A unique conditional score is still not an official score. The verified-input prefix is frozen at the first uncertain gap. No reference winners, official-score labels or historical benchmark outcomes are used to select branches.

The current archive does not have verified start/roster or a normalized automatic adjudication stream. Full replay writes persistent-game-state.json with explicit blocked status; it does not pretend to run match hypotheses on raw contact candidates. The missing adapter must derive the normalized inputs from ball identity, legal service and verified physical events. A separate verified-evidence resolution path will be needed to advance the confirmed prefix after gaps.

Run node tests/persistent-game-state.test.js. Committed scenarios passed in a JS isolate using the repository match engine; native Node CI and full-match results are not confirmed here. Original camera geometry unchanged; main unchanged.
