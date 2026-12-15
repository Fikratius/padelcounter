# Panasonic human review
Immutable machine journal from the V5 archived replay plus new independent
net-motion proposal scan on nominal 2+2 virtual bearings. 275 chronological
non-overlapping review windows (54 author intervals P001–P054, 54 gaps G,
167 unlabelled tail windows T) cover all 219402 frames / 4388.04s.
569 signals, not 569 points. Event time and decision availability are separate;
UI displays HH:MM:SS and preserves exact floating-second times. No known
winner prefilled. The new proposal lane generated five advisory candidates
from 64 approach observations and did not add any points. Integration is
opt-in via netMotionProposal:true, synthetic tests pass; no fresh full
MHT+score replay was made. No third-party source copied.
Open review.html locally on Mac, select original panasonic_final.mp4, navigate
episodes, annotate all events/false signals/missed contacts and actual
winners (physical near/far relative to Panasonic), save and export JSON.
UI allows multiple human events per window, including event-free windows.
Browser persistence is convenience only; export backups. JS syntax checked,
not tested in an interactive browser. The video itself is not bundled.
Machine events remain unchanged; human review is not independently blinded
ground truth because it shows machine hypotheses. Use separate held-out
validation before training or claiming accuracy. Chat corrections should
use the same episodeId and schema; save in a separate review journal.
No complete real game automatically counted. No score or model weights
changed based on the new hypotheses.

## Public reviewer site, V2
https://fikratius.github.io/swoosh-panasonic-review/
Separate public repository Fikratius/swoosh-panasonic-review contains only
the static HTML review form and derived, sanitized observations. Main project
remains private. No video, private source URL, raw coordinates or player
track IDs are published. Reviewers load the local original or paste a direct
URL at runtime. Responses stay in local browser storage until JSON export.
All 4,389 second bins cover 219,402 frames, including final partial second.
Per-second optical counts regenerated using original archive and V5 geometry;
8,777 recorded graph updates and 569 recorded advisory signals aligned by
event and decision times. These counts are not new certified tracking/score.
The final two-frame bin starts at 01:13:08. Every episode plus intervening
gaps can be reviewed and multiple events annotated. See second-review.js.
JS syntax and data consistency checks passed; no interactive browser test yet.
