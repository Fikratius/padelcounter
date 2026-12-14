# Special padel shots and contact order
Rule reference: FIP Rules of Padel, review of application 01.01.2026,
rules 6–9, 12–16:
https://www.padelfip.com/wp-content/uploads/2025/12/FIP_Rules-of-Padel.pdf

Separate three layers:
1. Observation: racket contact, ball identity, precise time and location,
   floor, glass, mesh, net, boundary exit, body contact, and uncertainty.
2. Shot description: derived from sequence (e.g. contrapared = own glass
   after racket; double wall; rulo = bounce then mesh; por tres/por cuatro =
   correct opponent bounce then lateral/end exit). Names are advisory.
3. Rules: only verified ordered same-ball events and coverage award points.

Core rules already support direct opponent glass/fence before bounce (out),
own glass returns, repeated team hit, own floor, body contact, opponent
floor then glass/mesh, ball returning over net, end and lateral exits,
authorized outside play, trapped ball, net contacts, serve fault/let and
attempt state. Verified corner event now explicitly counts as a bounce
(rule 14.1i). Unknown order is not corner proof. The contact-order helper
retains competing orders and checks bounded measured floor-contact
coordinates against surveyed outer service-box lines (including equality).
A contact interval crossing a painted edge is review, not an automatic out.
No ball radius is used as a contact footprint.

Recognition remains incomplete: original-camera arc verification only
certifies interior floor, net and end-glass with independent certificates;
side-wall/mesh topology, near-net racket strikes, corner order, exit routes,
out-of-court player/ball tracking and actual serve-line contact must be
observed. The current simulated camera configuration does not supply these
certificates. Named shots (smash, bandeja, vibora, rulo, bajada, chiquita)
need not be classified to adjudicate points, but motion priors can help
preserve alternative paths. Do not equate any optical impulse with a hit.

Rapid surface experiment: retain distinct floor/glass or different wall
branches within 90 ms; same surface remains suppressed. Event history
still advisory. This does not resolve two simultaneous contacts in one
integration substep. Keep both ordering hypotheses pending observations.
