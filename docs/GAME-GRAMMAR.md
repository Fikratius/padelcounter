# SWOOSH Padel Game Grammar V1

Дата: 15.12.2026. Нормативная основа — FIP Rules of Padel, редакция
01.01.2026, правила 1–17. Это инженерная спецификация и каталог
проверок, не новый сертифицированный судья. Физическая конструкция
не изменяется: один корпус с четырьмя камерами под белой лентой
сетки на одной стороне; две смотрят на каждую половину (одна пара
через сетку). Для официального соревнования отдельно проверить
допустимость крепления: раздел FIP о сетке запрещает прикрепление
предметов к нитям; устройство не должно менять игру.

## 1. Пользовательский контракт

Выбрать формат и нажать START со стороны начинающей подачу.
START — явное пользовательское событие, НЕ independent_verified_sensor.
Разминка до START не считается. Счет 0–0; команда A/B имеет
неизменную идентичность независимо от физической стороны.
Начальная привязка половин и первый подающий: из стартовой
настройки или однозначных наблюдений, не из ожидаемого победителя.
Не требовать от игрока подтверждения каждого обычного очка.
Если первый подающий/принимающие не различимы, состояние
armed/review, а не выдуманный порядок.

Классический профиль по умолчанию: advantage, best of 3 (до двух
выигранных сетов), гейм до 4 очков с преимуществом 2, сет до 6 геймов
с преимуществом 2, при 6–6 тай-брейк до 7 с преимуществом 2.
Ровно два сета — отдельная настройка (при 1–1 ничья или заранее
определенный решающий формат). Не подменять эти два понятия.
Golden/Star Point, мини-сеты, решающий тай-брейк 7/10, третий сет
без тай-брейка — отдельные профили, не менять режим на лету.
Star Point включен в FIP с 2026 года; после двух несостоявшихся
преимуществ решающее очко; при решающей подаче принимающая пара
выбирает квадрат, не меняет позиции; специальное правило mixed.

## 2. Иерархический автомат

```text
IDLE/WARMUP -> START -> ARMED -> WAIT_SERVE_1
  -> SERVE_IN_FLIGHT
      fault1 -> WAIT_SERVE_2 (same point/server/box)
      fault2 -> POINT(receiver)
      serve let -> WAIT_SAME_ATTEMPT
      valid first bounce -> RECEIVE_PENDING
      receiver before bounce (no net) -> POINT(server)
  -> RECEIVE_PENDING
      legal return -> LIVE_RALLY
      fence before return/second bounce -> FAULT
      second bounce or body -> POINT(server)
      serve net + correct bounce -> LET if conditions satisfied
  -> LIVE_RALLY
      legal hit -> LIVE_RALLY (swap hitter/receiver; bounce=0)
      terminal -> POINT(winner)
      point let -> WAIT_SERVE_1 (same point, full replay)
      unknown -> REVIEW with alternate states
  -> POINT -> JOURNAL -> UPDATE_SCORE exactly once
      same game -> WAIT_SERVE_1 (alternate service box)
      game won -> next server -> side map if required
      set won -> new set order; tie-break if needed
      match won -> FINISHED
```

Serve verdict may depend on later fence/return/second bounce;
do not commit LEGAL at first bounce and forget serve context.
Point let distinguished from service let. Mid-match interruptions
retain score and correct server/receiver/box/attempt. User settings
choose outside play based on actual court safety area.

Server rotation example A1,B1,A2,B2. In a game server remains fixed,
squares alternate by credited points (not attempts). Receiving pair
chooses first receiver each set; after receiving-order error continue
current game, correct subsequent games. Server/box correction rules
6.7 and 6.9 differ on preserving first fault; already won points
remain valid. Side correction 5.3 preserves first fault. At a new set
teams may choose their internal serving/receiving order again.
Tie-break first server one point, then next servers two points each;
sides change every six points. Team that did not start tie-break
serves first next set. Distinguish roster changes from side switches.

## 3. Ball language / combinatorial closure

A stroke sequence can be arbitrarily long. Finite catalogue does not
enumerate all strings; implement reusable transition rules and
generate sequences with loops. H = last hitting team, O = other team,
not persistent near/far. For each stroke carry:
- lastHitterTeam, lastHitterPlayer, receiverTeam, physicalSideMap
- game/point/attempt ID, logical in-play ball association (separate
  from reusable physical ball ID), crossed, first legal bounce,
  bounce count (0/1/terminal), serve/net pending, outside authorization
- previous contacts, ordering bounds, active path hypotheses.

Primitive observations:
RACKET(player,team,physical position,legal reach, contact interval);
CROSS_NET(direction,over/around,clearance);
GROUND(physicalSide,contact footprint,box membership);
CORNER(verified simultaneous floor-wall);
WALL(side,back/left/right,glass or solid wall);
FENCE(side,mesh/frame); NET/POST; BODY/EQUIPMENT(player,team);
PLAYER_NET/OPPONENT_COURT; EXIT(end/side/door/mesh);
OUTSIDE_RETURN; EXTERNAL_OBJECT(ceiling/light/loose object);
TRAPPED; intentional attempt without contact; LET/INTERFERENCE;
UNKNOWN/GAP; administrative events.

Before first legal opponent bounce:
H racket -> [own walls]* -> [net/post]? -> legal opponent bounce
or legal O volley (not service). Own floor/fence, direct O wall/fence,
exit before bounce = H loses. Opponent body = O loses. Player violation
decided by offending team. Net contact alone is not terminal.
After correct O bounce:
[wall/fence/net contacts]* -> O racket (new stroke) OR second bounce
(on either half) -> H wins OR exit branch OR other terminal/let.
A legal bounce can send the ball back across net; O still must return.
Outside play depends on exit route and permission. Exact corner
is valid; uncertain order is not corner proof. For a service only,
fence before return/second bounce after first legal bounce is fault,
and net+correct box may be let. Preserve temporal precedence of first
decisive event: dead-ball actions cannot add a second point.
Use explicit legal contact checks for early reach, repeated touches,
body contacts, thrown/dropped racket and own/other side violations.

## 4. Tactical labels are not rule outcomes

Independent shot labels: serve, forehand, backhand, volley, block,
lob/globo, chiquita, dejada/drop shot, bandeja, vibora, gancho, smash,
rulo, bajada, salida de pared, double wall (apertura/cierre),
contrapared, recovery smash, por tres, por cuatro, passing shot,
return outside door, backspin return over net.
Represent shot with attributes (contact before/after bounce, grip/pose,
flight height, direction line/crosscourt/middle, speed/spin,
surface sequence, outcome). Labels may overlap, e.g. crosscourt lob
after rear wall. Lob height is never a rule outcome; smash is not
necessarily a winner; rulo is legal after floor in rally, not on serve.

Useful compositional development chains (not measured frequencies):
- serve -> return after glass -> volley -> lob -> bandeja -> glass
  recovery -> volley -> second bounce.
- serve -> low return/chiquita -> volley -> passing -> winner/error.
- serve -> lob -> smash -> floor -> glass -> ball back over net ->
  receiver reaches legally OR second bounce.
- return -> lob -> direct opponent glass (loss) OR floor then glass (live).
- back wall recovery -> own glass (contrapared) -> net -> own floor
  (loss) OR opposite floor (live).
- floor -> side wall -> back wall -> bajada -> opponent volley.
- floor -> fence irregular bounce -> recovery OR double bounce.
- smash -> floor -> por tres -> outside legal rescue -> continued rally;
  por cuatro ends point after legal bounce.
- drop shot -> two short bounces; touched tape -> drops over (live);
  opponent takes ball before second bounce -> continued rally.
- two simultaneous attempts by partners: only one touches ball and
  partner hits racket (not double hit) vs both touch ball (loss).
- repeated net service let, first fault, second let, second fault
  (one receiving point only).

Use research Markov/shot patterns as soft priors for contact hypotheses,
never as winners or evidence. No forced tactical pattern.

## 5. Observation integration

Not a new disconnected judge. Existing createMatchEngine,
judgeService, judgeRally, automatic-score-flow, rally-outcome and
ordinary/estimated journals should share one event taxonomy.
Start/format are product commands; observed facts, estimated events
and rule conclusions have different provenance.

Each evidence event needs eventId, point/attempt/ball association,
capture interval [tMin,tMax], readyAt, camera IDs and observation IDs,
contact class alternatives, team/player alternatives, location and
uncertainty, source and calibration state. Track the physical scene
with the four synchronized streams, 2D first then 3D/mixed bearings.
A missing camera observation is not a contact or a dead ball.
When unseen, branch using predicted states and rule-allowed actions.
Keep free flight / floor / wall / mesh / net / racket alternatives.
Apply physics and temporal context jointly; no fabricated measurements.
When a new observation arrives, resolve feasible paths and replay
journal from earliest affected point. Unknown or still-live branch
blocks a confirmed outcome. Budget exhaustion keeps unknown residual.
Only sufficiently supported complete paths agreeing on winner may
be promoted through a real evidence contract. A learned prior alone
cannot certify that other paths are impossible.

Use expected server, court and attempt as soft association constraints
for vision. A detected player out of turn may be a genuine violation,
not a reason to discard the observation. Same rule for unexpected
side changes. Never eliminate a valid observation solely because
it disagrees with the guessed score.

## 6. Catalogue and regression

Machine-readable catalogue:
[benchmark/game-grammar/catalog-v1.json](../benchmark/game-grammar/catalog-v1.json).
179 authored scenario templates, with rule reference, expected state,
priority and optional normalized adapter. P0/P1 are engineering
priorities, not empirical frequencies. Many physical paths map to
the same semantic verdict. Arbitrary-length compositions generated
by repeating legal stroke transitions. Test both sides, player/team
permutations, attempts, service courts, at deuce and tie-break;
occlusion and contact-order ambiguity must be separate tests.
Do not declare a passed normalized rule case as recognized video event.

Audits: audit-v1.js (service/rally), audit-match-v1.js (match),
audit-uncertainty-v1.js (alternative paths), summarize-v1.js.
Reports coverage-v1.json and individual audit results.
Known mismatch IDs for actual match engine: M11 deciding-square
choice, M12 Star Point, M22 fresh set order, M25 deciding tiebreak,
M26 exactly two sets draw, M27 deciding set without tiebreak,
M28 mini-set. Explicit start command, point lets/interference,
order correction, trusted side/roster identity, physical contact
verification remain separate implementation tasks.
Do not add these features at the expense of P0 real game scoring.

Acceptance stages:
A. Deterministic FIP normalized event rule tests (including wrong
   order, replay and negative cases).
B. Synthetic 2+2 optics with actual pixel noise, missed rays, competing
   ball, varying locations/speeds, players/occlusion, legal and illegal
   branches; hold out generated seeds and court positions.
C. Actual four-camera device videos annotated independently.
D. First complete independently annotated real game, no supplied
   winners or boundaries; compare after every point, including faults
   and lets, false points, missed points, duplicate points, side map.
E. Full match same comparison; report point precision/recall, exact
   prefix score, unscored/review rate, latency and longest wrong streak.
Prior real PADELVIC external-camera replay (858ab1a) counted zero
points; complete independent reference still unavailable. This V1
catalogue and semantic audit do not change production code or that
result. No real device accuracy claim.

## 7. Research references

- [FIP Rules of Padel 2026](https://www.padelfip.com/wp-content/uploads/2025/12/FIP_Rules-of-Padel.pdf) — normative rules 1–17.
- [FIP Star Point announcement](https://www.padelfip.com/2025/12/between-innovation-and-tradition-introducing-the-star-point-the-scoring-system-that-appeals-to-everyone/) — competition scoring profile.
- [Sequential Mapping of Game Patterns (2024)](https://pubmed.ncbi.nlm.nih.gov/38412850/) — multi-step Markov shot sequences; soft priors, not adjudication.
- [Final 2-Shot Sequence (2025)](https://pubmed.ncbi.nlm.nih.gov/41038605/) — shot combinations and efficacy.
- [Performance Analysis in Padel: A Systematic Review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10694705/) — observed tactical/technical variables.
- [Decorte et al., CVPRW 2024](https://ieeexplore.ieee.org/abstract/document/10677985) — audiovisual hit observations and player re-identification.
- [PadelTracker100](https://doi.org/10.1016/j.dib.2026.112546), [dataset](https://zenodo.org/records/14653706) — image positions, pose and stroke annotations, not complete verified officiating traces.
- [PADELVIC](https://github.com/UPC-ViRVIG/PadelVic) — external multicamera footage, player motion and synthetic views; not independent complete scoring truth.
- [Padel Analyzer](https://github.com/jpliem/padel_analyzer) — existing project with semantic rules, match state and human review; examine event contract and tests, verify licensing before reuse; no demonstrated SWOOSH-equivalent autonomous referee.

## 8. Результат аудита V1

Из 179 шаблонов: 121 совпадает с ожидаемым результатом
нормализованного теста, 7 не совпадает (M11/M12/M22/M25–28),
51 пока не проверен специальным адаптером. Неисполненный тест
не означает отсутствия функции. Например, S14 передает уже
определенную принадлежность квадрату, а точность определения
контакта на линии требует отдельного теста зрения.
Семь несовпадений относятся к настройкам/переходам матча;
классические основные переходы проходят. Это не процент
распознанных реальных очков.

composition-v1.js комбинирует 12 продолжений и 12 терминальных
сценариев с обеих сторон: все последовательности длиной 0–2
продолжения перед окончанием, плюс 1000 детерминированных
длинных последовательностей (3–52 продолжения). 4768/4768
ожидаемых формальных исходов. Это семантические цепочки, не
физически проверенные траектории, не новые размеченные видео,
не статистически независимые эксперименты.

```sh
node benchmark/game-grammar/audit-v1.js
node benchmark/game-grammar/audit-match-v1.js
node benchmark/game-grammar/audit-uncertainty-v1.js
node benchmark/game-grammar/summarize-v1.js
node benchmark/game-grammar/composition-v1.js
```

Следующая задача P0: внедрять явный START и состояние ожидаемой
подачи как продуктовый контракт, затем связывать распознаваемые
события с уже существующими переходами. Первое реальное очко/гейм
остается критерием прогресса; увеличение числа синтетических
тестов само по себе его не заменяет.
