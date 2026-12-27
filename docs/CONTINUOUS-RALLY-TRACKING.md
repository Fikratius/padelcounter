# Continuous Rally Tracking V1

## Потоковый судья и Digital Twin, 28 декабря 2026

В [оптической сессии](../engine/integration/optical-session.js) восстановление включено по умолчанию. [Поток из четырёх камер](../benchmark/twin/net-stream.js) и локальное табло используют тот же путь. Вызов `createOpticalSession(header, {integratedRecovery:false})` оставляет прежний режим для сравнения. Флаг задаёт вызывающий код, входной файл камеры его менять не может.

- Каждый такт, включая пустой, проходит через непрерывный MHT. В `update.ballTrack` доступны ID ветви, положение, скорость, неопределённость, ID реальных наблюдений и признак прогноза. `trackId` относится к гипотезе полёта, `attemptId` связывает её с попыткой в судейском журнале. После утраты поддержки допустима смена ветви. Доказать идентичность мяча через произвольный пропуск нельзя.
- Через `serveWindows` в поток поступают кандидаты подачи по лучам и положениям игроков. Сохраняются повторные попытки. Переход между парами камер проверяет `net-blind-zone-bridge` по трём стереоизмерениям с каждой стороны. Само пересечение не присуждает очко.
- IMM проверяет варианты движения и контакта. Монокулярная оценка может поддержать открытый обмен. Для краткой полной потери допускается один разрыв между отскоками с интервалом между измерениями до 120 мс включительно. Требуются четыре стереотакта до и после, одна ветвь MHT, согласие прогноза с повторной подгонкой в пределах 15 см и отсутствие конкурирующего контакта. Результат появляется только после получения правых опор.
- Оба отскока должны иметь измерительную поддержку. `joinBounces` сверяет восстановленные позиции с дугой между ними с допуском 6,5 см. Судья по-прежнему требует открытый обмен и согласованную сторону последнего удара. Координаты модели не добавляются к числу измерений. Решение относится к предварительному табло.

### Проверка

[Сравнение на одинаковых входах](../benchmark/twin/compare-tracking.js) запускает две независимые сессии. В четырёх архивах PARI использованы сохранённые результаты обработки пикселей C1–C4 с часами, калибровкой и наблюдениями игроков. Для всех повторов задана ближняя команда A и условная начальная подача с дальней стороны. Обе версии гейма 2.8 относятся к одному фрагменту. Это проверка текущего потокового судьи. Исторический режим разбора гейма с оценками низкой уверенности запускается отдельно.

| Вход | Кандидаты подачи до → после | Начала розыгрыша до → после | Очки на табло до → после |
| --- | --- | --- | --- |
| PARI 2.6 | 0 → 6 | 0 → 0 | 0 → 0 |
| PARI 2.7 | 0 → 5 | 2 → 2 | 0 → 0 |
| PARI 2.8, исходная сцена | 0 → 9 | 1 → 2 | 0 → 0 |
| PARI 2.8, уточнённая сцена | 0 → 9 | 1 → 2 | 0 → 0 |

Число кандидатов не измеряет точность распознавания подач. На PARI ни один переход через слепую зону не прошёл проверку непрерывного полёта. В 2.6 обнаружена пара отскоков при отсутствии открытого обмена. В 2.8 увеличилось также число эпизодов на проверке с одного до двух. Доказательств для автоматического начисления по-прежнему недостаточно.

Отдельный синтетический контроль использует четыре виртуальные камеры и обмены с двойным отскоком. В сценарии потери убираются все лучи в интервале от 280 до 210 мс до второго отскока. Эталон используется генератором для внесения пропуска и после прогона для проверки совпадения команды и времени с допуском 50 мс. Он не передаётся судье. Результат на этом сценарии не закрывает цель десяти последовательных очков на новом матче.

```sh
node benchmark/twin/compare-tracking.js
node -e 'console.log(require("./benchmark/twin/compare-tracking").synthetic({seed:1319,mountSide:-1,limit:6,loss:true}))'
node --test tests/continuous-tracking.test.js
```

[Результаты двух режимов](../benchmark/twin/results/continuous-tracking.json) на чистой синтетике составили 10/10 в обоих случаях. При потере лучей между отскоками результат изменился с 0/10 до 10/10, при зеркальном креплении и другом seed с 0/6 до 6/6. На физическом устройстве скорость обработки и переносимость не проверялись.

## История первой версии

One createContinuousMHT session now processes all frames of the archived match, including zero-ray frames. Batch boundaries are I/O only: the beam, state vector and covariance, mode and last event hypothesis, appearance bank, measured stereo seeds, last measurement age and monotonically allocated track IDs persist. The old run() API is preserved for independent comparisons.

The session uses monotonic frame-availability watermarks and a bounded 200–500ms retrospective revision horizon (default 500ms), retaining at most 128 entries per active path. Revisions may refer to a previously processed window but never manufacture observations. When the physical gap exceeds 500ms or all branches fail, physical tracking ends and later observations must seed a new track. Track ID is conditional, not certified game-ball identity. No score or game winner is inferred from absence of observation.

Latest replay now sends every frame into this single session, keeps selected same-track measured-ray context across chunk edges for candidate contact extraction, deduplicates exact repeated candidate events, and logs per-frame alternative positions, uncertainty, mode, event hypothesis and track ID. Window-level event history remains a diagnostic, not a rally boundary. Persistent Game State / Joint Ball Game still need a verified roster/start and automatically derived legal serve, contact and same-ball observations. This change does not implement that missing adapter or feedback into MHT ranking.

Regression: tests/continuous-rally-tracking.test.js verifies identical rows/revisions/final state across arbitrary chunk partitions, seeding across windows, cross-window revisions in the journal, expiry and 10,000 empty frames. New test, net-centre recovery and match-history tests passed in a JS isolate with actual repository modules. No native CI or full Panasonic replay result is claimed until measured. Geometry 2+2 at net centre and main branch unchanged.
