"""Derive weak training labels from manually read WPT FinalF overlay states."""
from pathlib import Path
import json

HERE = Path(__file__).parent
POINTS = [0, 15, 30, 40]


def states():
    for line in (HERE / 'screens.txt').read_text().splitlines():
        start, end, gs, ps = line.split()
        if not 0 <= int(start) <= int(end) or len(gs) != 2 or len(ps) != 2:
            raise ValueError('bad observation')
        yield int(start), int(end), [int(g) for g in gs] + [POINTS[int(p)] for p in ps]


def transitions(verbose=False):
    records = list(states())
    result = []
    for (_, a, before), (b, _, after) in zip(records, records[1:]):
        if a >= b:
            raise ValueError("overlap")
        winners = []
        for i in (0, 1):
            guess = before.copy()
            # No-ad games, including the deciding point at 40-40.
            if before[i+2] == 40:
                guess[i] += 1
                guess[2:] = [0, 0]
                if guess[i] >= 6 and guess[i] - guess[1-i] >= 2:
                    guess[:2] = [0, 0]
            else:
                guess[i+2] = POINTS[POINTS.index(guess[i+2])+1]
            if guess == after:
                winners.append(i)
        if len(winners) == 1:
            result.append(dict(from_s=a, to_s=b, before=before,
                               after=after, winner=winners[0]))
        elif verbose:
            print('Skipped', a, b, before, after)
    return result


if __name__ == '__main__':
    rows = transitions(verbose=True)
    print('Transitions', len(rows))
    (HERE / 'training.json').write_text(json.dumps(rows, indent=2)+'\n')
