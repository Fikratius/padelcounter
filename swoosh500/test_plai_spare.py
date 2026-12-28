"""Synthetic rival tracks. No recorded matches or annotations."""
import unittest
from swoosh500.plai_spare import Spot, read, options, replace


def synthetic(shift=0, fast=True, include_old=True, missing=-1):
    for f in range(60+shift):
        j = f-shift
        row = []
        if include_old and 0 <= j < 60:
            row.append(Spot(f, 313+j, 174+j*.55, 1, 221, 4, 4, 13, 114, 0))
        if fast and 17 <= j <= 32 and j != missing:
            u = (j-17)/15.
            y = 1/((1-u)/406+u/164)-55
            row.append(Spot(f, 386+.5*y, y, 3, 169, 5, 6, 21, 113, 0))
        yield row


class TestSpare(unittest.TestCase):
    def test_recover_only_observed_alternatives(self):
        packets = list(synthetic())
        rows = list(options(packets))
        self.assertGreaterEqual(len(rows), 8)
        for row in rows:
            f = row['frame']
            self.assertEqual(row['rank'], 3)
            self.assertFalse(row['scoreEligible'])
            self.assertLessEqual(row['toFrame']+3, row['readyFrame'])
            self.assertEqual(row['readyFrame'], f+12)
            self.assertIn((row['x'], row['y']), [(p.x, p.y) for p in packets[f]])

    def test_ignore_masked_and_reject_invalid_packets(self):
        packet = '0 25 {} {} 3 3 6 144 120 125 98 120 8 12 113'
        for x, y in [(300, 120), (660, 45)]:
            self.assertEqual(list(read([packet.format(x, y)])), [[]])
        for invalid in ('', '1', '0 winner', packet.format('nan', 160), packet.format(960, 440)):
            with self.assertRaises(ValueError):
                list(read([invalid]))

    def test_no_alternative_without_both_tracks(self):
        self.assertEqual(list(options(synthetic(fast=False))), [])
        self.assertEqual(list(options(synthetic(include_old=False))), [])
        self.assertFalse(any(r['frame'] == 24 for r in options(synthetic(missing=24))))

    def test_replace_only_exact_rival_and_clear_old_appearance(self):
        proposal = next(options(synthetic()))
        f = proposal['frame']
        before = dict(frame=f, x=98., y=267., readyFrame=f+12, appearance=.95)
        self.assertEqual(list(replace([before], {f: proposal}, [])), [before])
        x, y = proposal['rivals'][0][:2]
        old = dict(before, x=x, y=y)
        patches = []
        changed, = list(replace([old], {f: proposal}, patches))
        self.assertEqual(changed['x'], proposal['x'])
        self.assertEqual(patches[0]['oldY'], old['y'])
        self.assertNotIn('appearance', changed)
        with self.assertRaises(ValueError):
            list(replace([old], {f: dict(proposal, toFrame=f+10)}, []))

    def test_clock_and_every_truncated_prefix(self):
        orig = list(options(synthetic()))
        shifted = list(options(synthetic(37)))
        self.assertEqual([(r['frame']+37, r['x'], r['y']) for r in orig],
                         [(r['frame'], r['x'], r['y']) for r in shifted])
        for length in range(25, 50):
            prefix = list(options(list(synthetic())[:length]))
            self.assertEqual(prefix, [r for r in orig if r['readyFrame'] < length])


if __name__ == '__main__':
    unittest.main()
