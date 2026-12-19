"""Sanity tests for timing, quality and memory accounting."""
import unittest

from audit import compare_row
from budget import budget
from model import Model, Roof, HERE
from results import aggregate, gather, read


class Results(unittest.TestCase):
    def setUp(self):
        self.data = [
            dict(tp=4, pp=1, chunk=64, c=2, prompt=7, output=10,
                 rep=i, mode=m, rate=20000 / ms, ms=ms, first50_ms=10,
                 start_ns=0, diff_tokens=0, diff_requests=0)
            for m, i, ms in [('a', 0, 200), ('b', 0, 100), ('b', 1, 120), ('a', 1, 210)]
        ]

    def test_summary_uses_first_control_and_matches_reps(self):
        a, b = list(aggregate(self.data, 'fixture'))
        self.assertEqual(a['reps'], 2)
        self.assertEqual(b['output_tokens'], 20)
        self.assertEqual(b['reference'], 'a')
        self.assertEqual(b['ms'], 110)
        self.assertEqual(b['min_paired_ratio'], 1.75)
        self.assertEqual(b['max_paired_ratio'], 2)
        self.assertAlmostEqual(b['rate_ratio'], b['rate'] / a['rate'], places=5)
        self.assertEqual(b['tpot50_ms'], '')

    def test_invalid_input(self):
        for rows in (self.data[:-1], self.data + [self.data[0]],
                     [dict(self.data[0], rate=1)], [dict(self.data[0], ms='nan')],
                     [dict(self.data[0], diff_tokens=1, diff_requests=1)]):
            with self.assertRaises(ValueError):
                list(aggregate(rows, 'fixture'))

    def test_exported_data(self):
        data = list(gather((HERE / 'data').glob('*.csv')))
        self.assertTrue({'profile', 'burst', 'live'} <= {d['kind'] for d in data})
        self.assertTrue(all(r['min_rate'] <= r['rate'] <= r['max_rate'] for r in data))

    def test_audit_top_ties_and_gaps(self):
        self.assertEqual(compare_row(7, 7, 7, 7, 0), (1, 1, 1, 1, 0, 1, 0, 0))
        self.assertEqual(compare_row(6, 7, 7, 6, 0), (1, 0, 1, 0, 1, 1, 0, 0))
        self.assertEqual(compare_row(9, 7, 9, 7, 2), (1, 0, 0, 1, 0, 0, 1, 2))

    def test_per_rank_budget(self):
        m = Model.load()
        rows = list(read(HERE / 'profile.csv'))
        for row in rows:
            r = budget(row, m)
            self.assertGreater(r['projection_TFs'], 0)
            self.assertLessEqual(r['uncovered_ms'], r['phase_ms'])
            self.assertEqual(r['wire_floor_ms'] == 0, r['tp'] == 1)
            if r['phase'] == 'decode':
                self.assertEqual(r['rows'], r['c'] * (r['output'] - 1))
            if r['gpu'] < 4 - r['tp']:
                self.assertEqual(r['head_floor_ms'], 0)
            self.assertAlmostEqual(r['weight_GBs'] * r['projection_ms'] * 1e6,
                                   r['passes'] * m.layer * m.num_hidden_layers / 2,
                                   delta=2e6)
        for extra in [dict(phase="typo"), dict(gpu=-1), dict(passes=0), dict(mode='paired')]:
            with self.assertRaises(ValueError):
                budget({**rows[0], **extra}, m)

    def test_resident_and_clone(self):
        m = Model.load(HERE / 'Mistral-7B-v0.3-config.json')
        self.assertEqual(m.num_attention_heads // m.num_key_value_heads, 4)
        r = Roof(m, 1, 4)
        base = list(r.resident(19, 341))
        clone = list(r.resident(19, 341, cloned_head=True))
        shard = list(r.resident(19, 341, shared_head=True, host_embed=True))
        self.assertEqual(clone[-1], base[-1])
        self.assertEqual(clone[-2], shard[-2])
        self.assertEqual(shard[-1], shard[-2])
        self.assertEqual(clone[-1][0] - shard[-1][0], m.lm)
        self.assertEqual(base[0][0] - shard[0][0], 2 * m.lm)
        with self.assertRaises(ValueError):
            list(r.resident(19, 341, shared_head=True, cloned_head=True))


if __name__ == '__main__':
    unittest.main()
