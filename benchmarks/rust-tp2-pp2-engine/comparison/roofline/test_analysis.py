"""Run with python3 -m unittest discover -s comparison/roofline."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from activity import group
from model import Links, Model, Roof, Step, measured
from overlap import common, union


class Bounds(unittest.TestCase):
    def setUp(self):
        self.model = Model.load()
        self.peak = Roof(self.model, 4, 1)

    def test_single_sweep(self):
        # Active weights count the output projection only once. The input
        # embedding is indexed by token id and never scanned end to end.
        m = self.model
        self.assertEqual(m.layer*m.num_hidden_layers + m.lm, 31_983_534_080)
        self.assertEqual(m.q, 8192)
        self.assertEqual(m.kv, 1024)
        step = Step(1, 1, 128, 128)
        layer, kv, head = self.peak.components(step, True)
        self.assertEqual(sum((layer[0], head[0])), 2*31_983_534_080//4)
        self.assertEqual(kv, (4*128*1024*16, 4*128*8192*16))
        self.assertEqual(self.peak.components(step, False)[2], (0, 0))
        self.assertAlmostEqual(self.peak.decode(1, 128), 40, delta=.05)

    def test_configuration_defaults(self):
        data = dict(hidden_size=512, num_attention_heads=8, num_hidden_layers=24,
                    vocab_size=44000, intermediate_size=1536)
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d)/'config.json'
            cfg.write_text(json.dumps(data))
            m = Model.load(cfg)
        self.assertEqual(m.head_dim, 64)
        self.assertEqual(m.kv, 512)
        self.assertEqual(m.layer, 512*(4*512+3*1536))

    def test_path_at_one_and_full_pipeline(self):
        for tp in [1,2,4]:
            pp = 4//tp
            roof = Roof(self.model,tp,pp)
            s = Step(1,1,100,100)
            required = (pp-1)*roof.time(s,False)+roof.time(s,True)
            self.assertAlmostEqual(roof.decode(1,100), 1/required)
            self.assertAlmostEqual(roof.decode(pp,100), 1/roof.time(s,True))
            self.assertLessEqual(roof.decode(5,100), 5/required)

    def test_causality_over_chunk_boundaries(self):
        single = list(self.peak.prefill(1, 10, 4))
        self.assertEqual(single, [Step(4,0,10,4),Step(4,0,26,8),Step(2,1,19,10)])
        for chunk in (1, 5, 17, 111, 2048):
            steps = list(self.peak.prefill(5, 21, chunk))
            self.assertEqual(sum(s.rows for s in steps), 105)
            self.assertEqual(sum(s.samples for s in steps), 5)
            self.assertEqual(sum(s.attend for s in steps), 5*21*22//2)
            self.assertTrue(all(s.rows <= chunk for s in steps))

    def test_burst_includes_first_token_and_fill(self):
        s = Step(10, 1, 55, 10)
        t = self.peak.time(s, True) + self.peak.time(Step(1,1,11,11), True)
        self.assertAlmostEqual(self.peak.burst(1,10,2,128), 2/t)
        pp = Roof(self.model,1,4)
        self.assertAlmostEqual(pp.burst(4,10,1,128),
                               4/(pp.time(s,False)*3+pp.time(s,True)*4))
        self.assertTrue(math.isfinite(pp.burst(1,8193,3,1024)))
        self.assertLess(pp.burst(1,8193,3,1024), pp.burst(1,512,3,1024))

    def test_transfer_scaling(self):
        step = Step(96,96,9200,9200)
        links = Links.load()
        self.assertGreater(links.nvlink, links.cut)
        self.assertGreater(links.cut, 0)
        tp4 = Roof(self.model, 4, 1, *measured(), links)
        self.assertAlmostEqual(tp4.communication(step), 2*64*96*5120*2/links.cut)
        tp2 = Roof(self.model, 2, 2, *measured(), links)
        self.assertAlmostEqual(tp2.communication(step), 2*32*96*5120*2/links.nvlink)
        self.assertEqual(Roof(self.model,1,4,*measured(),links).communication(step),0)
        self.assertLess(tp4.burst(97,211,13,1024,True), tp4.burst(97,211,13,1024))

    def test_uneven_and_residency(self):
        m=self.model
        pp4=Roof(m,1,4)
        alt=Roof(m,1,4,partition=(17,16,16,15))
        stages=list(pp4.resident(10,128))
        self.assertEqual(stages[0],stages[-1])
        self.assertEqual(stages[1][1],10*128*65536)
        self.assertAlmostEqual(pp4.decode(1,128),alt.decode(1,128))
        self.assertGreater(alt.decode(96,128),pp4.decode(96,128))
        self.assertEqual(sum(w for w,_ in stages)-sum(w for w,_ in alt.resident(10,128,True)),
                         2*m.lm)
        half=list(pp4.resident(10,128,shared_head=True))
        self.assertEqual(half[-1],half[-2])
        self.assertEqual(sum(w for w,_ in half),sum(w for w,_ in stages))
        with self.assertRaises(ValueError):
            Roof(m,1,4,partition=(16,16,16,15))
        with self.assertRaises(ValueError):
            Roof(m,1,4,slots=0)

    def test_further_decode_slots_read_the_weights_again(self):
        two=Roof(self.model,2,2,slots=2)
        four=Roof(self.model,2,2,slots=4)
        self.assertLess(four.decode(192,128),two.decode(192,128))
        self.assertAlmostEqual(four.decode(192,128),two.decode(96,128))
        self.assertAlmostEqual(four.decode(1,128),two.decode(1,128))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Roof(self.model,3,2)
        with self.assertRaises(ValueError):
            self.peak.burst(1,513,1,0)
        with self.assertRaises(ValueError):
            self.peak.decode(0,0)


class Activity(unittest.TestCase):
    def test_union_and_intersection(self):
        a = union([(2,6),(0,1),(8,11),(4,8),(3,4)])
        self.assertEqual(a, [[0,1],[2,11]])
        b = union([(0,3),(5,7),(6,10)])
        self.assertEqual(common(a,b), 7)
        self.assertEqual(common(a,[]), 0)
        self.assertEqual(common(a,b), common(b,a))

    def test_collective_versus_compute(self):
        for name in ('nccldevkernel_allreduce', 'tp4_scatter', 'tp4_arrive', 'p2p_pair_sum_vec8'):
            self.assertEqual(group(name), 'collective')
        self.assertEqual(group('ampere_bf16_s16816gemm'), 'projection')
        self.assertEqual(group('flash_attn_prefill'), 'attention')


if __name__ == '__main__':
    unittest.main()
