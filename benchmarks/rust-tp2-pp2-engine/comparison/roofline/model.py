"""Operation and byte counts for dense, greedy, unquantized, equal-length bursts.

All time values are seconds. The roof is per requested shape, without speculative
tokens, sparsity or cache hits on weights. A step is one pass of one microbatch.
"""
from dataclasses import dataclass
import csv
from functools import lru_cache
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def measured():
    with (HERE / 'limits.csv').open() as f:
        rows = list(csv.DictReader(f))
    def rate(name):
        return median(float(r['GBs_or_GFLOPs']) for r in rows if r['test'] == name) * 1e9
    return rate('read'), rate('gemm')


@dataclass(frozen=True)
class Model:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int

    def __post_init__(self):
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 1
               for k in self.__annotations__):
            raise ValueError("expected positive integer dimensions")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("attention groups must be integral")

    @classmethod
    def load(cls, path=HERE/'config.json'):
        data = json.loads(Path(path).read_text())
        if not data.get('head_dim'):
            data['head_dim'] = data['hidden_size'] // data['num_attention_heads']
        if not data.get('num_key_value_heads'):
            data['num_key_value_heads'] = data['num_attention_heads']
        return cls(**{k: data[k] for k in cls.__annotations__})

    @property
    def q(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv(self):
        return self.num_key_value_heads * self.head_dim

    @property
    def layer(self):
        # Q, K, V, output, gate, up, down. Omit RMS scalars, rotary ops, softmax.
        return self.hidden_size * (2*self.q + 2*self.kv + 3*self.intermediate_size)

    @property
    def lm(self):
        # Input embedding is a lookup. Only charge the output projection.
        return self.hidden_size * self.vocab_size


@dataclass(frozen=True)
class Step:
    rows: int           # transformer rows
    samples: int        # rows that need logits
    attend: int         # sum of attended context lengths
    kv: int             # distinct KV positions stored/read (once per step)


@dataclass(frozen=True)
class Links:
    """B/s per direction. The slow cut is bidirectional, both GPU pairs active."""
    nvlink: float
    pcie: float
    cut: float

    def __post_init__(self):
        if min(self.nvlink, self.pcie, self.cut) <= 0:
            raise ValueError("link bandwidth must be positive")

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls, limits=HERE/'limits.csv', collective=HERE/'data/reduce.csv'):
        with Path(limits).open() as f:
            rows = [r for r in csv.DictReader(f) if r['test'] == 'peer']
        longest = max(int(r['bytes_or_flop']) for r in rows)
        def speed(sibling):
            return median(float(r['GBs_or_GFLOPs'])*1e9 for r in rows
                          if int(r['bytes_or_flop']) == longest
                          and ((int(r['gpu']) ^ int(r['other'])) == 1) == sibling)
        with Path(collective).open() as f:
            tail = max(csv.DictReader(f), key=lambda r: int(r['elems']))
        # Two GPUs per side simultaneously sending elems bytes each way.
        return cls(speed(True), speed(False), 2*int(tail['elems'])*1e6/float(tail['all_links_us']))


@dataclass(frozen=True)
class Roof:
    model: Model
    tp: int
    pp: int
    bandwidth: float = 640e9
    dense: float = 94.6e12
    links: Links | None = None
    # Optional layer counts in pipeline order. Tensor shards are equal.
    partition: tuple[int,...] | None = None
    slots: int | None = None

    def __post_init__(self):
        if self.pp < 1 or self.tp < 1 or min(self.dense, self.bandwidth) <= 0:
            raise ValueError('invalid topology or throughput')
        if (self.model.num_key_value_heads % self.tp or self.model.num_attention_heads % self.tp
                or self.model.intermediate_size % self.tp):
            raise ValueError('requires equal attention and FFN shards')
        if self.partition is None:
            if self.model.num_hidden_layers % self.pp:
                raise ValueError('specify layer counts for uneven pipeline shards')
            object.__setattr__(self,'partition',(self.model.num_hidden_layers//self.pp,)*self.pp)
        if (len(self.partition)!=self.pp or min(self.partition)<1 or
                sum(self.partition)!=self.model.num_hidden_layers):
            raise ValueError('invalid stage partition')
        if self.slots is None:
            object.__setattr__(self,'slots',self.pp)
        elif self.slots<1:
            raise ValueError('slots must be positive')
        if self.links and self.tp*self.pp != 4:
            raise ValueError('link model assumes a pair of GPU pairs')

    def resident(self, c, context, host_embed=False, shared_head=False, cloned_head=False):
        """Weight and KV bytes per rank by stage, excluding runtime/scratch.

        A lookup table lives only on stage 0. Shared places one half of
        the vocabulary on each of the final two stages. Cloned retains a
        full copy on the last GPU for controlled switching between modes.
        Report the largest local shard when vocabulary rows divide unevenly.
        """
        if (min(c, context) <= 0 or (shared_head and cloned_head) or
                ((shared_head or cloned_head) and (self.pp < 2 or self.tp != 1))):
            raise ValueError('invalid capacity request')
        vocab = (self.model.vocab_size+self.tp-1)//self.tp
        for stage, n in enumerate(self.partition):
            rows = vocab if stage == 0 and not host_embed else 0
            if stage == self.pp-1:
                rows += vocab - (vocab//2 if shared_head else 0)
            if stage == self.pp-2 and (shared_head or cloned_head):
                rows += vocab//2
            weights = 2*(self.model.layer*n//self.tp + rows*self.model.hidden_size)
            kv = 4*c*context*self.model.kv*n//self.tp
            yield weights, kv

    def components(self, s, last, stage=None):
        """Per-GPU minimum byte and FLOP counts. Ignore intermediate traffic."""
        m = self.model
        layers = self.partition[stage if stage is not None else (-1 if last else 0)] / self.tp
        params = layers * m.layer
        return (
            (2*params, 2*s.rows*params),
            (4*s.kv*m.kv*layers, 4*s.attend*m.q*layers),
            (2*m.lm/self.tp, 2*s.samples*m.lm/self.tp) if last and s.samples else (0, 0)
        )

    def communication(self, s, stage=0):
        """Optimistic reduction time, excluding latency, queuing and PP handoff.

        Assume the two pairs reduce locally. A single BF16 vector per row
        must cross the slow cut in each direction. A TP2 rank instead needs
        the sibling's complete vector. Do this twice per transformer layer.
        """
        if not self.links or self.tp == 1:
            return 0.
        payload = 2*self.model.hidden_size*s.rows
        exchanges = 2*self.partition[stage]
        return exchanges*payload/(self.links.cut if self.tp == 4 else self.links.nvlink)

    def time(self, s, last, serial=False, stage=None):
        stage = stage if stage is not None else (-1 if last else 0)
        cost = self.components(s, last, stage)
        comm = self.communication(s,stage)
        if serial:
            # Idealize each operation separately. Useful reference for
            # schedules that cannot overlap matmul, attention and reduction.
            return comm + sum(max(b/self.bandwidth, f/self.dense) for b, f in cost)
        b, f = map(sum, zip(*cost))
        return max(b/self.bandwidth, f/self.dense, comm)

    def crossover(self):
        """First row count where two overlapping weight reads could win."""
        if self.tp != 4 or not self.links:
            raise ValueError('expected TP4 and calibrated links')
        params = self.model.layer / self.tp
        w = 2 * params / self.bandwidth
        compute = 2 * params / self.dense
        wire = 4 * self.model.hidden_size / self.links.cut
        return max(64, int(min(w / wire, 2 * w / (compute + wire))) + 1)

    def decode(self, c, context, serial=False):
        """Steady output rate with a fixed number of rows in each slot.

        Bound the interval between rounds by both the busiest stage and
        the serial dependency chain of the largest slot. Ignore PP copies.
        """
        if min(c, context) <= 0:
            raise ValueError('batch and context must be positive')
        slots = min(c, self.slots)
        sizes = [c//slots + int(i < c%slots) for i in range(slots)]
        steps = [Step(n, n, n*context, n*context) for n in sizes]
        times = [[self.time(s,j==self.pp-1,serial,j) for s in steps] for j in range(self.pp)]
        path = sum(stage[0] for stage in times)
        return c / max(max(map(sum,times)),path)

    def prefill(self, requests, prompt, chunk):
        # Reflect the coordinator's preference to keep prompts contiguous.
        if prompt <= chunk:
            count = chunk // prompt
            for i in range(0, requests, count):
                n = min(count, requests-i)
                yield Step(n*prompt, n, n*prompt*(prompt+1)//2, n*prompt)
        else:
            for _ in range(requests):
                for start in range(0, prompt, chunk):
                    end = min(start+chunk, prompt)
                    q = end-start
                    yield Step(q, int(end == prompt), q*(start+end+1)//2, end)

    def burst(self, c, prompt, output, chunk, serial=False):
        """Simulate equal-length bursts with free handoffs and ordered stages.

        Each slot can issue more work after the previous pass returns. A
        single long prompt may have independent chunks in flight. Decode
        begins only after the final chunk. No prefix reuse or early EOS.
        """
        if min(c, prompt, output, chunk) <= 0:
            raise ValueError('all shape dimensions must be positive')
        stages = [0.]*self.pp
        def run_step(step, ready):
            for j in range(self.pp):
                ready = max(stages[j], ready) + self.time(step, j == self.pp-1, serial, j)
                stages[j] = ready
            return ready

        def decode_steps(n):
            for context in range(prompt+1, prompt+output):
                yield Step(n, n, n*context, n*context)

        if c == 1 and self.pp > 1 and prompt >= 512:
            # Default single-request prefill chunk policy in PipelineEngine.
            target = 512
            if self.pp >= 4 and prompt <= 2048:
                target = 128 if prompt <= 1024 else 256
            elif prompt <= 1024:
                target = 256
            releases = [0.]*self.slots
            for i, step in enumerate(self.prefill(1, prompt, min(chunk, target))):
                slot = i % self.slots
                releases[slot] = run_step(step, releases[slot])
            ready = max(releases)
            for step in decode_steps(1):
                ready = run_step(step, ready)
        else:
            slots = min(c, self.slots)
            if c >= 16 and self.pp > 1:
                chunk = min(1024, chunk)
            passes = []
            for slot in range(slots):
                n = c//slots + int(slot < c%slots)
                passes.append([*self.prefill(n, prompt, chunk), *decode_steps(n)])
            releases = [0.]*slots
            for i in range(max(map(len, passes))):
                for slot, work in enumerate(passes):
                    if i < len(work):
                        releases[slot] = run_step(work[i], releases[slot])
        return c*output/stages[-1]


if __name__ == '__main__':
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rates',action='store_true',help='print CHUG_TP4_RATES for dual=auto')
    parser.add_argument('--crossover',action='store_true',help='print the first candidate decode width')
    parser.add_argument('--config', type=Path, default=HERE/'config.json')
    parser.add_argument('--prompt', type=int, default=128)
    parser.add_argument('--output', type=int, default=128)
    parser.add_argument('--chunk', type=int, default=1024)
    parser.add_argument('--slots', type=int, help='active slots, default one per stage')
    parser.add_argument('--tp', type=int, choices=(1,2,4))
    parser.add_argument('--partition',type=int,nargs='+',help='pipeline layer counts for --tp')
    parser.add_argument('--cut-gbs', type=float, help='hypothetical cross-pair bandwidth in GB/s per direction')
    parser.add_argument('--batches', type=int, nargs='+', default=[1,32,96,160,192,240])
    args = parser.parse_args()
    net = Model.load(args.config)
    if args.partition and not args.tp:
        parser.error('--partition requires --tp')
    links = Links.load()
    if args.cut_gbs is not None:
        if args.cut_gbs<=0:
            parser.error('--cut-gbs must be positive')
        links = Links(links.nvlink,links.pcie,args.cut_gbs*1e9)
    if args.rates:
        bw, math = measured()
        print(f'{bw / 1e9:.7f},{math / 1e12:.7f},{links.cut / 1e9:.7f}')
        sys.exit()
    if args.crossover:
        print(Roof(net,4,1,*measured(),links).crossover())
        sys.exit()
    print('Linear weights per layer, LM head, all active weights', net.layer, net.lm,
          net.layer*net.num_hidden_layers+net.lm)
    print('tp pp c decode_peak decode_calibrated decode_serial burst_peak burst_calibrated burst_serial')
    for tp in ([args.tp] if args.tp else [4, 2, 1]):
        pp = 4//tp
        for c in args.batches:
            extra = dict(partition=tuple(args.partition) if args.partition else None, slots=args.slots)
            peak = Roof(net,tp,pp,**extra)
            calibrated = Roof(net,tp,pp,*measured(),links,**extra)
            roofs = [(peak,False), (calibrated,False), (calibrated,True)]
            context = args.prompt + args.output//2
            print(tp,pp,c,*[round(r.decode(c,context,s),1) for r,s in roofs],
                  *[round(r.burst(c,args.prompt,args.output,args.chunk,s),1) for r,s in roofs])
