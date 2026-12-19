"""Score exported teacher-forced predictions with an independent Transformers run.

The reference uses a normal causal forward pass, without KV caching, at the
original checkpoint precision. Only one line of aggregate counts per variant
is exported. This is a numerical cross-check, not a measurement of runtime.
"""
import argparse
import csv
import json
from pathlib import Path
import sys


def compare(rows, targets, scores, names, reference, top):
    """Accumulate integer match counts and reference logit gaps."""
    for i, row in enumerate(rows):
        for j, (target, logits, best) in enumerate(zip(targets[i], scores[i], top[i])):
            for k, name in enumerate(names):
                prediction = row[name][j]
                result = compare_row(best, prediction, target, row[reference][j], logits[k])
                yield name, result


def compare_row(best, prediction, target, baseline, gap):
    return (1, int(best == prediction), int(prediction == target), int(best == target),
            int(baseline != prediction), int(gap == 0), int(gap > 1.0), gap)


def evaluate(model, job, batch):
    import torch
    inputs, labels = job['input'], job['labels']
    names = list(job['predictions'])
    n = len(labels[0])
    stats = {k: [0] * 8 for k in names}
    worst = {k: 0 for k in names}
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    input_device = model.model.embed_tokens.weight.device
    output_device = model.lm_head.weight.device
    for offset in range(0, len(inputs), batch):
        ids = order[offset:offset + batch]
        # Right pad. All positions we read precede the padding, so the
        # causal mask excludes it even for sequences of different lengths.
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(inputs[i] + labels[i][:-1]) for i in ids], batch_first=True
        ).to(input_device)
        hidden = model.model(x, use_cache=False, return_dict=True).last_hidden_state
        positions = torch.tensor([len(inputs[i]) - 1 for i in ids], device=hidden.device)
        positions = positions[:, None] + torch.arange(n, device=hidden.device)
        ix = torch.arange(len(ids), device=hidden.device)
        vectors = hidden[ix[:, None], positions].to(output_device)
        logits = model.lm_head(vectors).float()
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite reference logits")
        values, best = logits.max(dim=-1)
        rows = [{k: job['predictions'][k][i] for k in names} for i in ids]
        picks = torch.tensor([[r[k] for k in names] for r in rows], device=logits.device)
        gaps = values[..., None] - logits.gather(-1, picks.transpose(1, 2))
        for name, result in compare(rows, [labels[i] for i in ids], gaps.tolist(),
                                    names, job['reference'], best.tolist()):
            stats[name] = [a + b for a, b in zip(stats[name], result)]
            worst[name] = max(worst[name], result[-1])
        del hidden, vectors, logits
    for name in names:
        count, agree, target, ref_target, diff, ties, large, gap = stats[name]
        assert count == n * len(inputs)
        yield [job['tp'], 4 // job['tp'], job['chunk'], len(inputs), job['prompt'], n,
               job['reference'], name, count, agree, ties, target, ref_target, diff, large,
               round(gap / count, 6), worst[name]]


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--gpus", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    layers = cfg.num_hidden_layers
    device_map = {
        'model.embed_tokens': 0, 'model.rotary_emb': 0,
        'model.norm': args.gpus - 1, 'lm_head': args.gpus - 1,
        **{f'model.layers.{i}': i * args.gpus // layers for i in range(layers)}
    }
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map=device_map, local_files_only=True
    ).eval()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('tp pp chunk c prompt output reference mode positions hf_match hf_tied_best '
                    'target_match hf_target_match base_diff hf_gap_over_1 mean_gap max_gap'.split())
    with torch.inference_mode():
        for file in args.predictions:
            for raw in file.read_text().splitlines():
                writer.writerows(evaluate(model, json.loads(raw), args.batch))
                sys.stdout.flush()


if __name__ == '__main__':
    main()
