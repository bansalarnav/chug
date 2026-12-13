"""Benchmark a local vLLM OpenAI server. Match paired.rs synthetic inputs."""
import argparse
import asyncio
import csv
import sys
import time

import aiohttp


async def run(phase, points, port):
    prefill = phase == "prefill"
    url = f"http://127.0.0.1:{port}"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["phase", "concurrency", "input_tokens", "output_tokens",
                     "trial", "engine", "elapsed_s", "tok_s", "preemptions"])
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True)) as client:
        async def preemptions():
            async with client.get(url + "/metrics") as response:
                lines = (await response.text()).splitlines()
            values = [float(line.split()[1]) for line in lines
                      if line.startswith("vllm:num_preemptions_total{")]
            return int(sum(values)) if values else None

        async def request(prompt, output):
            payload = dict(model="qwen3-32b", prompt=prompt, temperature=0,
                           max_tokens=output, ignore_eos=True, stream=False,
                           skip_special_tokens=False)
            async with client.post(url + "/v1/completions", json=payload) as response:
                data = await response.json()
                if response.status != 200:
                    raise RuntimeError(str(data)[:500])
                usage = data["usage"]
                if (usage["prompt_tokens"], usage["completion_tokens"]) != (len(prompt), output):
                    raise RuntimeError(usage)

        for point in points:
            c, n, output = (1, point, 1) if prefill else (point, 128, 128)
            prompts = [[1000 + (131*r + 17*t) % 30000 for t in range(n)] for r in range(c)]
            await asyncio.gather(*(request(p, min(output, 4)) for p in prompts))
            for trial in range(3):
                before = await preemptions()
                start = time.perf_counter()
                await asyncio.gather(*(request(p, output) for p in prompts))
                elapsed = time.perf_counter() - start
                after = await preemptions()
                count = after - before if None not in (before, after) else ""
                rate = (n if prefill else c*output) / elapsed
                writer.writerow([phase, c, n, output, trial, "vllm", f"{elapsed:.6f}",
                                 f"{rate:.3f}", count])
                sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prefill", "decode"])
    parser.add_argument("points")
    parser.add_argument("--port", type=int, default=18371)
    args = parser.parse_args()
    asyncio.run(run(args.phase, list(map(int, args.points.split(","))), args.port))
