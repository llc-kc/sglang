"""Time uncached encoder-only prefill over HTTP without a decode peer."""

import argparse
import random
import statistics
import time

import requests
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:32121")
    parser.add_argument("--bootstrap-port", type=int, default=28998)
    parser.add_argument("--world", default=4, type=int, choices=(4,))
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    batch = args.batch_size if args.batch_size is not None else args.world
    if batch < 1 or args.repeats < 1:
        parser.error("Batch size and repeats must be positive")
    for rows in (4096, 6144):
        durations = []
        for step in range(args.repeats + 1):
            rng = random.Random(rows + step + args.seed)
            room = rows + 40000 + step * batch
            # The PD decoder owns the final 128 tokens.
            payload = {
                "input_ids": [
                    [rng.randrange(100, 5000) for _ in range(rows + 128)]
                    for _ in range(batch)
                ],
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "bootstrap_host": [FAKE_BOOTSTRAP_HOST] * batch,
                "bootstrap_port": [args.bootstrap_port] * batch,
                "bootstrap_room": list(range(room, room + batch)),
            }
            start = time.perf_counter()
            response = requests.post(
                args.url.rstrip("/") + "/generate", json=payload, timeout=300
            )
            durations.append(time.perf_counter() - start)
            response.raise_for_status()
            results = response.json()
            if len(results) != batch:
                raise RuntimeError("Incomplete prefill batch")
            for result in results:
                info = result["meta_info"]
                if (
                    info["prompt_tokens"] != rows
                    or info["cached_tokens"] != 0
                    or info["finish_reason"]["type"] != "length"
                ):
                    raise RuntimeError(f"Unexpected prefill response: {info}")
        median = statistics.median(durations[1:])
        print(
            f"rows={rows} batch={batch} median={median:.4f}s "
            f"tokens/s={rows * batch / median:.1f} times={durations}",
            flush=True,
        )


if __name__ == "__main__":
    main()
