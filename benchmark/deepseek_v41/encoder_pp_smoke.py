"""Exercise V4.1 encoder PP, including IPC slot reuse and chunking."""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:12121")
    parser.add_argument("--pp-size", type=int, choices=(2, 4), required=True)
    parser.add_argument(
        "--pd-prefill",
        action="store_true",
        help="Use SGLang's fake bootstrap on the Mooncake prefill worker. No decode peer is contacted.",
    )
    args = parser.parse_args()
    url = args.url.rstrip("/")
    response = requests.get(f"{url}/server_info", timeout=15)
    response.raise_for_status()
    info = response.json()
    if not (
        info["pp_size"] == args.pp_size
        and info["dsv41_encoder_only_prefill"]
        and info["disaggregation_mode"] == ("prefill" if args.pd_prefill else "null")
    ):
        raise RuntimeError("Expected an encoder with the requested PP size and role")
    chunk = info["chunked_prefill_size"]
    if chunk <= 0 or chunk + 1697 >= info["context_length"]:
        raise ValueError(
            "Use a positive chunk size with at least 1698 tokens of headroom"
        )

    def run(seed, length):
        bootstrap = {}
        expected = length
        if args.pd_prefill:
            # Same sentinel as SGLang's disaggregation HTTP warmup.
            bootstrap = {"bootstrap_host": "2.2.2.2", "bootstrap_room": seed + length}
            expected = max(0, length - 128) // 2 * 2
        ids = random.Random(seed).choices(range(32, 65536), k=length)
        response = requests.post(
            f"{url}/generate",
            json={
                "input_ids": ids,
                "sampling_params": {"max_new_tokens": int(args.pd_prefill)},
                **bootstrap,
            },
            timeout=300,
        )
        response.raise_for_status()
        result = response.json()
        meta = result["meta_info"]
        if (
            meta["prompt_tokens"] != expected
            or meta["completion_tokens"] != 0
            or result["output_ids"]
            or meta["finish_reason"]["type"] != "length"
        ):
            raise RuntimeError(f"Unexpected encoder result: {meta}")
        print(
            f"PP{args.pp_size} input={length} encoded={expected} cached={meta['cached_tokens']}",
            flush=True,
        )
        return meta["cached_tokens"]

    if args.pd_prefill:
        run(4216, 129)
    run(4217, chunk)
    with ThreadPoolExecutor(max_workers=4) as executor:
        hits = list(executor.map(run, range(4217, 4221), [chunk + 1697] * 4))
    # Req skips radix insertion for FAKE_BOOTSTRAP_HOST.
    if not args.pd_prefill and not info["disable_radix_cache"] and hits[0] == 0:
        raise RuntimeError("Repeated prefix missed the radix cache")


if __name__ == "__main__":
    main()
