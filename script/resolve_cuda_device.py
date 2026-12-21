#!/usr/bin/env python3

import argparse
import csv
import subprocess
import sys


def query_gpus():
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,compute_cap",
        "--format=csv,noheader",
    ]
    out = subprocess.check_output(cmd, text=True)
    rows = []
    for row in csv.reader(out.splitlines()):
        if len(row) < 4:
            continue
        index, uuid, name, compute_cap = [item.strip() for item in row[:4]]
        try:
            major = int(str(compute_cap).split(".")[0])
        except Exception:
            major = -1
        rows.append(
            {
                "index": index,
                "uuid": uuid,
                "name": name,
                "compute_cap": compute_cap,
                "major": major,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Resolve a human GPU index to a CUDA_VISIBLE_DEVICES-safe UUID."
    )
    parser.add_argument("gpu", help="Physical nvidia-smi index, UUID, or comma-separated list.")
    parser.add_argument(
        "--max-supported-major",
        type=int,
        default=9,
        help="Reject GPUs with compute capability above this major version.",
    )
    args = parser.parse_args()

    tokens = [token.strip() for token in args.gpu.split(",") if token.strip()]
    if not tokens:
        raise SystemExit("No GPU id was provided.")

    try:
        gpus = query_gpus()
    except Exception as exc:
        print(
            f"Warning: failed to query nvidia-smi ({exc}). Using input as-is.",
            file=sys.stderr,
        )
        print(",".join(tokens))  # without this CUDA_VISIBLE_DEVICES became "" and every stage ran on the CPU
        return

    by_index = {gpu["index"]: gpu for gpu in gpus}
    by_uuid = {gpu["uuid"]: gpu for gpu in gpus}
    resolved = []

    for token in tokens:
        gpu = by_uuid.get(token) or by_index.get(token)
        if gpu is None:
            raise SystemExit(f"GPU '{token}' was not found by nvidia-smi.")
        if gpu["major"] > args.max_supported_major:
            raise SystemExit(
                f"GPU {token} resolves to unsupported {gpu['name']} "
                f"(compute capability {gpu['compute_cap']}). Use an RTX 3090 index/UUID."
            )
        resolved.append(gpu["uuid"])

    print(",".join(resolved))


if __name__ == "__main__":
    main()
