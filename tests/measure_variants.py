"""Offline single-variable trials. All artifacts remain under the supplied scratch root."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import run_benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    variants = [
        {}, {"validation_batch": 4}, {"group_shard_reads": True},
        {"length_buckets": True}, {"lr_schedule": "cosine"},
        {"preview_steps": 15}, {"preview_steps": 20}, {"preview_steps": 30},
        {"overlap": True},
    ]
    for trial in range(3):
        # Rotate the starting configuration to distribute cache and startup effects.
        offset = 3 * trial
        for options in variants[offset:] + variants[:offset]:
            result = run_benchmark(tiny=True, scratch=args.scratch, **options)
            assert result["consumed_images"] == 40 and result["images_kept"] == 40
