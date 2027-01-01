"""Combine completed seed pairs across sessions without extracting any zip members."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from common import progress
from report import summarize, verdict


def combine(inputs):
    matches = {}
    template = None
    for path in inputs:
        with ZipFile(path) as bundle:
            if bundle.getinfo("results.json").file_size > 96*2**20:
                raise ValueError("Unexpected report size")
            data = json.loads(bundle.read("results.json"))
        cfg = {k: v for k, v in data["config"].items() if k not in ("run", "seeds", "previews", "share_prompts")}
        identity = (cfg, data["preparation"]["fingerprint"], data["preparation"]["model_revisions"])
        if template is None:
            template = identity
        if template != identity:
            raise ValueError("Dataset, split, software or settings differ. These runs cannot be pooled.")
        for row in data["runs"]:
            key = row["size"], row["seed"]
            if key in matches:
                if matches[key] == row:
                    continue
                raise ValueError(f"Different reports for {key}. Each training seed must be independent.")
            if ([arm["arm"] for arm in row["train"]] != ["baseline", "candidate"] or
                    len(set(arm["initial_hash"] for arm in row["train"])) != 1 or
                    any(item["split"] != "test" or item["step"] != cfg["updates"] or
                        len(item["hits"]) != cfg["holdout"] for item in row["held_out"])):
                raise ValueError(f"Invalid matched pair for {key}")
            matches[key] = row
    if not matches:
        raise ValueError("No complete pairs")
    seeds = sorted({seed for _, seed in matches})
    config = dict(template[0], seeds=seeds)
    scales = []
    for n in config["sizes"]:
        if any((n, s) not in matches for s in seeds):
            raise ValueError("Each seed needs a completed pair at every dataset size")
        group = [matches[n, s] for s in seeds]
        metric = summarize([p["held_out"] for p in group], [p["train"] for p in group], config)
        scales.append(dict(size=n, pairs=len(seeds), **metric))
        progress("combined", f"{n} · {metric['base']:.2%} → {metric['candidate']:.2%}")
    return dict(config=config, fingerprint=template[1], scales=scales, decision=verdict(config, scales, True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = combine(args.reports)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    progress("combined", result["decision"])
