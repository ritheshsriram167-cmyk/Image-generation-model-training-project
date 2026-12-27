import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.core import read
from src.data.encoding import tokenize


class Text:
    def __init__(self, c: dict, device: torch.device):
        from transformers import AutoTokenizer, T5EncoderModel
        name = c["models"]["text"]
        self.device = device
        self.length = c["data"]["tokens"]
        self.tok = AutoTokenizer.from_pretrained(name)
        self.encoder = T5EncoderModel.from_pretrained(name, use_safetensors=True)
        self.encoder.eval().requires_grad_(False).to("cpu" if c["train"]["text_cpu"] else device)
        self.empty = self.ids([""])[0]
        self.capacity = c["train"]["text_cache_mb"] * 2**20 if c["train"]["text_cpu"] else 0
        self.used = 0
        self.cache = OrderedDict()

    def ids(self, texts: list[str]) -> torch.Tensor:
        return tokenize(self.tok, texts, self.length)

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor) -> tuple:
        # T5 uses right padding. Keep EOS for the empty CFG sequence.
        lengths = ids.ne(self.tok.pad_token_id).sum(1).clamp_min(1)
        ids = ids[:, :int(lengths.max())].to(self.encoder.device, dtype=torch.long, non_blocking=True)
        mask = ids.ne(self.tok.pad_token_id)
        if not self.capacity:
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            return hidden.to(self.device), mask.to(self.device)
        keys = [row[:int(n)].numpy().tobytes() for row, n in zip(ids, lengths)]
        values = {}
        missing = {}
        for i, key in enumerate(keys):
            if key in self.cache:
                self.cache.move_to_end(key)
                values[key] = self.cache[key]
            else:
                missing[key] = i
        if missing:
            idx = list(missing.values())
            h = self.encoder(input_ids=ids[idx], attention_mask=mask[idx]).last_hidden_state
            for key, row, i in zip(missing, h, idx):
                value = row[:int(lengths[i])].clone()
                values[key] = self.cache[key] = value
                self.used += value.nbytes
                while self.used > self.capacity:
                    self.used -= self.cache.popitem(last=False)[1].nbytes
        hidden = torch.nn.utils.rnn.pad_sequence([values[k] for k in keys], batch_first=True)
        return hidden.to(self.device), mask.to(self.device)


class Batches:
    def __init__(self, c: dict, folder: Path):
        self.folder, self.t = folder, c["train"]
        m = read(folder / "manifest.json")
        self.files, self.stride = list(m["shards"]), c["data"]["shard"]
        self.depth = c["performance"]["prefetch"]
        budget = c["performance"]["shard_cache_mb"] * 2**20
        capacity = max(1, min(512, budget // max(m["shards"].values())))
        files = self.files
        self.shard = lru_cache(capacity)(lambda idx: load_file(folder / files[idx]))
        self.offsets = m.get("pair_offsets")
        self.fingerprint = m["fingerprint"]
        self.seed = self.t["seed"]
        order = torch.randperm(m["encoded"], generator=torch.Generator().manual_seed(self.seed))
        n = max(1, round(len(order) * self.t["validation_fraction"]))
        self.train = order[:self.t["overfit"] or len(order)-n]
        self.val = order[len(self.train):]
        if not len(self.val) or not len(self.train):
            raise ValueError("Need both training and validation images.")

    def pairs(self, indices):
        path = self.folder / "pairs.json"
        if not self.offsets:  # Older prepared workspaces
            rows = read(path)
            return [rows[i] for i in indices]
        selected = {}
        for pos, i in enumerate(indices):
            shard, row = divmod(i, self.stride)
            selected.setdefault(shard, []).append((pos, row))
        result = [None] * len(indices)
        with path.open("rb") as file:
            for shard, picks in selected.items():
                start, length = self.offsets[shard]
                file.seek(start)
                rows = json.loads(b"[" + file.read(length) + b"]")
                for pos, row in picks:
                    result[pos] = rows[row]
        return result

    @lru_cache(maxsize=2)
    def epoch(self, number: int) -> torch.Tensor:
        rng = torch.Generator().manual_seed(self.seed + number + 1)
        return self.train[torch.randperm(len(self.train), generator=rng)]

    def indices(self, micro: int, rank: int) -> list[int]:
        batch = self.t["batch"]
        start = (micro * self.t["gpus"] + rank) * batch
        return [int(self.epoch(i // len(self.train))[i % len(self.train)])
                for i in range(start, start + batch)]

    def load(self, indices: list[int], text: Text, seed: int | None = None) -> tuple:
        rng = torch.Generator().manual_seed(seed) if seed is not None else None
        latents, tokens = [], []
        for i in indices:
            file, row = divmod(i, self.stride)
            data = self.shard(file)
            z, token = data["latent"][row], data["ids"][row]
            if rng:
                flip, drop, short = torch.rand(3, generator=rng).tolist()
                if flip < self.t["flip_prob"] and data["flip"][row]:
                    z = z.flip(-1)
                if drop < self.t["null_prob"]:
                    token = text.empty
                elif short < self.t["short_prob"]:
                    token = data["short"][row]
            latents.append(z)
            tokens.append(token)
        return torch.stack(latents), torch.stack(tokens)

    @staticmethod
    def transfer(batch, text):
        z, ids = batch
        return z.to(text.device, dtype=torch.float32, non_blocking=True), *text(ids)

    def get(self, indices: list[int], text: Text, seed: int | None = None) -> tuple:
        return self.transfer(self.load(indices, text, seed), text)

    @contextmanager
    def prefetch(self, rank, text):
        """Overlap CPU shard reads and augmentation with compute. T5 stays on the rank thread."""
        def load(micro):
            seed = self.seed + micro * self.t["gpus"] + rank
            batch = self.load(self.indices(micro, rank), text, seed)
            if text.device.type == "cuda":
                with torch.cuda.device(text.device):
                    return tuple(t.pin_memory() for t in batch)
            return batch

        if not self.depth:
            yield lambda micro: self.transfer(load(micro), text)
            return
        pending = {}
        pool = ThreadPoolExecutor(1)
        def take(micro):
            if not pending:
                for i in range(micro, micro + self.depth):
                    pending[i] = pool.submit(load, i)
            batch = pending.pop(micro).result()
            pending[micro+self.depth] = pool.submit(load, micro+self.depth)
            return self.transfer(batch, text)
        try:
            yield take
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
