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

    def ids(self, texts: list[str]) -> torch.Tensor:
        return tokenize(self.tok, texts, self.length)

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor) -> tuple:
        ids = ids.long().to(self.encoder.device)
        mask = ids.ne(self.tok.pad_token_id)
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return hidden.to(self.device), mask.to(self.device)


class Batches:
    def __init__(self, c: dict, folder: Path):
        self.folder, self.t = folder, c["train"]
        m = read(folder / "manifest.json")
        self.files, self.stride = list(m["shards"]), c["data"]["shard"]
        self.fingerprint = m["fingerprint"]
        self.seed = self.t["seed"]
        order = torch.randperm(m["encoded"], generator=torch.Generator().manual_seed(self.seed))
        n = max(1, round(len(order) * self.t["validation_fraction"]))
        self.train = order[:self.t["overfit"] or len(order)-n]
        self.val = order[len(self.train):]
        if not len(self.val) or not len(self.train):
            raise ValueError("Need both training and validation images.")

    @lru_cache(maxsize=16)
    def shard(self, idx: int) -> dict:
        return load_file(self.folder / self.files[idx])

    @lru_cache(maxsize=2)
    def epoch(self, number: int) -> torch.Tensor:
        rng = torch.Generator().manual_seed(self.seed + number + 1)
        return self.train[torch.randperm(len(self.train), generator=rng)]

    def indices(self, micro: int, rank: int) -> list[int]:
        batch = self.t["batch"]
        start = (micro * self.t["gpus"] + rank) * batch
        return [int(self.epoch(i // len(self.train))[i % len(self.train)])
                for i in range(start, start + batch)]

    def get(self, indices: list[int], text: Text, seed: int | None = None) -> tuple:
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
        return (torch.stack(latents).to(text.device, dtype=torch.float32),
                *text(torch.stack(tokens)))
