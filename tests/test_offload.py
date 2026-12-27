import copy
from collections import OrderedDict
from types import SimpleNamespace

import torch

from src.data.encoding import Captioner, adaptive_batches, normalize_caption
from src.train.batches import Text
from src.train.offload import CPUAdamW


def test_retry_caption_and_reduce_batch():
    groups = []
    def operation(files):
        groups.append(len(files))
        if len(files) > 2:
            raise torch.cuda.OutOfMemoryError("simulated")
        return files
    results = list(adaptive_batches(list(range(9)), 8, operation, "test"))
    assert [x for part, _ in results for x in part] == list(range(9))
    assert groups == [8, 4, 2, 2, 2, 2, 1]
    model = Captioner.__new__(Captioner)
    model.batch = 2
    model.retry = True
    model.recovered = 0
    def generate(files, task):
        return ["red bird flying"] if task == "<CAPTION>" else ["bird bird bird", "sunny city street"]
    model.generate = generate
    assert model(["a", "b"]) == ["red bird flying", "sunny city street"]
    assert model.recovered == 1
    assert normalize_caption(" The image shows a red apple. </s>") == "a red apple."


def test_optimizer_and_resume():
    a = torch.nn.Linear(5, 4)
    b = copy.deepcopy(a)
    kwargs = dict(lr=.001, foreach=False)
    reference = torch.optim.AdamW(a.parameters(), **kwargs)
    actual = CPUAdamW(b.parameters(), **kwargs)
    for step in range(6):
        if step == 3:
            state = copy.deepcopy(actual.state_dict())
            actual = CPUAdamW(b.parameters(), **kwargs)
            actual.load_state_dict(state)
        x = torch.randn(7, 5)
        for model, opt in [(a, reference), (b, actual)]:
            opt.param_groups[0]["lr"] = .0002*(step+1)
            opt.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
            opt.step()
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, atol=0, rtol=0)


def test_text_cache_mask_and_eviction():
    class Model:
        device = "cpu"
        calls = 0
        def __call__(self, input_ids, attention_mask):
            self.calls += 1
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))
    text = Text.__new__(Text)
    text.encoder, text.device = Model(), "cpu"
    text.tok = SimpleNamespace(pad_token_id=0)
    text.cache, text.capacity, text.used = OrderedDict(), 64, 0
    ids = torch.tensor([[3, 4, 1, 0], [1, 0, 0, 0], [3, 4, 1, 0]])
    h, mask = text(ids)
    assert mask.shape == (3, 3) and h[1, :, 0].tolist() == [1., 0., 0.]
    assert text(ids[:1])[0].equal(h[:1]) and text.encoder.calls == 1
    text.capacity = 8
    text(torch.tensor([[9, 1]]))
    assert text.used <= 8
