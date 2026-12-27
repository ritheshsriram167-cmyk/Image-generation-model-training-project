import torch

from src.core import config
from src.model.dit import DiT
from src.model.flow import integrate, objective


def test_network():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    with torch.device("meta"):
        n = sum(p.numel() for p in DiT(**config()["network"]).parameters())
    print(n)
    assert 38e6 < n < 42e6
    model = DiT(32, 2, 4, 2, 16, 4)
    model.checkpoint_blocks = True
    z, hidden = torch.randn(2, 4, 4, 4), torch.randn(2, 3, 16)
    mask = torch.ones(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = objective(model, z, hidden, mask, torch.Generator().manual_seed(0))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 3
    out = integrate(model.eval(), z[:1], hidden, mask, 3, 2)
    assert out.shape == z[:1].shape
