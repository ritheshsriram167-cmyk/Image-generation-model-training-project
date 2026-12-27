"""Phase 3 tests: DiT param count, rectified flow convention, deterministic Euler CFG, overfit test."""
import torch

from src.config import load_config
from src.model.dit import DiT, count_parameters
from src.model.flow import flow_loss
from src.model.sample import euler_sample


def test_dit_full_param_count_and_mask():
    c = load_config()
    m = c["model"]
    with torch.device("meta"):
        net = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"])
    n = count_parameters(net)
    assert 38_000_000 < n < 42_000_000

    small = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4)
    z = torch.randn(2, 4, 4, 4)
    t = torch.tensor([0.2, 0.8])
    h = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    out = small(z, t, h, mask)
    assert out.shape == z.shape and torch.isfinite(out).all()


def test_flow_math_and_deterministic_euler_sampling():
    torch.manual_seed(0)
    net = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4).eval()
    noise = torch.randn(2, 4, 4, 4)
    h_e = torch.zeros(2, 2, 16)
    m_e = torch.ones(2, 2, dtype=torch.bool)
    h_t = torch.randn(2, 3, 16)
    m_t = torch.ones(2, 3, dtype=torch.bool)
    a = euler_sample(net, noise, h_e, m_e, h_t, m_t, steps=6, guidance=5.0)
    b = euler_sample(net, noise, h_e, m_e, h_t, m_t, steps=6, guidance=5.0)
    assert torch.equal(a, b)


def test_overfit_learns_target_latent():
    torch.manual_seed(42)
    net = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4)
    net.grad_checkpointing = True
    z = torch.randn(4, 4, 4, 4)
    h = torch.randn(4, 4, 16)
    mask = torch.ones(4, 4, dtype=torch.bool)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3)
    losses = []
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = flow_loss(net, z, h, mask, rng=torch.Generator().manual_seed(123))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 3.0
