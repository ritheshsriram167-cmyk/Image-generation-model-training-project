"""Phase 3 tests: DiT param count, rectified flow convention, deterministic Euler CFG, overfit test."""
import torch

from src.config import legacy_model, load_config
from src.model.dit import DiT, count_parameters
from src.model.flow import flow_loss
from src.model.sample import euler_sample


def test_dit_full_param_count_and_mask():
    c = load_config()
    m = dict(legacy_model(c["model"]), latent=32)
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


def test_ssim_signed_latent_inversion_penalized():
    from src.metrics import compute_latent_cqi, ssim_2pass_components

    torch.manual_seed(7)
    t = torch.randn(2, 4, 32, 32)
    p = -t
    sim, err = ssim_2pass_components(p, t, data_range=(t.std(dim=(1, 2, 3), keepdim=True) * 6.0).clamp_min(1.0))
    assert float(sim.mean().item()) < 0.2
    assert float(err.mean().item()) > 0.5
    assert compute_latent_cqi(p, t) < 30.0
    assert compute_latent_cqi(t, t) == 100.0


def test_schfr_calibration_w_mean_roundtrip_and_already_reduced():
    from src.model.flow import SCHFRCalibration

    cal = SCHFRCalibration(bins=8, device=torch.device("cpu"))
    cal._w_mean.fill_(1.73)
    cal.bin_errors.copy_(torch.linspace(0.5, 2.0, 8))
    cal.global_error.fill_(1.25)
    cal.curriculum_alpha = 0.65
    cal.updates = 12
    snap = cal.snapshot_tensor()
    as_dict = cal.to_dict()

    cal_from_snap = SCHFRCalibration(bins=8, device=torch.device("cpu"))
    cal_from_snap.restore(snap)
    assert abs(float(cal_from_snap._w_mean.item()) - 1.73) < 1e-5
    assert cal_from_snap.updates == 12

    cal_from_dict = SCHFRCalibration(bins=8, device=torch.device("cpu"))
    cal_from_dict.restore(as_dict)
    assert abs(float(cal_from_dict._w_mean.item()) - 1.73) < 1e-4
    assert cal_from_dict.updates == 12
    assert abs(cal_from_dict.curriculum_alpha - 0.65) < 1e-4

    # When _already_reduced=True, commit must clear flag and not call dist.all_reduce.
    cal_from_dict.distributed = True
    cal_from_dict._already_reduced = True
    cal_from_dict.commit(curriculum_alpha=0.7, sync=True)
    assert cal_from_dict._already_reduced is False
    assert cal_from_dict.updates == 13
