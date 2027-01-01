"""Optimizer & EMA builders: AdamW, CPUAdamW offload (from v1), PyTorch Muon, and pinned CPU EMA."""
from typing import Any

import torch


class CPUAdamW(torch.optim.Optimizer):
    """Ported from v1 offload.py: AMP unscales/clips live GPU grads before stepping CPU masters."""

    def __init__(self, parameters, **options):
        values = [p for p in parameters if isinstance(p, torch.nn.Parameter) and p.requires_grad]
        if not values:
            raise ValueError("CPUAdamW requires at least one trainable parameter.")
        super().__init__(values, options)
        self.masters: list[torch.nn.Parameter] = []
        self.buffers: list[torch.Tensor] = []
        self.device = values[0].device
        self.pinned = self.device.type == "cuda"
        for p in values:
            host = torch.empty(p.shape, dtype=torch.float32, device="cpu", pin_memory=self.pinned)
            host.copy_(p.detach().float())
            self.masters.append(torch.nn.Parameter(host))
            self.buffers.append(torch.empty_like(host, pin_memory=self.pinned))
        inner_opts = dict(options)
        inner_opts.pop("fused", None)
        use_foreach = inner_opts.pop("foreach", True)
        self.inner = torch.optim.AdamW(self.masters, foreach=use_foreach, **inner_opts)
        self.state = self.inner.state

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("CPUAdamW uses precomputed gradients")
        group = self.param_groups[0]
        params = group["params"]
        for p, master, buf in zip(params, self.masters, self.buffers, strict=True):
            if p.grad is None:
                master.grad = None
            else:
                g = p.grad if p.grad.dtype == torch.float32 else p.grad.float()
                buf.copy_(g, non_blocking=self.pinned)
                master.grad = buf
        if self.pinned:
            torch.cuda.current_stream(self.device).synchronize()
        for k in ("lr", "weight_decay", "betas", "eps", "amsgrad"):
            if k in group:
                self.inner.param_groups[0][k] = group[k]
        self.inner.step()
        for p, master in zip(params, self.masters, strict=True):
            p.copy_(master if p.dtype == torch.float32 else master.to(p.dtype), non_blocking=self.pinned)

    def state_dict(self):
        return self.inner.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        self.inner.load_state_dict(state_dict)
        self.state = self.inner.state
        for p, master in zip(self.param_groups[0]["params"], self.masters, strict=True):
            master.copy_(p.detach().float())
        for k in ("lr", "weight_decay", "betas", "eps", "amsgrad"):
            if k in self.inner.param_groups[0]:
                self.param_groups[0][k] = self.inner.param_groups[0][k]


class EMAUpdater:
    """Ported from v1 engine.py: supports GPU EMA or async pinned-memory CPU EMA offload."""

    def __init__(self, net, ema, optimizer=None):
        self.net, self.ema = net, ema
        self.pending = None
        self.stage = None
        self.masters = None
        ema_params = list(ema.parameters()) if ema is not None else []
        net_params = list(net.parameters()) if net is not None else []
        if ema_params and ema_params[0].device.type == "cpu":
            if isinstance(optimizer, CPUAdamW):
                self.masters = optimizer.masters
            elif net_params and net_params[0].is_cuda:
                self.stage = [torch.empty_like(p, device="cpu", pin_memory=True) for p in net_params]

    def finish(self) -> None:
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    @torch.no_grad()
    def __call__(self, decay: float, pool=None) -> None:
        if self.ema is None:
            return
        self.finish()
        target = list(self.ema.parameters())
        source = list(self.net.parameters())
        if self.stage is not None:
            for host, gpu in zip(self.stage, source, strict=True):
                host.copy_(gpu, non_blocking=True)
            torch.cuda.current_stream(source[0].device).synchronize()
            source = self.stage
            if pool is not None:
                self.pending = pool.submit(torch._foreach_lerp_, target, source, 1.0 - decay)
                return
        elif self.masters is not None:
            source = self.masters
        torch._foreach_lerp_(target, source, 1.0 - decay)


class CombinedOptimizer:
    """Pairs torch.optim.Muon for 2D block matrices with AdamW for all other parameters."""

    def __init__(self, adamw: torch.optim.Optimizer, muon: torch.optim.Optimizer):
        self.adamw = adamw
        self.muon = muon
        self.param_groups = adamw.param_groups + muon.param_groups

    @property
    def state(self) -> dict:
        out = {}
        out.update(self.adamw.state)
        out.update(self.muon.state)
        return out

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = self.adamw.step(closure)
        self.muon.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "combined_muon_adamw",
            "adamw": self.adamw.state_dict(),
            "muon": self.muon.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("kind") != "combined_muon_adamw":
            raise ValueError("Optimizer state does not match combined Muon+AdamW optimizer.")
        self.adamw.load_state_dict(state_dict["adamw"])
        self.muon.load_state_dict(state_dict["muon"])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups


def _split_muon_params(net) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Route strictly 2D internal transformer/projector weights to Muon; everything else to AdamW."""
    excluded = ("adaln", "modulate", "final_mod", "norm", "embed", "reg_tokens", "table")
    muon_params: list[torch.nn.Parameter] = []
    adam_params: list[torch.nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        is_hidden_matrix = (
            p.ndim == 2
            and (
                name.startswith("blocks.")
                or name.startswith("encoder.")
                or name.startswith("decoder.")
                or name.startswith("text_adapter.")
                or name.startswith("skip_projs.")
            )
            and not any(tok in low for tok in excluded)
        )
        if is_hidden_matrix:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params


def build_optimizer(net, t: dict, lr: float, amp: bool):
    opt_kind = str(t.get("optimizer", "adamw")).lower()
    wd = float(t["weight_decay"])
    if bool(t.get("optimizer_cpu", False)):
        if opt_kind == "muon":
            print("Note: optimizer_cpu=true uses CPUAdamW offload instead of Muon.", flush=True)
        return CPUAdamW(net.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999), foreach=True)
    if opt_kind == "muon":
        if hasattr(torch.optim, "Muon"):
            muon_params, adam_params = _split_muon_params(net)
            if muon_params and adam_params:
                adam = _make_adamw(adam_params, lr, wd, amp)
                muon = torch.optim.Muon(
                    muon_params,
                    lr=float(t.get("muon_lr", lr)),
                    weight_decay=wd,
                    momentum=float(t.get("muon_momentum", 0.95)),
                    nesterov=True,
                )
                return CombinedOptimizer(adam, muon)
        else:
            print("Warning: torch.optim.Muon unavailable in this PyTorch build; falling back to AdamW.", flush=True)
    return _make_adamw(list(net.parameters()), lr, wd, amp)


def _make_adamw(params, lr: float, wd: float, amp: bool):
    if amp:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.999), fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.999), foreach=amp)
