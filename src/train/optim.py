"""Optimizer & EMA builders: AdamW, CPUAdamW offload (from v1), PyTorch Muon, and pinned CPU EMA."""
from typing import Any

import torch


_NO_DECAY_TOKENS = (
    "bias",
    "norm",
    "adaln_table",
    "final_table",
    "reg_tokens",
    "memory_bank",
    "skip_gates",
    "v_res_logit",
    "cond_gate",
)


def split_decay_groups(named_params, wd: float) -> list[dict[str, Any]]:
    """Split trainable (name, param) pairs into weight-decay and no-decay AdamW groups."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, p in named_params:
        if not isinstance(p, torch.nn.Parameter) or not p.requires_grad:
            continue
        low = str(name).lower()
        if p.ndim <= 1 or any(tok in low for tok in _NO_DECAY_TOKENS):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(wd)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def resolved_optimizer_name(t: dict) -> str:
    """Return the actual optimizer family build_optimizer resolves to on this runtime."""
    opt_kind = str(t.get("optimizer", "adamw")).lower()
    if bool(t.get("optimizer_cpu", False)):
        return "adamw"
    if opt_kind == "muon" and hasattr(torch.optim, "Muon"):
        return "muon"
    return "adamw"


class CPUAdamW(torch.optim.Optimizer):
    """Ported from v1 offload.py: AMP unscales/clips live GPU grads before stepping CPU masters.

    Supports both bare parameter iterables (single group) and param-group dicts
    `[{'params': ..., 'weight_decay': ...}, ...]`.
    """

    def __init__(self, parameters, **options):
        raw = list(parameters)
        if not raw:
            raise ValueError("CPUAdamW requires at least one trainable parameter.")
        if isinstance(raw[0], dict):
            filtered_groups = []
            for g in raw:
                g_params = [p for p in g["params"] if isinstance(p, torch.nn.Parameter) and p.requires_grad]
                if not g_params:
                    continue
                g_copy = {k: v for k, v in g.items() if k != "params"}
                g_copy["params"] = g_params
                filtered_groups.append(g_copy)
            if not filtered_groups:
                raise ValueError("CPUAdamW requires at least one trainable parameter.")
            init_arg: Any = filtered_groups
        else:
            values = [p for p in raw if isinstance(p, torch.nn.Parameter) and p.requires_grad]
            if not values:
                raise ValueError("CPUAdamW requires at least one trainable parameter.")
            init_arg = values
        super().__init__(init_arg, options)
        self._group_masters: list[list[torch.nn.Parameter]] = []
        self._group_buffers: list[list[torch.Tensor]] = []
        self.masters: list[torch.nn.Parameter] = []
        self.buffers: list[torch.Tensor] = []
        self.master_map: dict[int, torch.nn.Parameter] = {}
        first_p = self.param_groups[0]["params"][0]
        self.device = first_p.device
        self.pinned = self.device.type == "cuda"
        inner_groups = []
        for group in self.param_groups:
            g_masters: list[torch.nn.Parameter] = []
            g_buffers: list[torch.Tensor] = []
            for p in group["params"]:
                host = torch.empty(p.shape, dtype=torch.float32, device="cpu", pin_memory=self.pinned)
                host.copy_(p.detach().float())
                master = torch.nn.Parameter(host)
                buf = torch.empty_like(host, pin_memory=self.pinned)
                g_masters.append(master)
                g_buffers.append(buf)
                self.masters.append(master)
                self.buffers.append(buf)
                self.master_map[id(p)] = master
            self._group_masters.append(g_masters)
            self._group_buffers.append(g_buffers)
            g_opts = {k: v for k, v in group.items() if k not in ("params", "fused", "foreach")}
            g_opts["params"] = g_masters
            inner_groups.append(g_opts)
        inner_opts = dict(options)
        inner_opts.pop("fused", None)
        use_foreach = inner_opts.pop("foreach", True)
        self.inner = torch.optim.AdamW(inner_groups, foreach=use_foreach, **inner_opts)
        self.state = self.inner.state

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("CPUAdamW uses precomputed gradients")
        for group, inner_group, g_masters, g_buffers in zip(
            self.param_groups, self.inner.param_groups, self._group_masters, self._group_buffers, strict=True
        ):
            for p, master, buf in zip(group["params"], g_masters, g_buffers, strict=True):
                if p.grad is None:
                    master.grad = None
                else:
                    g = p.grad if p.grad.dtype == torch.float32 else p.grad.float()
                    buf.copy_(g, non_blocking=self.pinned)
                    master.grad = buf
            for k in ("lr", "weight_decay", "betas", "eps", "amsgrad"):
                if k in group:
                    inner_group[k] = group[k]
        if self.pinned:
            torch.cuda.current_stream(self.device).synchronize()
        self.inner.step()
        for group, g_masters in zip(self.param_groups, self._group_masters, strict=True):
            for p, master in zip(group["params"], g_masters, strict=True):
                p.copy_(master if p.dtype == torch.float32 else master.to(p.dtype), non_blocking=self.pinned)

    def state_dict(self):
        return self.inner.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        self.inner.load_state_dict(state_dict)
        self.state = self.inner.state
        for group, inner_group, g_masters in zip(
            self.param_groups, self.inner.param_groups, self._group_masters, strict=True
        ):
            for p, master in zip(group["params"], g_masters, strict=True):
                master.copy_(p.detach().float())
            for k in ("lr", "weight_decay", "betas", "eps", "amsgrad"):
                if k in inner_group:
                    group[k] = inner_group[k]


class EMAUpdater:
    """Ported from v1 engine.py: supports GPU EMA or async pinned-memory CPU EMA offload."""

    def __init__(self, net, ema, optimizer=None):
        self.net, self.ema = net, ema
        self.pending = None
        self.stage = None
        self.masters = None
        self._pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        if net is not None and ema is not None:
            # Filter requires_grad consistently with CPUAdamW so multi-group masters match 1:1.
            self._pairs = [
                (np_, ep_)
                for np_, ep_ in zip(net.parameters(), ema.parameters(), strict=True)
                if np_.requires_grad
            ]
        ema_params = [ep_ for _, ep_ in self._pairs]
        net_params = [np_ for np_, _ in self._pairs]
        if ema_params and ema_params[0].device.type == "cpu":
            if isinstance(optimizer, CPUAdamW):
                self.masters = [optimizer.master_map[id(np_)] for np_ in net_params]
            elif net_params and net_params[0].is_cuda:
                self.stage = [torch.empty_like(p, device="cpu", pin_memory=True) for p in net_params]

    def finish(self) -> None:
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    @torch.no_grad()
    def __call__(self, decay: float, pool=None) -> None:
        if self.ema is None or not self._pairs:
            return
        self.finish()
        target = [ep_ for _, ep_ in self._pairs]
        source = [np_ for np_, _ in self._pairs]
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


def _split_muon_named_params(net) -> tuple[list[torch.nn.Parameter], list[tuple[str, torch.nn.Parameter]]]:
    """Route strictly 2D internal transformer/projector weights to Muon; everything else to AdamW."""
    excluded = ("adaln", "modulate", "final_mod", "norm", "embed", "reg_tokens", "table")
    muon_params: list[torch.nn.Parameter] = []
    adam_named: list[tuple[str, torch.nn.Parameter]] = []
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
            adam_named.append((name, p))
    return muon_params, adam_named


def _split_muon_params(net) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Backwards-compatible wrapper returning bare parameter lists."""
    muon_params, adam_named = _split_muon_named_params(net)
    return muon_params, [p for _, p in adam_named]


def build_optimizer(net, t: dict, lr: float, amp: bool):
    opt_kind = str(t.get("optimizer", "adamw")).lower()
    wd = float(t["weight_decay"])
    if bool(t.get("optimizer_cpu", False)):
        if opt_kind == "muon":
            print("Note: optimizer_cpu=true uses CPUAdamW offload instead of Muon.", flush=True)
        groups = split_decay_groups(net.named_parameters(), wd)
        return CPUAdamW(groups, lr=lr, weight_decay=wd, betas=(0.9, 0.999), foreach=True)
    if opt_kind == "muon":
        if hasattr(torch.optim, "Muon"):
            muon_params, adam_named = _split_muon_named_params(net)
            if muon_params and adam_named:
                adam = _make_adamw(adam_named, lr, wd, amp)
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
    return _make_adamw(list(net.named_parameters()), lr, wd, amp)


def _make_adamw(params, lr: float, wd: float, amp: bool):
    raw = list(params)
    if raw and isinstance(raw[0], dict):
        groups = raw
    elif raw and isinstance(raw[0], tuple) and len(raw[0]) == 2 and isinstance(raw[0][0], str):
        groups = split_decay_groups(raw, wd)
    else:
        decay = [p for p in raw if isinstance(p, torch.nn.Parameter) and p.requires_grad and p.ndim > 1]
        no_decay = [p for p in raw if isinstance(p, torch.nn.Parameter) and p.requires_grad and p.ndim <= 1]
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": float(wd)})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
    if amp:
        try:
            return torch.optim.AdamW(groups, lr=lr, weight_decay=wd, betas=(0.9, 0.999), fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=lr, weight_decay=wd, betas=(0.9, 0.999), foreach=amp)
