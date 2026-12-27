"""CPU AdamW with normal GPU parameter groups for DDP and AMP gradient checks."""
import torch


class CPUAdamW(torch.optim.Optimizer):
    """AMP unscales and clips live gradients before step copies them to host memory."""

    def __init__(self, parameters, **options):
        values = list(parameters)
        super().__init__(values, options)
        self.masters = []
        self.buffers = []
        self.device = values[0].device
        self.pinned = self.device.type == "cuda"
        for p in values:
            host = torch.empty_like(p, device="cpu", pin_memory=self.pinned)
            host.copy_(p.detach())
            self.masters.append(torch.nn.Parameter(host))
            self.buffers.append(torch.empty_like(host, pin_memory=self.pinned))
        self.inner = torch.optim.AdamW(self.masters, foreach=options.pop("foreach", True), **options)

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
                buf.copy_(p.grad, non_blocking=self.pinned)
                master.grad = buf
        if self.pinned:
            torch.cuda.current_stream(self.device).synchronize()
        self.inner.param_groups[0]["lr"] = group["lr"]
        self.inner.step()
        for p, master in zip(params, self.masters, strict=True):
            p.copy_(master, non_blocking=self.pinned)

    def state_dict(self):
        return self.inner.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        self.inner.load_state_dict(state_dict)
        for p, master in zip(self.param_groups[0]["params"], self.masters, strict=True):
            master.copy_(p)
        self.param_groups[0]["lr"] = self.inner.param_groups[0]["lr"]
