# Private research snapshot of Fixed SC-HFR, source revision 93cc405.
import math


def lr_at_step(t: dict, step: int, lr_factor: float = 1.0, *, total_override: int | None = None,
               no_decay: bool = False, progress: float | None = None) -> float:
    """One-based successful updates. Finite cycle runs decay by successful image count."""
    total = max(1, int(total_override if total_override is not None else t["total_steps"]))
    warmup = min(int(t["warmup_steps"]), max(1, total // 2))
    peak = float(t["lr"]) * lr_factor
    floor = float(t["final_lr"]) * lr_factor
    if step <= warmup and warmup:
        return peak * max(0, step) / warmup
    if no_decay or total == 1:
        return peak
    policy = t.get("lr_schedule", "hold_cosine")
    start = {"cosine": 0.0, "wsd": 0.70, "hold_cosine": 0.80}[policy]
    if progress is None:
        start = max(1, warmup, int(total * start)) / total
        progress = step / total
    elif policy == "cosine":
        start = max(1, warmup) / total
    if progress <= start:
        return peak
    frac = min(1.0, (progress - start) / (1.0 - start))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))
