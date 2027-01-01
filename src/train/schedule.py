"""Learning rate and event selection in dataset-local optimizer time."""
import math
from enum import IntFlag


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
    if policy not in ("cosine", "wsd", "hold_cosine"):
        raise ValueError(f"Unknown lr_schedule '{policy}'.")
    start = {"cosine": 0.0, "wsd": 0.70, "hold_cosine": 0.80}[policy]
    if progress is None:
        start = max(1, warmup, int(total * start)) / total
        progress = step / total
    else:
        progress = max(0.0, float(progress))
        start = (max(0, warmup) / total) if policy == "cosine" else max(start, warmup / total)
    if progress <= start:
        return peak
    frac = min(1.0, (progress - start) / (1.0 - start))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


class Event(IntFlag):
    STOP = 1
    SAVE = 2
    VALIDATE = 4
    PREVIEW = 8
    SCORE = 16
    KID = 32
    LOG = 64
    REQUEST = 128
    DEFER_KID = 256
    REPORT = 512


def periodic_events(t, step, *, final, cycle_due=False, report_due=False):
    result = Event(0)
    if final or step == 1 or step % t["log_every"] == 0:
        result |= Event.LOG
    if final or cycle_due or step == t.get("first_save") or step % t["checkpoint_every"] == 0:
        result |= Event.SAVE
    validate = cycle_due if t.get("cycles") is not None else step % t["eval_every"] == 0
    if final or validate:
        result |= Event.VALIDATE
    if final or (step % t["preview_every"] == 0 if t.get("preview_every") else validate):
        result |= Event.PREVIEW
    if step % t["score_every"] == 0:
        result |= Event.SCORE
    if t["kid_every"] and step % t["kid_every"] == 0:
        result |= Event.KID
    if report_due:
        result |= Event.REPORT | Event.VALIDATE | Event.LOG
    return result


def events(t, step, now, last_save, *, stop=False, deadline=None, pending=False, request=False,
           cycle_due=False, scheduled=None, final=None):
    if stop or (deadline is not None and now >= deadline):
        return Event.STOP | Event.SAVE | Event.LOG
    if final is None:
        final = step >= t["total_steps"]
    result = periodic_events(t, step, final=final, cycle_due=cycle_due) if scheduled is None else scheduled
    if not pending and now - last_save >= 60*t["checkpoint_minutes"]:
        result |= Event.SAVE
    if request and not final and not result & (Event.VALIDATE | Event.KID | Event.PREVIEW | Event.SCORE):
        result |= Event.REQUEST
    return result


def trim_history(history, step):
    if not history or not history.get("step"):
        return {}
    indices = {value: i for i, value in enumerate(history["step"]) if value <= step}
    ordered = [indices[s] for s in sorted(indices)]
    return {k: [series[i] for i in ordered if i < len(series)] for k, series in history.items()}
