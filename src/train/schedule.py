"""Pure event selection. Only rank zero reads the clock and filesystem."""
from enum import IntFlag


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


def events(t, step, now, last_save, *, stop=False, deadline=None, pending=False, request=False, cycle_due=False):
    if stop or (deadline is not None and now >= deadline):
        return Event.STOP | Event.SAVE | Event.LOG
    final = step >= t["total_steps"]
    result = Event(0)
    if final or step == 1 or step % t["log_every"] == 0:
        result |= Event.LOG
    if final or cycle_due or step == t.get("first_save") or step % t["checkpoint_every"] == 0 or (
            not pending and now - last_save >= 60*t["checkpoint_minutes"]):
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
    if request and not final and not result & (Event.VALIDATE | Event.KID | Event.PREVIEW | Event.SCORE):
        result |= Event.REQUEST
    return result


def trim_history(history, step):
    if not history:
        return {}
    indices = {value:i for i,value in enumerate(history["step"]) if value <= step}
    return {k:[series[indices[s]] for s in sorted(indices)] for k,series in history.items()}
