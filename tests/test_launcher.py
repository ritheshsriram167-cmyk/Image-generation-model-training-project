import ast
import json
import threading
from pathlib import Path

import pytest

from src.core import ROOT, config
from src.server.serve import announce


def test_launcher_is_single_cell_and_forwards_inputs(monkeypatch, capsys):
    code = (ROOT / "START_KAGGLE.py").read_text(encoding="utf8")
    nb = json.loads((ROOT / "Kaggle_Web_Launcher.ipynb").read_text(encoding="utf8"))
    assert len(nb["cells"]) == 1 and "".join(nb["cells"][0]["source"]).strip() == code.strip()
    ast.parse(code)
    import sys
    from unittest.mock import Mock
    from types import SimpleNamespace
    from itertools import chain, repeat
    from io import BytesIO
    display = SimpleNamespace(clear_output=Mock(), HTML=lambda x: x, display=Mock())
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    mod = {}
    exec(code.rsplit("\ntry:\n    launch_lab()", 1)[0], mod)
    mod["DATASET_PATH"] = ["/kaggle/input/a b", "/kaggle/input/photo.zip"]
    mod["TRAIN_STEPS"] = 500
    mock = Mock()
    import subprocess
    mock.SubprocessError = subprocess.SubprocessError
    mock.check_output.side_effect = ["", "a", "", "b", "", "b", "", "b", ""]
    url = "https://lab-one.trycloudflare.com/?token=example"
    line = ("Open the private lab link (keep it secret) " + url + "\n").encode()
    stream = chain(repeat(b"/kaggle/input/collection/photo.jpg\n", 1000000),
                   [b"Scanning...\n", line, line, b"more irrelevant data\n", b""])
    class Pipe:
        def readline(self, n):
            assert n == 4096
            return next(stream)
    initial, replacement = Mock(), Mock()
    initial.stdout = Pipe()
    replacement.stdout = BytesIO(line.replace(b"lab-one", b"lab-two"))
    initial.poll.return_value = replacement.poll.return_value = None
    mock.Popen.side_effect = [initial, replacement]
    mod["sp"] = mock
    mod["tempfile"] = Mock()
    mod["tempfile"].mkdtemp.return_value = str(ROOT)
    mod["time"] = Mock()
    mod["time"].monotonic.return_value = 0
    mod["time"].sleep.side_effect = [None, None, None, None, KeyboardInterrupt]
    mod["requests"] = Mock()
    ready = [dict(id=name, images=500000, state="ready") for name in mod["DATASET_PATH"]]
    scanning = [dict(item, state="scanning", images=8192) for item in ready]
    client = mod["requests"].Session.return_value
    client.post.return_value.status_code = 200
    client.get.return_value.json.side_effect = [
        {"job":None}, scanning,
        {"job":"prepare", "prep":{"done":250,"total":10000,"stage":"captioning"}}, ready,
        {"job":"train","step":30,"total":500}, ready,
        {"job":None,"busy":True}, ready,
        {"job":None}, ready,
        {"job":None}, ready]
    event = Mock()
    event.wait.side_effect = [False, False, False, True]
    def thread(target, daemon, args=()):
        return SimpleNamespace(start=lambda: target(*args))
    mod["threading"] = SimpleNamespace(Thread=thread, Event=lambda: event)
    mod["os"] = Mock(name="platform", environ={})
    mod["os"].name = "posix"
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "is_absolute", lambda self: True)
    monkeypatch.setattr(Path, "resolve", lambda self: self)
    with pytest.raises(KeyboardInterrupt):
        mod["launch_lab"]()
    assert mock.run.call_count == 1 and mock.Popen.call_count == 2
    assert client.get.call_count == 12
    client.post.assert_called_once()
    assert client.post.call_args.args[0].endswith("/api/update/claim")
    assert [call.args[0] for call in event.wait.call_args_list] == [10]*4
    assert not capsys.readouterr().out
    display.display.assert_called_once()
    cards = [call.args[0] for call in display.display.return_value.update.call_args_list]
    assert len(cards) < 20 and not any("photo.jpg" in c for c in cards)
    assert any(url in c and "16,384 images found" in c for c in cards)
    assert any('max="10000" value="250"' in c and "Captioning" in c for c in cards)
    assert any("Training" in c and "30 / 500" in c for c in cards)
    assert "1,000,000 images indexed" in cards[-1] and "lab-two" in cards[-1]
    event.set.assert_called_once()
    assert mock.run.call_args.kwargs["stdout"] == mock.DEVNULL
    assert mock.run.call_args.kwargs["stderr"] == mock.DEVNULL
    assert all(c.kwargs["stderr"] == mock.DEVNULL for c in mock.check_output.call_args_list)
    cmd = mock.Popen.call_args.args[0]
    assert mock.Popen.call_args.kwargs["env"]["LAB_TRAIN_STEPS"] == "500"
    monkeypatch.setenv("LAB_TRAIN_STEPS", "500")
    assert config()["train"]["steps"] == 500 and config()["train"]["warmup"] == 50
    assert cmd[2:] == ["run.py", "ui", "--tunnel", "--profile", "full",
                       "--dataset", "/kaggle/input/a b", "--dataset", "/kaggle/input/photo.zip"]
    mod["os"].name = "nt"
    with pytest.raises(ValueError, match="Kaggle"):
        mod["launch_lab"]()
    assert mock.run.call_count == 1 and mock.Popen.call_count == 2


def test_link_only_printed_after_registration(capsys):
    ready = threading.Event()
    line = "INF | https://a-b-123.trycloudflare.com |"
    announce([line], "secret", ready)
    assert not ready.is_set() and not capsys.readouterr().out
    announce([line, "INF Registered tunnel connection", line], "secret", ready)
    result = capsys.readouterr().out
    assert ready.is_set() and result.count("https://a-b-123.trycloudflare.com/?token=secret") == 1
