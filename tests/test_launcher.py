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
    display = SimpleNamespace(clear_output=Mock())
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
    mod["time"].monotonic.side_effect = iter(range(0, 500, 11))
    mod["time"].sleep.side_effect = [None, None, None, KeyboardInterrupt]
    mod["requests"] = Mock()
    mod["requests"].get.return_value.json.side_effect = [
        {"job":"train"}, {"job":None}, [{"state":"scanning"}], {"job":None}, [{"state":"ready"}]]
    mod["threading"] = SimpleNamespace(Thread=lambda target, args, daemon: SimpleNamespace(start=lambda: target(*args)))
    mod["os"] = Mock(name="platform", environ={})
    mod["os"].name = "posix"
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    with pytest.raises(KeyboardInterrupt):
        mod["launch_lab"]()
    assert mock.run.call_count == 1 and mock.Popen.call_count == 2
    assert mod["requests"].get.call_count == 5
    assert capsys.readouterr().out.splitlines() == [url, url.replace("one","two")]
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
    with pytest.raises(RuntimeError, match="Kaggle"):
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
