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
    from unittest.mock import Mock
    mod = {}
    exec(code.rsplit("\nlaunch_lab()", 1)[0], mod)
    mod["DATASETS"] = ["/kaggle/input/a b", "/kaggle/input/photo.zip"]
    mod["TRAIN_STEPS"] = 500
    mock = Mock()
    mock.Popen.return_value.stdout = ["Open the private lab link https://example.invalid/\n"]
    mock.Popen.return_value.wait.return_value = 0
    mod["subprocess"] = mock
    mod["os"] = Mock(name="platform", environ={})
    mod["os"].name = "posix"
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    mod["launch_lab"]()
    assert len(mock.run.call_args_list) == 2 and mock.Popen.call_count == 1
    assert "Open the private lab link" in capsys.readouterr().out
    cmd = mock.Popen.call_args.args[0]
    assert mock.Popen.call_args.kwargs["env"]["LAB_TRAIN_STEPS"] == "500"
    monkeypatch.setenv("LAB_TRAIN_STEPS", "500")
    assert config()["train"]["steps"] == 500 and config()["train"]["warmup"] == 50
    assert cmd[2:] == ["run.py", "ui", "--profile", "full", "--tunnel",
                       "--dataset", "/kaggle/input/a b", "--dataset", "/kaggle/input/photo.zip"]
    mod["os"].name = "nt"
    with pytest.raises(RuntimeError, match="Kaggle"):
        mod["launch_lab"]()
    assert len(mock.run.call_args_list) == 2 and mock.Popen.call_count == 1


def test_link_only_printed_after_registration(capsys):
    ready = threading.Event()
    line = "INF | https://a-b-123.trycloudflare.com |"
    announce([line], "secret", ready)
    assert not ready.is_set() and not capsys.readouterr().out
    announce([line, "INF Registered tunnel connection", line], "secret", ready)
    result = capsys.readouterr().out
    assert ready.is_set() and result.count("https://a-b-123.trycloudflare.com/?token=secret") == 1
