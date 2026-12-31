"""Tests for the always-accessible Test (system diagnostics) runner, pause/resume, API, and ZIP bundle."""
from __future__ import annotations

import json
import re
import threading
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import load_config
from src.control.secrets_scanner import clear_manual_secrets, set_manual_secret
from src.server.api import create_app
from src.server.auth import COOKIE_NAME
from src.train.system_test import DiagOptions, run_system_diagnostics, scrub_diag


def test_scrub_diag_redacts_secrets_and_preserves_traceback():
    set_manual_secret("MEGA_PASSWORD", "MyDummyManualPass!99")
    try:
        raw = (
            "Traceback (most recent call last):\n"
            "  File 'train.py', line 123, in train_loop\n"
            "RuntimeError: failed connecting for alice@example.com "
            "at https://secret.example.com/k/1/2/?token=abc123 "
            "hf_abcdefghijkl KGAT_xyz987 MyDummyManualPass!99 password=OtherPassValue"
        )
        out = scrub_diag(raw)
        assert "Traceback" in out
        assert "RuntimeError" in out
        assert "alice@example.com" not in out
        assert "abc123" not in out
        assert "hf_abcdefghijkl" not in out
        assert "KGAT_xyz987" not in out
        assert "MyDummyManualPass!99" not in out
        assert "OtherPassValue" not in out
        assert "[EMAIL]" in out
        assert "[URL]" in out
        assert "[REDACTED]" in out
    finally:
        clear_manual_secrets()


def test_run_system_diagnostics_produces_clean_bundle_cpu(tmp_path: Path):
    cfg = load_config(tiny=True)
    cfg["storage"]["scratch_dir"] = str(tmp_path / "scratch")
    scratch = Path(cfg["storage"]["scratch_dir"])
    scratch.mkdir(parents=True)
    (scratch / "lab.log").write_text(
        "10:00:00  MEGA connected\n"
        "10:00:01  RuntimeError: sample boom for user@example.com token=SECRETTOKEN12345\n",
        encoding="utf-8",
    )
    out = tmp_path / "diag_out"
    rep = run_system_diagnostics(
        cfg,
        out,
        run_id="diag-test-001",
        options=DiagOptions(mode="full", include_ddp=True, include_gpu_bench=True, include_pipeline=True, include_compile=True),
        context={"integrations": {"mega": {"connected": False}, "kaggle_guard": {"api_verified": False}, "catalog": {"ready": 0, "scanning": 0, "failed": 0}}},
    )
    expected_files = (
        "report.json",
        "summary.md",
        "test_runner.log",
        "server_logs_tail.log",
        "gpu_nvidia_smi.txt",
        "env_versions.json",
        "config_snapshot.json",
        "bundle.zip",
    )
    for fn in expected_files:
        assert (out / fn).is_file(), f"Missing {fn}"
    bundle_text_hits = []
    with zipfile.ZipFile(out / "bundle.zip", "r") as zf:
        names = set(zf.namelist())
        for fn in expected_files[:-1]:
            assert f"diag-test-001/{fn}" in names
        for member in names:
            txt = zf.read(member).decode("utf-8", errors="replace")
            if "SECRETTOKEN12345" in txt or "user@example.com" in txt:
                bundle_text_hits.append(member)
    assert not bundle_text_hits, f"Secret leaked in {bundle_text_hits}"
    by_name = {c["name"]: c for c in rep["checks"]}
    assert by_name["Muon / AdamW Parameter Split"]["status"] == "PASS"
    assert by_name["SC-HFR Oracle Zero-Loss Sanity"]["status"] == "PASS"
    assert by_name["Calibration Snapshot/Restore"]["status"] == "PASS"
    assert by_name["Server Log Tail & Error Scan"]["status"] == "WARN"
    assert rep["bundle_size"] > 0


def test_diagnostics_api_pauses_active_job_downloads_bundle_and_guards_traversal(tmp_path: Path):
    cfg = load_config(tiny=True)
    cfg["storage"]["scratch_dir"] = str(tmp_path / "scratch")
    cfg["storage"]["output_dir"] = str(tmp_path / "out")
    cfg["storage"]["backup"] = "none"
    token = "test-diag-token-xyz"
    app = create_app(cfg, token)
    with TestClient(app) as client:
        client.cookies.set(COOKIE_NAME, token)
        ctrl = app.state.controller

        # Verify frontend exposes an always-enabled "Test" nav button and #sysTest section.
        home = client.get("/")
        assert home.status_code == 200
        assert 'id="sysTestNav"' in home.text
        m = re.search(r'<button[^>]*data-p="sysTest"[^>]*>', home.text)
        assert m is not None and "disabled" not in m.group(0)
        assert '<section id="sysTest">' in home.text

        # Simulate an active training task that exits cooperatively when _stop_event is set.
        stopped_flag = threading.Event()
        def _fake_train():
            while not ctrl._stop_event.is_set():
                time.sleep(0.05)
            stopped_flag.set()
            with ctrl._lock:
                ctrl._active_kind = None
                ctrl._active_thread = None

        fake_t = threading.Thread(target=_fake_train, daemon=True)
        with ctrl._lock:
            ctrl._stop_event.clear()
            ctrl._active_kind = "train"
            ctrl._active_thread = fake_t
            ctrl.state.update(datasets=["/fake/ds"], stage="training")
        fake_t.start()

        res = client.post(
            "/api/diagnostics/start",
            json={"mode": "quick", "include_ddp": False, "include_gpu_bench": False, "include_pipeline": True, "include_compile": False},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["paused_job"]["kind"] == "train"
        assert body["paused_job"]["resumable"] is True

        # Wait for fake training job to pause & diagnostics to finish.
        deadline = time.monotonic() + 30.0
        final = None
        while time.monotonic() < deadline:
            d = client.get("/api/diagnostics")
            assert d.status_code == 200
            payload = d.json()
            if not payload["running"] and payload["phase"] in ("done", "failed", "cancelled"):
                final = payload
                break
            time.sleep(0.15)
        assert stopped_flag.is_set(), "Active job was not paused before running diagnostics"
        assert final is not None and final["phase"] == "done", final
        assert final["bundle_ready"] is True

        # Test all three download formats.
        rid = final["run_id"]
        rz = client.get(f"/api/diagnostics/download?format=zip&run_id={rid}")
        assert rz.status_code == 200
        assert rz.headers["content-type"].startswith("application/zip")
        assert "attachment" in rz.headers.get("content-disposition", "")
        assert len(rz.content) > 500
        assert rz.content[:2] == b"PK"

        rt = client.get(f"/api/diagnostics/download?format=txt&run_id={rid}")
        assert rt.status_code == 200
        assert "Diagnostic Report" in rt.text

        rj = client.get(f"/api/diagnostics/download?format=json&run_id={rid}")
        assert rj.status_code == 200
        assert json.loads(rj.text)["run_id"] == rid

        # Traversal & invalid format rejected.
        assert client.get("/api/diagnostics/download?format=zip&run_id=../evil").status_code == 400
        assert client.get("/api/diagnostics/download?format=exe").status_code == 400
        assert client.get("/api/diagnostics?run_id=../evil").status_code == 400

        # Status includes compact diagnostics summary & paused_job.
        st = client.get("/api/status").json()
        assert st["diagnostics"]["run_id"] == rid
        assert st["diagnostics"]["bundle_ready"] is True
        assert st["diagnostics"]["paused_job"]["kind"] == "train"

        # Dismiss paused banner clears paused_job.
        assert client.post("/api/diagnostics/dismiss", json={}).status_code == 200
        assert client.get("/api/status").json()["diagnostics"]["paused_job"] is None


def test_fidelity_advances_after_five_stalled_checks():
    from src.train.fidelity_trial import check_progress

    stale, reason = check_progress(89.0, None, 0, timed_out=False)
    assert (stale, reason) == (0, None)
    for n, score in enumerate([89.0, 88.8, 88.9, 89.004, 89.0], 1):
        stale, reason = check_progress(score, 89.0, stale, timed_out=False)
        assert (stale, reason) == (n, "plateau" if n == 5 else None)
    assert check_progress(89.01, 89.0, 4, timed_out=False) == (0, None)
    assert check_progress(89.999, 89.0, 4, timed_out=False) == (0, None)
    assert check_progress(90.0, 89.999, 4, timed_out=True) == (0, "target")
    assert check_progress(89.5, 89.0, 2, timed_out=True) == (0, "limit")


def test_fidelity_supervisor_counts_each_completed_check_once(tmp_path):
    from types import SimpleNamespace
    from src.train.fidelity_trial import _CheckpointLog, _cases

    cases = _cases(False)
    logger = _CheckpointLog(cases)
    events = []
    runner = SimpleNamespace(log=events.append)
    report = {}
    trace = tmp_path / "fidelity_trace.jsonl"
    marker = tmp_path / f"advance_{cases[0]['id']}.json"

    def record(i, cycle, score):
        return json.dumps(dict(**cases[i], cycles=cycle, minimum=score))

    # A stale worker has emitted scores but has not requested a stage change.
    with trace.open("w", encoding="utf8") as stream:
        for cycle in range(3500,4000,100):
            stream.write(record(0, cycle, 89.41)+"\n")
        stream.write(record(0,4000,89.411))
    logger.collect(runner,tmp_path,report)
    logger.collect(runner,tmp_path,report)
    assert not marker.exists() and len(events)==5
    assert report["recent_checks"][-1]["stale"]==4
    with trace.open("a", encoding="utf8") as stream:
        stream.write("\n"+record(1,0,0.1)+"\n")
    logger.collect(runner,tmp_path,report)
    assert json.loads(marker.read_text())=={"reason":"plateau","stale_checks":5}
    assert len(report["recent_checks"])==1 and report["recent_checks"][0]["stale"]==0
    assert not (tmp_path / f"advance_{cases[1]['id']}.json").exists()


def test_force_stop_ends_only_the_requested_fidelity_stage(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    from PIL import Image
    from src.config import read_json, write_json
    from src.train.fidelity_trial import _cases, _request_stage_end
    from src.train.fidelity_worker import _train

    # Exercise the real API, stage marker and results writer with a CPU-only stand-in.
    for name in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    cfg = load_config(tiny=True)
    cfg["storage"].update(scratch_dir=str(tmp_path/"scratch"), output_dir=str(tmp_path/"out"), backup="none")
    token = "test-fidelity-stage-control"
    app = create_app(cfg, token)
    cases = _cases(False)
    specs = {spec["id"]:spec for spec in cases}
    first, second = cases[:2]
    report = dict(cases=cases, rows=[], live=first)
    runner = SimpleNamespace(run_id="run1", options=DiagOptions(preset="fidelity"),
                             fidelity_advance=lambda key: _request_stage_end(tmp_path,specs,key))
    with TestClient(app) as client:
        client.cookies.set(COOKIE_NAME, token)
        ctrl = app.state.controller
        ctrl._diag_state.update(running=True, run_id="run1", preset="fidelity", telemetry={"fidelity":report})
        ctrl._diag_runner_ref.append(runner)
        body = {"run_id":"run1", "stage_id":first["id"]}
        url = "/api/diagnostics/end-stage"
        try:
            def status(phase, **fields):
                report["live"] = dict(phase=phase, **fields)
                write_json(tmp_path/"status_0.json",report["live"])

            def update(elapsed):
                stage.step += 1
                assert stage.step == 1
                assert client.post(url,json=body).status_code == 200
                assert client.post(url,json=body).status_code == 200

            def score(steps=4):
                assert steps == 4 and stage.step == 0
                return dict(steps=4,cqi=[89.41],minimum=89.41,ms_image=1.), [Image.new("RGB",(8,8))]

            stage = SimpleNamespace(cfg={"every":100,"limit_s":3600,"continue":False}, step=0,
                                    train_count=1, elapsed=0., coarse_steps=0, skipped=0,
                                    ema=torch.nn.Identity(), initial_hash="fixture", last_loss=None,
                                    _update=update, score=score)
            _train(stage,first,tmp_path,status,None)
            row = read_json(tmp_path/f"row_{first['id']}.json")
            assert row["stop"] == "manual" and row["cycles"] == 1
            assert row["best"]["minimum"] == 89.41 and "90" not in row["milestones"]
            assert row["alternate_seed"] is None
            report["rows"].append(row)
            status("Loading and warming up",**second)
            assert ctrl._diag_summary()["fidelity_stage"]["id"] == second["id"]
            assert client.post(url,json=body).status_code == 409
            assert not ctrl._diag_stop.is_set()
            assert not (tmp_path/f"advance_{second['id']}.json").exists()
        finally:
            ctrl._diag_runner_ref.remove(runner)
            ctrl._diag_state["running"] = False


def test_fidelity_comparison_requires_a_joint_hit_and_counts_prior_work():
    from src.train.fidelity_trial import _cases, _compare

    assert [s["arm"] for s in _cases(True)] == [1]*5 + [2]*5
    assert [(s["count"], s["height"]) for s in _cases(False)[:4]] == [(1,360),(1,480),(2,360),(2,480)]
    a = dict(arm=1, count=2, height=360, stop="limit", best={"minimum":89.999},
             total_cycles=20, total_train_s=2, min_steps=None)
    b = dict(a, arm=2, stop="target", total_cycles=100, total_train_s=40, best={"minimum":90.1}, min_steps=4)
    assert _compare([a]) == []
    pair, = _compare([a,b])
    assert pair["reached"] == [2] and pair["fastest"] == pair["fewest_cycles"] == 2
    assert pair["fewest_sampler_steps"] == 2
    a.update(stop="target", total_cycles=120, total_train_s=31, best={"minimum":90.2}, min_steps=2)
    pair, = _compare([a,b])
    assert pair["fastest"] == 1 and pair["fewest_cycles"] == 2
    assert pair["fewest_sampler_steps"] == 1


def test_all_presets_research_generation_showdowns_and_charts(tmp_path: Path):
    from src.train.system_test import PRESETS, options_from_preset

    assert set(PRESETS) == {"all", "gpu_pipeline", "research", "generation", "quick", "prototypes", "fidelity"}
    assert options_from_preset("fidelity").fidelity_minutes == 60
    assert options_from_preset("fidelity").fidelity_every == 100
    assert options_from_preset("fidelity", {"fidelity_every": 200}).fidelity_every == 200
    single = options_from_preset("fidelity", {"fidelity_minutes": 0, "fidelity_every": 1, "include_ddp": True})
    assert single.fidelity_minutes == 0 and single.fidelity_every == 1
    assert single.fidelity_continue and not single.include_ddp and not single.include_compile
    trial = options_from_preset("prototypes", {"trial_minutes": 10, "trial_seed": 81,
                                                "swap_gpus": True, "include_compile": True})
    assert (trial.trial_minutes, trial.trial_seed, trial.swap_gpus) == (10, 81, True)
    assert not trial.include_compile and not trial.include_ddp and not trial.include_gpu_bench
    cfg = load_config(tiny=True)
    cfg["storage"]["scratch_dir"] = str(tmp_path / "scratch")
    Path(cfg["storage"]["scratch_dir"]).mkdir(parents=True)
    out = tmp_path / "diag_all"
    opts = options_from_preset("all", {"mode": "quick"})
    rep = run_system_diagnostics(cfg, out, run_id="diag-all-001", options=opts)
    assert rep["options"]["preset"] == "all"
    assert rep["rankings"]["loss"]["best_quality"]
    assert rep["rankings"]["architecture"]["best_speed"]
    assert rep["rankings"]["optimizer"]["best_speed"]
    assert rep["rankings"]["generation"]["best_quality"]
    tel = rep["telemetry"]
    assert len(tel["loss_showdown"]["rows"]) >= 4
    assert len(tel["arch_showdown"]["rows"]) >= 3
    assert len(tel["opt_showdown"]["rows"]) >= 2
    samplers_seen = {r["sampler"] for r in tel["generation_showdown"]["samplers"]}
    assert {"euler", "heun", "ab2", "am2_pc"} <= samplers_seen
    # Verify charts & sample grid generated and packaged in bundle.zip
    with zipfile.ZipFile(out / "bundle.zip", "r") as zf:
        arc = set(zf.namelist())
        for fn in ("chart_losses.png", "chart_architecture.png", "chart_optimizers.png", "chart_samplers.png", "gen_comparison_grid.png"):
            assert f"diag-all-001/{fn}" in arc, f"Missing {fn} in bundle.zip"
    assert (out / "summary.md").is_file()
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "Winner Summary" in md
    assert "Research Loss Showdown" in md
    assert "Image Generation Sampler Showdown" in md


def test_diagnostics_chart_endpoint_and_presets_in_api(tmp_path: Path):
    cfg = load_config(tiny=True)
    cfg["storage"]["scratch_dir"] = str(tmp_path / "scratch")
    cfg["storage"]["output_dir"] = str(tmp_path / "out")
    cfg["storage"]["backup"] = "none"
    token = "test-chart-tok"
    app = create_app(cfg, token)
    with TestClient(app) as client:
        client.cookies.set(COOKIE_NAME, token)
        home = client.get("/")
        assert home.status_code == 200
        for p in ("all", "gpu_pipeline", "research", "generation", "quick", "prototypes", "fidelity"):
            assert f'data-preset="{p}"' in home.text
        assert 'id="fidelityEndStage"' in home.text
        assert client.get("/api/diagnostics").json()["fidelity_protocol"] == 2
        stale_request = {"run_id":"old","stage_id":"m1_1x360"}
        assert client.post("/api/diagnostics/end-stage", json=stale_request).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset":"fidelity","fidelity_every":200}).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset": "fidelity"}).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset": "fidelity", "fidelity_minutes": 60}).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset": "fidelity", "fidelity_minutes": 61}).status_code == 422
        assert client.post("/api/diagnostics/start", json={"preset": "fidelity", "fidelity_every": 0}).status_code == 422
        assert client.post("/api/diagnostics/start", json={"preset": "prototypes"}).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset": "prototypes", "trial_minutes": 4}).status_code == 422
        res = client.post("/api/diagnostics/start", json={"preset": "generation", "mode": "quick"})
        assert res.status_code == 200
        deadline = time.monotonic() + 30.0
        payload = None
        while time.monotonic() < deadline:
            payload = client.get("/api/diagnostics").json()
            if not payload["running"] and payload["phase"] == "done":
                break
            time.sleep(0.15)
        assert payload and payload["phase"] == "done", payload
        assert "all" in payload["presets"]
        rid = payload["run_id"]
        rc = client.get(f"/api/diagnostics/chart/chart_samplers.png?run_id={rid}")
        assert rc.status_code == 200
        assert rc.headers["content-type"].startswith("image/png")
        assert rc.content[:8] == b"\x89PNG\r\n\x1a\n"
        assert client.get(f"/api/diagnostics/chart/../evil.png?run_id={rid}").status_code in (400, 404)
        assert client.get("/api/diagnostics/chart/chart_samplers.png?run_id=../evil").status_code == 400

