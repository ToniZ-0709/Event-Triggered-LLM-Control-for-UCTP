"""Safety checks for interrupted-run cleanup and stale staging detection."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import run_experiment
from tools import interrupted_runs


def test_windows_cleanup_environment_does_not_forward_credentials(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "must-not-be-forwarded")
    env = interrupted_runs._windows_environment(ITC_RECYCLE_PATH=r"C:\temp\run")
    assert env["ITC_RECYCLE_PATH"] == r"C:\temp\run"
    assert "GEMINI_API_KEY" not in env
    assert "CLOUDFLARE_API_TOKEN" not in env
    assert set(env).issubset(set(interrupted_runs._WINDOWS_ENV_KEYS) | {"ITC_RECYCLE_PATH"})


def test_only_confirmed_dead_pid_staging_is_recycled(tmp_path, monkeypatch):
    output = tmp_path / "results"
    output.mkdir()
    dead = output / ".run_n1_p20_g200_r3_s17_abcdef0123456789.tmp-p12345-deadbeef"
    active = output / ".run_n1_p20_g200_r3_s17_abcdef0123456789.tmp-p12346-active"
    legacy = output / ".run_n1_p20_g200_r3_s17_abcdef0123456789.tmp-old"
    for folder in (dead, active, legacy):
        folder.mkdir()
        (folder / "partial.txt").write_text("partial", encoding="utf-8")

    monkeypatch.setattr(interrupted_runs, "worker_exited", lambda pid: pid == 12345)
    recycled = []

    def fake_recycle(path, parent):
        assert path.parent == parent
        recycled.append(path)
        shutil.rmtree(path)
        return True

    monkeypatch.setattr(interrupted_runs, "recycle_directory", fake_recycle)
    interrupted_runs.recycle_abandoned_staging(output)

    assert recycled == [dead]
    assert not dead.exists()
    assert (active / "partial.txt").is_file()
    assert (legacy / "partial.txt").is_file()


def test_ctrl_c_stops_worker_and_sends_its_log_folder_to_recycle_path(tmp_path, monkeypatch):
    class FakeProcess:
        pid = 321

        def __init__(self):
            self.returncode = None

        def poll(self):
            return self.returncode

    process = FakeProcess()
    monkeypatch.setattr(run_experiment.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(run_experiment.time, "sleep", lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(run_experiment, "stop_worker", lambda proc: setattr(proc, "returncode", 130) or 130)
    monkeypatch.setattr(run_experiment, "recycle_abandoned_staging", lambda _output: None)
    recycled = []

    def fake_recycle(path, parent):
        assert path.parent == parent
        recycled.append(path)
        shutil.rmtree(path)
        return True

    monkeypatch.setattr(run_experiment, "recycle_directory", fake_recycle)

    output = tmp_path / "results"
    command = [sys.executable, "-c", "pass", "--instance", "tiny.xml", "--seed", "17",
               "--output", str(output)]
    code = run_experiment.run_parallel([("baseline", command)], workers=1,
                                       log_root=tmp_path / "logs")

    assert code == 130
    assert len(recycled) == 2
    assert recycled[0].name == "001-baseline"
    assert recycled[1].name.startswith("batch-")
    assert not recycled[1].exists()
