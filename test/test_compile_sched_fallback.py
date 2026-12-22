"""The compile scheduler on a box without GNU time, and a pool thread that
cannot launch: both must be loud, neither may hang or silently do nothing
(the first Orin receipt, 2026-10-16, compiled nothing through the pool for
hours because the missing /usr/bin/time raised inside the pool thread)."""
import sys
import time

sys.path.insert(0, "test")
import compile_sched  # noqa: E402


def _sched(tmp_path):
    return compile_sched.RamScheduler(compile_sched.Ledger(tmp_path / "rss.json"),
                                      max_jobs=1, floor_kb=0, default_peak_kb=1)


def test_jobs_run_without_gnu_time(tmp_path, monkeypatch):
    monkeypatch.setattr(compile_sched, "_HAVE_TIME_BIN", False)
    sched = _sched(tmp_path)
    job = compile_sched.Job(name="hello", argv=[sys.executable, "-c", "print('ran')"],
                            ledger_key="hello", log_path=str(tmp_path / "hello.log"))
    results = sched.run([job])
    assert results["hello"].rc == 0
    assert "ran" in (tmp_path / "hello.log").read_text()


def test_launch_failure_resolves_every_job_and_returns(tmp_path, capsys, monkeypatch):
    # Without the GNU time wrapper a missing program raises at Popen (with the
    # wrapper, time itself reports rc 127 and the pool carries on).
    monkeypatch.setattr(compile_sched, "_HAVE_TIME_BIN", False)
    sched = _sched(tmp_path)
    jobs = [compile_sched.Job(name=f"j{i}", argv=["/nonexistent/compiler", "x"], ledger_key=f"j{i}",
                              log_path=str(tmp_path / f"j{i}.log")) for i in range(3)]
    thread = sched.run_async(jobs)
    thread.join(timeout=20)
    assert not thread.is_alive()
    for j in jobs:
        assert sched.done_events[j.name].is_set()
        assert sched.results[j.name].rc == -1
        assert "scheduler stopped" in sched.results[j.name].stdout_tail
    assert "FATAL: scheduler stopped" in capsys.readouterr().out


def test_a_ledger_below_a_regular_file_reports_the_write_and_carries_on(tmp_path, capsys):
    # The write fails, and so does removing its partial file: unlink(missing_ok=True)
    # forgives a missing file, not a parent that is no directory. The job keeps the
    # peak it measured, and the message is the one of the write.
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("reserved")
    for path, reason in ((blocker / "rss.json", f"[Errno 17] File exists: '{blocker}'"),
                         (blocker / "deeper" / "rss.json", f"[Errno 20] Not a directory: '{blocker / 'deeper'}'")):
        ledger = compile_sched.Ledger(path)
        ledger.record("job", 1024, secs=2.0)
        assert ledger.predict_kb("job", 1, 1) == 1024 and ledger.predict_secs("job") == 2.0
        assert capsys.readouterr().err == f"[compile ledger] {path}: not stored ({reason})\n"
    assert blocker.read_text() == "reserved" and [p.name for p in tmp_path.iterdir()] == ["not_a_directory"]
