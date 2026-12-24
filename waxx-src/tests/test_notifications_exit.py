"""The run-done email must get a chance to finish at process exit, and must
never be able to hang it (its credentials live on a shared drive)."""
import json
import subprocess
import sys
import time

import pytest

CASE = """
import sys, time, waxx.util.notifications as n
n._EXIT_WAIT_S = 1.0
def fake(recipient, subject, body, cred=None):
    time.sleep({sleep})
    print("MAIL SENT", flush=True)
n.send_email = fake
n.send_run_done_email_async(1, "x.py")
"""


def run(sleep):
    t0 = time.monotonic()
    out = subprocess.run([sys.executable, "-c", CASE.format(sleep=sleep)],
                         capture_output=True, text=True, timeout=30).stdout
    return out, time.monotonic() - t0


def test_a_normal_send_finishes_before_exit():
    out, _ = run(0.3)
    assert "MAIL SENT" in out


def test_the_mail_goes_from_a_process_the_run_does_not_wait_for(tmp_path):
    # the helper's place is taken by a stand-in (no mail is sent): it writes what it
    # was told 2 s later, by when the run's process is long gone
    out = tmp_path / "told.json"
    parent = f"""
import subprocess, time, waxx.util.notifications as n
real = subprocess.Popen
def popen(cmd, **kw):
    assert cmd[1:] == ["-m", "waxx.util.notifications"], cmd
    return real([cmd[0], "-c", "import sys, time; d = sys.stdin.read(); time.sleep(2); "
                 "open(sys.argv[1], 'w').write(d)", {str(out)!r}], **kw)
subprocess.Popen = popen
n.send_run_done_email_async = lambda *a: print("FELL BACK")
t = time.monotonic()
n.send_run_done_email_detached(7, "x.py")
print("STARTED", time.monotonic() - t < 1.0)
"""
    done = subprocess.run([sys.executable, "-c", parent], capture_output=True, text=True,
                          timeout=30)
    assert "STARTED True" in done.stdout and "FELL BACK" not in done.stdout, done
    assert done.stderr == "" and not out.exists()     # the run is gone, the helper is not
    t0 = time.monotonic()
    while not (out.exists() and out.read_text()):
        assert time.monotonic() - t0 < 15
        time.sleep(0.1)
    told = json.loads(out.read_text())
    assert told["run_id"] == 7 and told["experiment_filename"] == "x.py" and told["timestamp"]


def test_the_helper_runs_in_the_log_folder_and_the_log_is_capped(tmp_path, monkeypatch):
    import waxx.util.notifications as n
    monkeypatch.setattr(n.os.path, "expanduser", lambda p: str(tmp_path))
    folder = tmp_path / ".waxx" / "logs"
    folder.mkdir(parents=True)
    log = folder / "run_done_mail.log"
    log.write_bytes(b"x" * (n._MAIL_LOG_MAX_BYTES + 1))
    seen = {}

    class Popen:
        def __init__(self, cmd, **kw):
            seen.update(kw)
            self.stdin = open(tmp_path / "stdin", "wb")

    monkeypatch.setattr(subprocess, "Popen", Popen)
    monkeypatch.setattr(n, "send_run_done_email_async", lambda *a: pytest.fail("fell back"))
    n.send_run_done_email_detached(7, "x.py")
    assert seen["cwd"] == str(folder)
    assert log.stat().st_size == 0
    assert (folder / "run_done_mail.log.old").stat().st_size == n._MAIL_LOG_MAX_BYTES + 1


def test_the_helper_sends_what_it_was_told():
    code = ("import waxx.util.notifications as n\n"
            "n.send_email = lambda to, subject, body, cred=None: print(subject, flush=True)\n"
            "n._mail_helper()")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                         input='{"run_id": 7, "experiment_filename": "a/x.py", "timestamp": "T"}')
    assert out.stdout.strip() == "run 7 done: x.py - T" and out.returncode == 0


def test_a_hung_send_cannot_hold_the_exit():
    out, elapsed = run(3600)
    assert "MAIL SENT" not in out
    assert elapsed < 10
