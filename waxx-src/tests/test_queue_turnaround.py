"""The run queue's own share of the time between two runs: what a save of
queue.json holds.  The queue, its processes and its clock are test_run_queue's
fakes; nothing is started."""
import json

from test_run_queue import expts, make_queue, submit  # noqa: F401  (expts: fixture)


def saved(q):
    with open(q._path("queue.json"), encoding="utf-8") as f:
        return {j["id"]: j for j in json.load(f)["jobs"]}


def test_a_cold_job_launches_at_once_and_a_warm_go_keeps_the_pause(tmp_path, expts,  # noqa: F811
                                                                    monkeypatch):
    q = make_queue(tmp_path, expts, gap_s=0.5)
    a = submit(q, expts)
    q._last_end_t = q.clock()                             # a job ended just now
    go = []
    monkeypatch.setattr(q, "_go_or_wait", lambda job, now: go.append(job.id))
    q._jobs[a].warm = {"token": "t", "state": "ready", "go": None}
    q._schedule(q.clock())
    assert go == [] and q._jobs[a].state == "queued"
    q._last_end_t -= 0.6
    q._schedule(q.clock())
    assert go == [a]
    q._jobs[a].warm = None
    q._last_end_t = q.clock()
    q._schedule(q.clock())
    assert q._jobs[a].state in ("launching", "running")


def test_an_ended_jobs_manifest_is_dropped_and_its_size_kept(tmp_path, expts):  # noqa: F811
    q = make_queue(tmp_path, expts)
    a, b = submit(q, expts), submit(q, expts)
    files = [[f"m{i}.py", 1, 2] for i in range(300)]
    for i in (a, b):
        q._jobs[i].warm = {"token": "t", "state": "ready", "manifest": list(files), "go": None}
    q._jobs[a].state = "saved"
    assert q._save()
    disk = saved(q)
    assert disk[a]["warm"]["manifest"] is None and disk[a]["warm"]["manifest_n"] == 300
    assert disk[b]["warm"]["manifest"] == files           # still needed: its GO checks it
    assert q._public(q._jobs[a])["warm"]["manifest_n"] == 300
    assert q._public(q._jobs[b])["warm"]["manifest_n"] == 300
    assert q._save() and saved(q)[a]["warm"]["manifest_n"] == 300
