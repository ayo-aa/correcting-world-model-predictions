"""Only synthetic records and model-free schedule generation enter these tests."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import joint_live as live
import joint_live_scores as score
import joint_schedule


def plan_rows():
    rows = []
    for scene, task, machine, source in joint_schedule.design():
        for m in (score.METHODS if machine else score.METHODS[:2]):
            supplied = m in ("gru","mixture")
            rows.append(dict(scene=scene, task=task, machine=machine, method=m, seed=scene*1000,
                             noise_seed=scene*1000+919273, source_scene=source if supplied else None,
                             theta=np.full((2,7), .001).tolist() if supplied else None))
    return rows


def synthetic():
    rows = []
    for scene, task, machine, source in joint_schedule.design():
        methods, replans = {}, {}
        for m in (score.METHODS if machine else score.METHODS[:2]):
            # Perfectly correlated within each family. Nominal original wins all.
            win = ((machine <= 6 and m == "gru") or m == "local_gru") if machine else m == "original"
            methods[m] = dict(success=win, confirmed=win, continuous=False, late=False, extension_only=False,
                              calls=3, cached=1, limited_ticks=0, first_change=None)
            if m != "gru":
                replans[m] = dict(shared=1, changed_inputs=1, changed_previews=1, changed_tokens=1,
                                  changed_proposals=1, changed_executed=0, first_request_tick=None)
        rows.append(dict(scene=scene, task=task, machine=machine, source_scene=source,
                         family=score.FAMILY[machine], methods=methods, replans=replans))
    return rows


def test_complete_design_and_source_matching():
    raw = plan_rows()
    assert len(score.design(raw)) == 126
    shifted = next(r for r in raw if r["method"] == "mixture")
    for key, value in (("source_scene", 12345), ("seed", 1), ("theta", None), ("method","gru")):
        old = shifted[key]
        shifted[key] = value
        with pytest.raises(ValueError):
            score.design(raw)
        shifted[key] = old
    with pytest.raises(ValueError):
        score.design(raw[:-1])


def test_cluster_draws_keep_machine_together_and_preserve_family_mass():
    rows = [r for r in synthetic() if r["machine"]]
    boot = score.weights(rows, 160)
    n = np.array([r["machine"] for r in rows])
    for key, w in boot.items():
        assert w.shape == (160,108)
        np.testing.assert_allclose(w.sum(1), 1.)
        for family, p in (("offset",.25),("damping",.25),("both",.5)):
            mask = np.array([r["family"] == family for r in rows])
            np.testing.assert_allclose(w[:,mask].sum(1), p)
        if key == "machine":
            assert np.any(w[:,n == 7] == 0.)
            assert all(np.ptp(w[:,n == c], axis=1).max() == 0 for c in range(1,25))
        else:
            for task in score.TASKS:
                sub = np.array([r["task"] == task for r in rows])
                np.testing.assert_allclose(w[:,sub].sum(1), 1/9)
    # Reusing a machine draws correlated outcomes across several tasks.
    effect = (n == 7).astype(float)
    assert (boot["machine"]@effect).std() > (boot["layout"]@effect).std()
    same = score.weights(rows,160)
    np.testing.assert_array_equal(boot["machine"], same["machine"])


def test_rates_pairs_subgroups_and_no_nominal_pooling():
    rows = synthetic()
    result = score.analyze(rows, repetitions=80)
    json.dumps(result, allow_nan=False)
    p = result["primary"]
    assert p["wins"] == 27 and p["losses"] == 0 and p["delta_pp"] == 25
    assert p["machine"]["ci95_pp"] == [25.,25.] and p["layout"]["degenerate"]
    a = result["changed"]
    assert a["gru_minus"]["local_gru"]["success"]["losses"] == 81
    assert a["gru_minus"]["mixture"]["confirmed"]["wins"] == 27
    assert a["gru_minus"]["mixture"]["continuous"]["wins"] == 0
    assert a["gru_minus"]["original"]["replans"]["layouts_changed_executed"] == 0
    assert a["gru_minus"]["original"]["replans"]["changed_proposals"] == 108
    s = a["gru_minus"]["original"]["success"]["sensitivity"]
    assert s["equal_machine_pp"] == 25 and len(s["omit_machine_pp"]) == 24
    assert all(abs(d-25) < 1e-12 for d in s["omit_machine_pp"].values())
    assert all(g["layouts"] == 12 for g in a["by_task"].values())
    assert a["by_family"]["both"]["layouts"] == 54
    assert sum(g["layouts"] for g in a["by_machine"].values()) == 108
    assert result["unchanged"]["gru_minus"]["original"]["success"]["losses"] == 18
    assert "machine" not in result["unchanged"]["gru_minus"]["original"]["success"]


def trajectory():
    return dict(steps=np.array([[0,21,0,33],[21,24,1,34],[45,5,1,35]]),
                prefix=np.array(["i","j","k"]), inputs=np.array(["a","b","c"]),
                images=np.zeros((3,2)), latent=np.zeros((3,1)), proposal=np.zeros((69,13)),
                qpos=np.zeros((51,7)), qvel=np.zeros((51,7)), observed=np.zeros((51,7)),
                joint=np.zeros((51,7)), issued=np.zeros((50,2,7)))


def test_unissued_suffix_is_distinct_from_executed_replan():
    a = trajectory()
    b = deepcopy(a)
    b["proposal"][50,2] += .1
    with pytest.raises(ValueError, match="conflicting"):
        score.divergence(a,b)
    b["prefix"][2] = "x"
    b["steps"][2,1] = 10
    result = score.divergence(a,b)
    assert result["changed_proposals"] == 1 and result["changed_executed"] == 0
    assert result["shared_rows"] == 5 and result["first_request_tick"] is None
    b["proposal"][49,12] = .5
    result = score.divergence(a,b)
    assert result["changed_executed"] == result["changed_rows"] == 1
    assert result["first_request_tick"] == 49
    b["steps"] = b["steps"][:2]
    result = score.divergence(a,b)
    assert result["shared"] == 0 and result["gru_extra"] == 1


def test_common_start_and_local_delay_enforced():
    pack = {m:({},trajectory(),"same") for m in score.METHODS}
    row = dict(scene=1,task="test",machine=2,source_scene=77)
    pack["gru"][1]["qpos"][22] = .1
    pack["local_gru"][1]["qpos"][34] = .1
    score.paired_group(pack,row)
    for m, key, step in (("gru","qpos",21),("local_gru","qpos",33),("local_gru","issued",32),
                         ("mixture","proposal",44),("mixture","latent",1)):
        pack[m][1][key][step] += 1.
        with pytest.raises(ValueError):
            score.paired_group(pack,row)
        pack[m][1][key][step] -= 1.


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True))


def device_report(calls=14):
    hardware = dict(name="NVIDIA RTX A6000", capability=[8, 6], torch="2.13.0+cu130", cuda="13.0",
                    memory=47*score.GIB, free=46*score.GIB, grouped_error=.0001,
                    host=dict(limit=26*score.GIB, available=25*score.GIB))
    traffic = dict(calls=10*calls, layers={k: 2*calls for k in score.LAYERS}, bytes=10*calls*score.BANK_BYTES,
                   copy_seconds=float(calls), gib_per_second=10*score.BANK_BYTES/score.GIB if calls else None)
    return dict(hardware=hardware, traffic=traffic, loader=score.A6_LOADER, pinned=True, shards=17, tensors=567,
                checkpoint_bytes=54_404_746_968, slot_bytes=score.BANK_BYTES, host_bytes=5*score.BANK_BYTES,
                free_after_load=5*score.GIB, peak_allocated=45*score.GIB,
                text=dict(embeddings=7, text_parameter_bytes=4_426_483_328))


def test_a6000_report_rejects_hardware_version_placement_and_traffic_changes():
    original = device_report()
    versions = dict(torch="2.13.0+cu130", cuda="13.0")
    assert score._device_report(original, versions) == 14
    assert score._device_report(device_report(0), versions) == 0
    wrong = dict(original["traffic"]["layers"])
    wrong[score.LAYERS[0]] -= 2
    for group, key, value in [
        ("hardware", "name", "NVIDIA RTX PRO 6000"), ("hardware", "capability", [9, 0]),
        ("hardware", "torch", "unknown"), ("hardware", "cuda", "12.4"),
        ("hardware", "grouped_error", .02), ("hardware", "memory", 43*score.GIB),
        ("hardware", "free", 40*score.GIB), ("hardware.host", "available", 20*score.GIB),
        ("hardware.host", "limit", 22*score.GIB), ("text", "text_parameter_bytes", 1),
        ("traffic", "layers", wrong), ("traffic", "calls", 0), ("traffic", "bytes", 100),
        ("traffic", "copy_seconds", 0.), ("traffic", "gib_per_second", 0.),
        ("", "loader", "cpu"), ("", "pinned", False), ("", "checkpoint_bytes", 10),
        ("", "host_bytes", score.BANK_BYTES), ("", "slot_bytes", 1), ("", "shards", 16),
        ("", "tensors", 568), ("", "free_after_load", score.GIB),
    ]:
        candidate = deepcopy(original)
        section = candidate
        for part in group.split(".") if group else ():
            section = section[part]
        section[key] = value
        with pytest.raises(ValueError):
            score._device_report(candidate, versions)
    with pytest.raises(ValueError):
        score._device_report(original, dict(versions, torch="foreign"))


def test_a6000_reports_link_completed_jobs_and_restored_samples(tmp_path):
    plan = dict(versions=dict(torch="2.13.0+cu130", cuda="13.0"))
    rows = [dict(job="100"), dict(job="101")]
    write(tmp_path/"device-100.json", device_report(4))
    with pytest.raises(ValueError, match="Missing A6000"):
        score._device_reports(tmp_path, plan, rows)
    write(tmp_path/"device-101.json", device_report(8))
    # Job 99 saved two prefixes in a partial branch. Job 100 finished it using the verified cache.
    write(tmp_path/"device-99.json", device_report(2))
    reports = score._device_reports(tmp_path, plan, rows)
    score._traffic(reports, set(range(14)), {"100":4, "101":8})
    with pytest.raises(ValueError, match="histories"):
        score._traffic(reports, set(range(12)), {"100":4, "101":8})
    with pytest.raises(ValueError, match="histories"):
        score._traffic(reports, set(range(14)), {"100":5, "101":7})
    write(tmp_path/"device-99.json", {})
    with pytest.raises(ValueError, match="Incomplete A6000"):
        score._device_reports(tmp_path, plan, rows)


def test_manifest_binding_and_audit_coverage():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        path = root/"schedule.json"
        case, replay = root/"case", root/"replay"
        case.mkdir()
        replay.mkdir()
        write(path, plan_rows())
        rows = live.schedule(path, 0, 18)
        digest = score.sha(path)
        common = dict(backend="cpu", platform="CPU")
        plan = dict(**common, format="joint-live-v1", rows=rows, settings=score.SETTINGS_SHA, schedule=digest,
                    part=0, total=18, programs=live.programs("cpu"), noise=.001, switch=21, window=12,
                    extra=15, models="test", observations=False, versions=dict(numpy="n",mujoco="m"))
        write(case/"plan.json",plan)
        protocol = score.sha(case/"plan.json")
        complete = []
        for row in rows:
            f = case/row["file"]
            f.touch()
            complete.append(dict(row, sha=score.sha(f), calls=3))
        write(case/"complete.json",dict(**common, format=plan["format"],protocol=protocol,rows=complete))
        checks = [dict(index=r["index"],file=r["file"],calls=3,sha=r["sha"],ticks=66,states=67)
                  for r in complete]
        n = len(checks)
        verified = dict(**common, format="joint-live-audit-v1", part=0, total=18, rows=checks,
                        source=score.sha(case/"complete.json"), protocol=protocol, schedule=digest,
                        program=score.sha(score.HERE/"audit_joint_live.py"),settings=score.SETTINGS_SHA,
                        versions=dict(**plan["versions"],vendor=score.audit.RELEASE), models="test",
                        count=n, calls=3*n, ticks=66*n, states=67*n, observations=False)
        def check(test):
            write(replay/"complete.json",test)
            return score.check_part(case,replay,path,digest,0,rows)
        assert check(verified)[0] == plan and len(rows) == 26
        for key, value in (("program","wrong"),("source","wrong"),("states",0),("rows",checks[:-1]),
                           ("schedule","wrong"),("backend","gpu")):
            with pytest.raises(ValueError):
                check(dict(verified, **{key:value}))
        checks[2]["sha"] = "wrong"
        with pytest.raises(ValueError):
            check(verified)


def fake_branch(directory, row, plan, protocol, renderer=None):
    """Construct an algebraically consistent two-call record without opening any archive."""
    t, count, hit = 35, 50, None
    method = row["method"]
    if method == "gru":
        hit = 34
    if method == "mixture":
        hit = 37
    official = hit if hit and hit <= t else None
    tick = np.arange(count+1)
    y = tick >= (hit or 100)
    theta = np.asarray(row["theta"] if row["theta"] is not None else np.zeros((2,7)))
    start = 33 if method == "local_gru" else 21
    edit = np.zeros((count,7))
    edit[start:] = -theta[0]
    local = np.empty((0,7))
    if method == "local_gru":
        local = np.zeros((13,7))
        local[1:] += np.random.default_rng(row["noise_seed"]).normal(0.,.001,(12,7))
    gpu = plan["backend"] == "a6000"
    job = str(100+plan["part"]) if gpu else "test"
    initial, prompt = "start", "synthetic"
    renderer = renderer or ("NVIDIA RTX A6000/PCIe/SSE2" if gpu else "fake")
    def summary(n, h):
        return dict(success=h is not None, ticks=n, success_tick=h, bad_rows=0)
    meta = dict(row, job=job, platform=plan["platform"], noise=.001, active_from=start, protocol=protocol,
                first_change=21 if edit.any() else None, stop=t, deadline=t, hit=official or -1, shift=21,
                extra=15, summary=summary(t,official), after=summary(count,hit), observation_keys=[],
                late=bool(official), extension_first_hit_tick=37 if hit == 37 else -1,
                confirmed=bool(official), continuous=bool(official), prompt=prompt, renderer=renderer, initial=initial)
    zero = np.zeros((count+1,7))
    inputs = np.array(["a"*64,"b"*64])
    first = score.array_hash("",inputs[0])
    d = dict(theta=theta, truth=np.array(plan["machines"][row["machine"]]), joint=zero, observed=zero,
             qpos=zero, qvel=zero, edit=edit, issued=np.stack([edit,edit], axis=1),
             local_input=local, request=np.zeros((count,13)), limited=np.zeros((count,7),bool),
             success=y, conditions=y, done=tick>=t, images=np.zeros((2,144,512,3),np.uint8),
             steps=np.array([[0,21,0,row["seed"]],[21,14,1,row["seed"]+1]]), inputs=inputs,
             prefix=np.array([first,score.array_hash(first,inputs[1])]), latent=np.zeros((2,1,6,40)),
             proposal=np.zeros((45,13)), timing=np.zeros((2,3)))
    if gpu and method != "original":
        d["timing"][:, 2] = 1
    d["checks"] = [score.array_hash(d["proposal"][a:b], d["latent"][k],
                                  *zero[a:c+1], *zero[a:c+1], *zero[a:c+1], *edit[a:c])
                   for k,(a,b,c) in enumerate([(0,21,21),(21,45,35)])]
    common = score.array_hash(initial,prompt,renderer,*([zero[:22]]*4),d["images"],inputs,d["latent"],d["proposal"])
    path = directory/row["file"]
    np.savez_compressed(path,metadata=json.dumps(meta),**d)
    return dict(row,sha=score.sha(path),prefix21=common,calls=2,job=job)


@pytest.mark.parametrize("backend", ["cpu", "a6000"])
def test_simulated_archive_end_to_end(monkeypatch, backend):
    """The collector and replay fixtures use generated rows, with no real episode inputs."""
    from joint_probes import machines
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        schedule = base/"fixture.json"
        source = dict(format="joint-cpu-plan-v1",parts=18,source="fixture",mixture="fixture",
                      models="fixture",program="fixture",rows=plan_rows())
        write(schedule,source)
        monkeypatch.setattr(joint_schedule,"freeze",lambda _:source)
        digest = score.sha(schedule)
        gpu = backend == "a6000"
        if gpu:
            with pytest.raises(ValueError, match="schedule"):
                score.load(base, schedule, backend)
            monkeypatch.setattr(score, "A6_SCHEDULE", digest)
        stem, platform = score.BACKENDS[backend]
        for part in range(18):
            case = base/"runs"/f"{stem}-{part}-v1"
            replay = case.with_name(case.name+"-audit")
            case.mkdir(parents=True)
            replay.mkdir()
            rows = live.schedule(schedule,part,18)
            common = dict(backend=backend, platform=platform)
            info = dict(**common,settings=score.SETTINGS_SHA,models="fixture",schedule=digest,
                        part=part,total=18,observations=False)
            version = dict(numpy="fixture",mujoco="fixture")
            if gpu:
                version.update(torch="2.13.0+cu130", cuda="13.0")
                write(case/f"device-{100+part}.json", device_report())
            plan = dict(**info,format="joint-live-v1",rows=rows,programs=live.programs(backend),
                        noise=.001,switch=21,window=12,extra=15,versions=version,threads=1,render_threads=None if gpu else 1,
                        machines=machines("test").tolist())
            write(case/"plan.json",plan)
            protocol = score.sha(case/"plan.json")
            manifest = [fake_branch(case,r,plan,protocol) for r in rows]
            write(case/"complete.json",dict(**common,format=plan["format"],protocol=protocol,rows=manifest))
            checks = [dict(index=r["index"],file=r["file"],sha=r["sha"],calls=2,ticks=50,states=51)
                      for r in manifest]
            n = len(checks)
            verified = dict(**info,format="joint-live-audit-v1",source=score.sha(case/"complete.json"),
                            protocol=protocol,program=score.sha(score.HERE/"audit_joint_live.py"),
                            versions=dict(**version,vendor=score.audit.RELEASE),normalization="a"*64,
                            rows=checks,count=n,calls=2*n,ticks=50*n,states=51*n)
            if part == 17:
                with monkeypatch.context() as patch:
                    patch.setattr(score,"extract",lambda *a:pytest.fail("Read data before last audit"))
                    with pytest.raises(FileNotFoundError):
                        score.load(base,schedule,backend)
            write(replay/"complete.json",verified)
        if gpu:
            for key, bad in (("platform", "CPU"), ("backend", "cpu"), ("normalization", "not-a-digest")):
                write(replay/"complete.json", dict(verified, **{key:bad}))
                with pytest.raises(ValueError):
                    score.check_part(case,replay,schedule,digest,part,rows,backend)
            write(replay/"complete.json",verified)
            with pytest.raises(ValueError):
                score.check_part(case,replay,schedule,digest,part,rows)
            with monkeypatch.context() as patch:
                patch.setattr(score, "extract", lambda *a: pytest.fail("Read data before the last device report"))
                write(case/"device-117.json", {})
                with pytest.raises(ValueError, match="Incomplete A6000"):
                    score.load(base,schedule,backend)
            write(case/"device-117.json", device_report())
            with monkeypatch.context() as patch:
                patch.setattr(score, "A6_LOADER", "unqualified")
                with pytest.raises(ValueError, match="placement"):
                    score.load(base, schedule, backend)
        result = score.run(base,schedule,base/"analysis", backend)
        assert result["primary"]["wins"] == 108 and result["primary"]["delta_pp"] == 100.
        assert result["changed"]["rates"]["mixture"]["extension_only"]["count"] == 108
        assert result["changed"]["rates"]["mixture"]["success"]["count"] == 0
        assert result["changed"]["rates"]["gru"]["confirmed"]["count"] == 108
        assert result["unchanged"]["rates"]["gru"]["late"]["count"] == 18
        assert result["changed"]["gru_minus"]["original"]["replans"]["shared"] == 0
        assert result["provenance"]["episodes"] == 468
        assert result["provenance"]["backend"] == backend and result["provenance"]["platform"] == platform
        if gpu:
            assert result["provenance"]["native_calls"] == 252
            assert result["provenance"]["qualification"] == score.A6_REFERENCE_SHA
            raw = source["rows"][rows[0]["index"]]
            bad = fake_branch(case, rows[0], plan, protocol, renderer="llvmpipe")
            with pytest.raises(ValueError, match="renderer"):
                score.extract(case/bad["file"], bad, raw, checks[0], plan, protocol, backend)
            with pytest.raises(ValueError, match="metadata"):
                score.extract(case/bad["file"], bad, raw, checks[0], plan, protocol)
        with pytest.raises(ValueError,match="new analysis"):
            score.run(base,schedule,base/"analysis")
