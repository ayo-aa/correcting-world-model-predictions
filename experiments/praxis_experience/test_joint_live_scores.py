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


def fake_branch(directory, row, plan, protocol):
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
    initial, prompt, renderer = "start", "synthetic", "fake"
    def summary(n, h):
        return dict(success=h is not None, ticks=n, success_tick=h, bad_rows=0)
    meta = dict(row, job="test", platform="CPU", noise=.001, active_from=start, protocol=protocol,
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
    d["checks"] = [score.array_hash(d["proposal"][a:b], d["latent"][k],
                                  *zero[a:c+1], *zero[a:c+1], *zero[a:c+1], *edit[a:c])
                   for k,(a,b,c) in enumerate([(0,21,21),(21,45,35)])]
    common = score.array_hash(initial,prompt,renderer,*([zero[:22]]*4),d["images"],inputs,d["latent"],d["proposal"])
    path = directory/row["file"]
    np.savez_compressed(path,metadata=json.dumps(meta),**d)
    return dict(row,sha=score.sha(path),prefix21=common,calls=2,job="test")


def test_simulated_archive_end_to_end(monkeypatch):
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
        for part in range(18):
            case = base/"runs"/f"jl-cpu-{part}-v1"
            replay = case.with_name(case.name+"-audit")
            case.mkdir(parents=True)
            replay.mkdir()
            rows = live.schedule(schedule,part,18)
            common = dict(backend="cpu",platform="CPU")
            info = dict(**common,settings=score.SETTINGS_SHA,models="fixture",schedule=digest,
                        part=part,total=18,observations=False)
            version = dict(numpy="fixture",mujoco="fixture")
            plan = dict(**info,format="joint-live-v1",rows=rows,programs=live.programs("cpu"),
                        noise=.001,switch=21,window=12,extra=15,versions=version,threads=1,render_threads=1,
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
                            versions=dict(**version,vendor=score.audit.RELEASE),normalization="fixture",
                            rows=checks,count=n,calls=2*n,ticks=50*n,states=51*n)
            if part == 17:
                with monkeypatch.context() as patch:
                    patch.setattr(score,"extract",lambda *a:pytest.fail("Read data before last audit"))
                    with pytest.raises(FileNotFoundError):
                        score.load(base,schedule)
            write(replay/"complete.json",verified)
        result = score.run(base,schedule,base/"analysis")
        assert result["primary"]["wins"] == 108 and result["primary"]["delta_pp"] == 100.
        assert result["changed"]["rates"]["mixture"]["extension_only"]["count"] == 108
        assert result["changed"]["rates"]["mixture"]["success"]["count"] == 0
        assert result["changed"]["rates"]["gru"]["confirmed"]["count"] == 108
        assert result["unchanged"]["rates"]["gru"]["late"]["count"] == 18
        assert result["changed"]["gru_minus"]["original"]["replans"]["shared"] == 0
        assert result["provenance"]["episodes"] == 468
        with pytest.raises(ValueError,match="new analysis"):
            score.run(base,schedule,base/"analysis")
