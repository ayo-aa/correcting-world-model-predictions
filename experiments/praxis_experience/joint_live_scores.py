"""Score the prespecified CPU closed-loop trial after every replay audit passes.

A layout receives one motor configuration and all paired methods. The primary
estimand weights each of 108 assigned altered layouts equally. Resampling whole
motor clusters includes all their layouts. A separate conditional analysis
resamples paired layouts within task and family. The 18 unchanged layouts form
a separate check. All intervals condition on the measured practice bank.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

import audit_joint_live as audit
from closed_loop import array_hash
from loop_plan import SETTINGS_SHA, sha
from response_design import GROUPS

HERE = Path(__file__).resolve().parent
TASKS = GROUPS["bowl"] + GROUPS["stack"]
METHODS = ("original", "gru", "local_gru", "mixture")
FAMILY = ("ordinary",) + ("offset",)*6 + ("damping",)*6 + ("both",)*12
ENDPOINTS = ("success", "confirmed", "continuous")
SEED, REPS, SHARDS = 100291, 20000, 18
require, same = audit.require, audit.same


def read(path):
    return json.loads(path.read_text())


def design(raw):
    """Check the incomplete blocks independently of the schedule generator."""
    groups = defaultdict(dict)
    for r in raw:
        method, scene = r["method"], r["scene"]
        require(method in METHODS and method not in groups[scene], "Duplicate or unknown method.")
        require(r["task"] in TASKS and 0 <= r["machine"] <= 24, "Unexpected task or machine.")
        if method in ("original", "local_gru"):
            require(r.get("theta") is None, "A control received a supplied estimate.")
        else:
            require(np.shape(r["theta"]) == (2, 7) and np.isfinite(r["theta"]).all()
                    and isinstance(r["source_scene"], int), "Missing assigned practice data.")
        groups[scene][method] = r
    counts = Counter()
    per_task = defaultdict(list)
    for scene, by_method in groups.items():
        first = by_method["original"]
        c = first["machine"]
        require(set(by_method) == set(METHODS if c else METHODS[:2]), "Incomplete paired layout.")
        require(all(r[k] == first[k] for r in by_method.values()
                    for k in ("task", "seed", "machine", "noise_seed")), "Paired assignment changed.")
        src = by_method["gru"]["source_scene"]
        require(src not in groups and (not c or src == by_method["mixture"]["source_scene"]),
                "Practice overlap or unequal practice sources.")
        counts[c] += 1
        per_task[first["task"]].append(c)
    require(len(groups) == 126 and len(raw) == 468 and counts[0] == 18
            and all(counts[c] in (4,5) for c in range(1,25)), "Incomplete machine coverage.")
    for t in TASKS:
        cells = per_task[t]
        require(len(set(cells)) == 13 and Counter(FAMILY[i] for i in cells) ==
                {"ordinary":2, "offset":3, "damping":3, "both":6}, "Unbalanced task or repeated machine.")
    return groups


def check_part(case, replay, schedule, digest, part, expected):
    """Link every archived episode to a complete independent replay of its exact bytes."""
    import joint_live as live
    plan = read(case/"plan.json")
    result = read(case/"complete.json")
    verified = read(replay/"complete.json")
    protocol = sha(case/"plan.json")
    require(plan["format"] == result["format"] == "joint-live-v1"
            and verified["format"] == "joint-live-audit-v1"
            and verified["source"] == sha(case/"complete.json")
            and verified["protocol"] == result["protocol"] == protocol
            and plan["schedule"] == verified["schedule"] == digest
            and verified["program"] == sha(HERE/"audit_joint_live.py")
            and plan["programs"] == live.programs("cpu"), "Collector or replay provenance changed.")
    require(plan["part"] == verified["part"] == part and plan["total"] == verified["total"] == SHARDS
            and plan["settings"] == verified["settings"] == SETTINGS_SHA
            and plan["backend"] == result["backend"] == verified["backend"] == "cpu"
            and plan["platform"] == result["platform"] == verified["platform"] == "CPU"
            and plan["observations"] is verified["observations"] is False
            and (plan["switch"], plan["window"], plan["extra"], plan["noise"]) == (21,12,15,.001)
            and plan["models"] == verified["models"] and verified["versions"]["vendor"] == audit.RELEASE
            and all(plan["versions"][k] == verified["versions"][k] for k in ("mujoco","numpy")),
            "Incompatible CPU, camera or physics protocol.")
    rows = live.schedule(schedule, part, SHARDS)
    require(plan["rows"] == rows == expected and len({r["scene"] for r in rows}) == 7
            and len(rows) == verified["count"] == len(result["rows"]) == len(verified["rows"])
            and {r["file"] for r in rows} == {p.name for p in case.glob("*.npz")}, "Wrong shard contents.")
    require(bool(plan["models"]) == any(r["method"] == "local_gru" for r in rows), "Wrong local model usage.")
    for row, completed, checked in zip(rows, result["rows"], verified["rows"], strict=True):
        require(all(completed[k] == v for k,v in row.items()) and
                all(checked[k] == completed[k] for k in ("index","file","sha","calls"))
                and checked["states"] == checked["ticks"]+1, "Unverified branch.")
    require(all(verified[k] == sum(r[k] for r in verified["rows"]) for k in ("calls","ticks","states")),
            "Incomplete state audit.")
    hashes = dict(part=part, protocol=protocol, manifest=verified["source"], audit=sha(replay/"complete.json"))
    return plan, result["rows"], verified, hashes


def extract(path, row, raw, checked, plan, protocol):
    """Read the scored branch and reconstruct the labels directly from tick arrays."""
    require(path.name == row["file"] and not path.is_symlink() and sha(path) == row["sha"],
            f"Archive changed at {path.name}.")
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
        d = {k:z[k] for k in z.files if k != "metadata"}
    require(all(m[k] == row[k] for k in ("index","scene","task","machine","method","seed","noise_seed","job"))
            and all(m[k] == raw[k] for k in ("scene","task","machine","method","seed","noise_seed"))
            and m["protocol"] == protocol and m["platform"] == "CPU" and m["noise"] == .001
            and not m["observation_keys"] and row["calls"] == len(d["steps"])
            and checked["ticks"] == m["stop"]+15, "Inconsistent branch metadata.")
    start = audit._commands(m,d)
    audit._history(d)
    same(d["truth"], plan["machines"][row["machine"]], "assigned machine")
    if start == 21:
        same(d["theta"], np.zeros((2,7)) if row["method"] == "original" else raw["theta"], "source estimate")
        require(d["local_input"].shape == (0,7), "Unexpected local measurement.")
    else:
        sample = d["observed"][21:34].copy()
        sample[1:] += np.random.default_rng(row["noise_seed"]).normal(0., .001, (12,7))
        same(d["local_input"], sample, "local sensor provenance")
    delta = np.diff(d["joint"], axis=0)
    edit = np.clip(-d["theta"][0] + d["theta"][1]*.1*15*delta, -.12, .12)
    edit[:start] = 0.
    same(d["edit"], edit, "inverse command")
    stop = m["stop"]
    flags = np.asarray(d["success"], bool)
    times = np.flatnonzero(flags)
    require(not flags[0] and np.all(flags[1:] >= flags[:-1]), "Invalid success latch.")
    first = int(times[0]) if len(times) else None
    hit = first if first is not None and first <= stop else None
    same(d["done"], np.arange(stop+16) >= m["deadline"], "official deadline")
    for key, when in (("summary",hit), ("after",first)):
        require(m[key]["success_tick"] == when and m[key]["success"] == (when is not None),
                "Inconsistent task success.")
    audit._outcomes(m, d, m["summary"], m["after"])
    label = dict(success=hit is not None, confirmed=m["confirmed"], continuous=m["continuous"],
                 late=m["late"], extension_only=m["extension_first_hit_tick"] >= 0,
                 hit=m["hit"], stop=stop, first_change=m["first_change"], calls=len(d["steps"]),
                 cached=int(d["timing"][:,2].sum()), limited_ticks=int(d["limited"][:stop].any(1).sum()))
    common = array_hash(m["initial"], m["prompt"], m["renderer"], d["qpos"][:22], d["qvel"][:22],
                        d["joint"][:22], d["observed"][:22], d["images"][:2], d["inputs"][:2],
                        d["latent"][:2], d["proposal"][:45])
    require(common == row["prefix21"], "Pre-intervention hash changed.")
    return label, d, common


def divergence(a, b):
    """Compare only shared policy calls and the request rows executed by both arms."""
    n = min(len(a["steps"]), len(b["steps"]))
    same(a["steps"][:n, [0,2,3]], b["steps"][:n, [0,2,3]], "shared sample clock")
    details = dict(shared=n-2, gru_extra=len(a["steps"])-n, peer_extra=len(b["steps"])-n,
                   changed_inputs=0, changed_previews=0, changed_tokens=0, changed_proposals=0,
                   changed_executed=0, first_request_tick=None, shared_rows=0, changed_rows=0)
    for k in range(2,n):
        t = int(a["steps"][k,0])
        count = int(min(a["steps"][k,1], b["steps"][k,1]))
        require(t == 45+24*(k-2) and count > 0, "Invalid post-intervention replan.")
        for key, name in (("inputs","inputs"),("images","previews"),("latent","tokens")):
            details["changed_"+name] += int(not np.array_equal(a[key][k], b[key][k]))
        different = np.any(a["proposal"][t:t+24] != b["proposal"][t:t+24], axis=1)
        if a["prefix"][k] == b["prefix"][k]:
            require(not different.any() and np.array_equal(a["latent"][k], b["latent"][k]),
                    "A shared observation history produced conflicting policy samples.")
        details["changed_proposals"] += int(different.any())
        details["shared_rows"] += count
        change = np.flatnonzero(different[:count])
        if len(change):
            details["changed_executed"] += 1
            details["changed_rows"] += len(change)
            if details["first_request_tick"] is None:
                details["first_request_tick"] = t + int(change[0])
    return details


def paired_group(by_method, raw):
    ref, first = by_method["original"][1:]
    for method, (_, d, common) in by_method.items():
        require(common == first, "Unequal starts or first two calls.")
        for key in ("inputs", "prefix", "latent", "images"):
            same(ref[key][:2], d[key][:2], "pre-intervention observations and samples")
        same(ref["proposal"][:45], d["proposal"][:45], "initial native proposals")
        tick = 33 if method == "local_gru" else 21
        for key in ("qpos","qvel","observed","joint"):
            same(ref[key][:tick+1], d[key][:tick+1], "common sensor history")
        same(ref["issued"][:tick], d["issued"][:tick], "common issued requests")
    return dict(scene=raw["scene"], task=raw["task"], machine=raw["machine"], family=FAMILY[raw["machine"]],
                source_scene=raw["source_scene"], methods={k:v[0] for k,v in by_method.items()},
                replans={m:divergence(by_method["gru"][1],v[1]) for m,v in by_method.items() if m != "gru"})


def load(base, schedule):
    import joint_schedule
    import joint_live
    from joint_probes import machines
    digest = sha(schedule)
    seal = joint_schedule.verify(base,schedule)
    require(seal["format"] == "joint-cpu-plan-v1" and seal["parts"] == SHARDS, "Unexpected design.")
    raw = seal["rows"]
    groups = design(raw)
    expanded = joint_live.schedule(schedule)
    order = {scene:i for i,scene in enumerate(groups)}
    require(len(expanded) == len(raw), "Schedule expansion changed.")
    manifests, parts = [], []
    signature = None
    for part in range(SHARDS):
        case = base/"runs"/f"jl-cpu-{part}-v1"
        replay = case.with_name(case.name+"-audit")
        expected = [r for r in expanded if order[r["scene"]] % SHARDS == part]
        plan, rows, verified, hashes = check_part(case,replay,schedule,digest,part,expected)
        require(len(rows) == 26 and plan["models"] == seal["models"], "Unexpected methods or model digest.")
        current = (plan["versions"],plan["programs"],plan["threads"],plan["render_threads"],
                   plan["machines"],verified["normalization"],verified["versions"])
        if signature is None:
            signature = current
        require(signature == current, "CPU acquisition or replay versions differ across parts.")
        # NumPy on ARM and x86 can differ at the last bit of a uniform draw.
        np.testing.assert_allclose(plan["machines"], machines("test"), atol=2e-18, rtol=0.)
        manifests.append(hashes)
        parts.append((case,plan,rows,verified,hashes))
    # All 18 manifests must be complete before reading any branch.
    records = []
    for case,plan,rows,verified,hashes in parts:
        grouped = defaultdict(list)
        for r,checked in zip(rows,verified["rows"],strict=True):
            grouped[r["scene"]].append((r,checked))
        for scene,batch in grouped.items():
            pack = {r["method"]:extract(case/r["file"],r,raw[r["index"]],checked,plan,hashes["protocol"])
                    for r,checked in batch}
            require(pack.keys() == groups[scene].keys(), "Incomplete comparison.")
            records.append(paired_group(pack,groups[scene]["gru"]))
            del pack
    require(sorted(r["scene"] for r in records) == sorted(groups) and sha(schedule) == digest,
            "Incomplete design or changed schedule.")
    return sorted(records, key=lambda r:r["scene"]), dict(
        parts=manifests, schedule=digest, source=seal["source"], mixture=seal["mixture"], models=seal["models"],
        schedule_program=seal["program"], audit_program=sha(HERE/"audit_joint_live.py"),
        collector=signature[1], versions=signature[0], normalization=signature[5], episodes=len(raw))


def weights(rows, repetitions, seed=SEED):
    """Keep every method of a scene together. Return two separate weight matrices."""
    require(repetitions > 0 and rows, "Expected data and positive bootstrap repetitions.")
    n = len(rows)
    machine = np.array([r["machine"] for r in rows])
    task = np.array([r["task"] for r in rows])
    fam = np.array([FAMILY[c] for c in machine])
    rng = np.random.default_rng(seed)
    out = {}
    if machine.any():
        require(machine.min() > 0, "Analyze ordinary and shifted layouts separately.")
        w = np.zeros((repetitions,n))
        for k in ("offset","damping","both"):
            ix = np.flatnonzero(fam == k)
            if len(ix):
                codes, inverse = np.unique(machine[ix], return_inverse=True)
                draws = rng.multinomial(len(codes), np.full(len(codes),1/len(codes)), size=repetitions)
                count = draws[:,inverse]
                w[:,ix] = (len(ix)/n)*count/count.sum(1,keepdims=True)
        out["machine"] = w
    w = np.zeros((repetitions,n))
    for t in np.unique(task):
        for k in np.unique(fam):
            ix = np.flatnonzero((fam == k) & (task == t))
            if len(ix):
                w[:,ix] = rng.multinomial(len(ix), np.full(len(ix),1/len(ix)), size=repetitions)/n
    out["layout"] = w
    return out


def interval(v):
    lo, hi = np.quantile(v, [.025,.975])
    return dict(ci95_pp=[round(float(100*lo),8),round(float(100*hi),8)],
                degenerate=bool(np.ptp(v) < 1e-12))


def sensitivity(rows, delta):
    """Drop one task, motor setting or source layout while preserving family mass."""
    family = np.array([row["family"] for row in rows])
    machine = np.array([row["machine"] for row in rows])
    result = dict(equal_machine_pp=float(100*np.mean([delta[machine == c].mean() for c in np.unique(machine)])))
    for key in ("task","machine","source_scene"):
        ids = np.array([row[key] for row in rows])
        effects = {}
        for item in np.unique(ids):
            total = 0.
            for k in np.unique(family):
                keep = (ids != item) & (family == k)
                require(keep.any(), "Omission empties a family.")
                total += np.mean(family == k)*delta[keep].mean()
            effects[str(item)] = float(100*total)
        result["omit_"+key+"_pp"] = effects
    return result


def outcomes(rows, repetitions=None):
    """Summarize binary endpoints with all assigned layouts in the denominator."""
    shifted = bool(rows[0]["machine"])
    methods = METHODS if shifted else METHODS[:2]
    n = len(rows)
    require(all(bool(r["machine"]) == shifted and set(r["methods"]) == set(methods) for r in rows),
            "Incomplete or mixed population.")
    boot = weights(rows, repetitions, SEED+int(not shifted)) if repetitions else {}
    rates, paired = {}, {}
    values = {}
    for m in methods:
        measured = [r["methods"][m] for r in rows]
        rates[m] = {}
        for key in ENDPOINTS + ("late","extension_only"):
            y = np.asarray([r[key] for r in measured], dtype=int)
            values[m,key] = y
            item = dict(count=int(y.sum()), rate=float(y.mean()))
            if key in ENDPOINTS:
                item.update({k:interval(w@y) for k,w in boot.items()})
            rates[m][key] = item
        rates[m].update(calls=sum(r["calls"] for r in measured),
                        cached=sum(r["cached"] for r in measured),
                        changed=sum(r["first_change"] is not None for r in measured),
                        limited_ticks=sum(r["limited_ticks"] for r in measured))
    for peer in methods:
        if peer == "gru":
            continue
        paired[peer] = {}
        for key in ENDPOINTS:
            a, b = values["gru",key], values[peer,key]
            delta = a-b
            wins, losses = int(sum(delta>0)), int(sum(delta<0))
            item = dict(wins=wins, losses=losses, net=wins-losses, both=int(sum(a*b)),
                        neither=int(sum((1-a)*(1-b))), delta_pp=float(100*delta.mean()))
            item.update({k:interval(w@delta) for k,w in boot.items()})
            if shifted and repetitions:
                item["sensitivity"] = sensitivity(rows,delta)
            paired[peer][key] = item
        details = [r["replans"][peer] for r in rows]
        counts = {k:sum(r[k] for r in details) for k in details[0] if k != "first_request_tick"}
        for k in ("shared","changed_inputs","changed_previews","changed_tokens","changed_proposals","changed_executed"):
            counts["layouts_"+k] = sum(r[k] > 0 for r in details)
        counts["first_request_tick"] = dict(Counter(str(r["first_request_tick"]) for r in details
                                                      if r["first_request_tick"] is not None))
        paired[peer]["replans"] = counts
    return dict(layouts=n, machines=len({r["machine"] for r in rows}), rates=rates, gru_minus=paired)


def analyze(records, repetitions=REPS):
    altered = [r for r in records if r["machine"]]
    ordinary = [r for r in records if not r["machine"]]
    require(len(altered) == 108 and len(ordinary) == 18, "Incomplete trial.")
    main = outcomes(altered, repetitions)
    unchanged = outcomes(ordinary, repetitions)
    for rows, table in ((altered,main), (ordinary,unchanged)):
        table["by_task"] = {t:outcomes([r for r in rows if r["task"] == t]) for t in TASKS}
        table["by_task_family"] = {f:outcomes([r for r in rows if r["task"] in GROUPS[f]])
                                   for f in ("bowl","stack")}
    main["by_family"] = {k:outcomes([r for r in altered if r["family"] == k]) for k in ("offset","damping","both")}
    main["by_machine"] = {str(c):outcomes([r for r in altered if r["machine"] == c]) for c in range(1,25)}
    sources = Counter((r["source_scene"],r["machine"]) for r in altered)
    p = main["gru_minus"]["original"]["success"]
    return dict(primary=dict(contrast="gru minus original", endpoint="deadline success", layouts=len(altered),
                             **{k:p[k] for k in ("wins","losses","net","delta_pp","machine","layout")}),
                changed=main, unchanged=unchanged, records=records,
                practice=dict(scenes=len({s for s,c in sources}), scene_machine_pairs=len(sources),
                              max_pair_reuse=max(sources.values())),
                bootstrap=dict(repetitions=repetitions, seed=SEED, ordinary_seed=SEED+1,
                    machine="Resample paired layouts together by motor setting within family. Preserve family shares.",
                    layout="Resample paired layouts within each task and motor family separately."),
                interpretation=[
                    "One assigned layout contributes one pair. Each altered motor setting appears on four or five layouts.",
                    "The primary interval uses whole motor clusters. The layout interval provides a separate sensitivity check.",
                    "Percentile intervals use percentage points. Rates are fractions. Degenerate replicates give little information about uncertainty.",
                    "Intervals condition on the nine tasks and practice bank. The altered motor configurations also appeared in development.",
                    "All other comparisons are descriptive. A small nominal panel has limited power to detect harm.",
                    "Confirmation uses the condition fifteen ticks after first success. Continuity requires every tick from first success through that point.",
                    "Late hits occur by the deadline with confirmation due later. First hits in the extra hold count only as extension events.",
                    "Shared replans start at tick 45. Changed proposals include unused suffixes. Changed executed rows include only native requests issued by both policies.",
                    "A preview is a subsampled camera image. Differences in observation hashes can also reflect proprioception.",
                    "Replanning differences describe downstream responses to the intervention. They do not isolate its visual mechanism."
                ])


def run(base, schedule, output):
    require(not output.exists(), "Choose a new analysis directory.")
    records, provenance = load(base,schedule)
    report = dict(format="joint-live-scores-v1", program=sha(Path(__file__)), provenance=provenance,
                  **analyze(records))
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    (output/"summary.json").write_text(encoded+"\n")
    print(json.dumps(report["primary"], sort_keys=True))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base","schedule","output"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
