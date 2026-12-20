"""Screen second-movement choice on archived fitting and selection measurements only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import sklearn
from sklearn.ensemble import ExtraTreesRegressor

import joint_evidence as evidence
import joint_choose as design
from joint_identify import predict

HERE = Path(__file__).resolve().parent
PROBES = ("ordinary", "hold", "proximal", "distal", "sweep", "reversals")
SIZES = {"fit": (120, 65), "select": (16, 17)}
SEED, NODES, DRAWS = 407259, 161, 5000
SENSOR, SIGMA = .001, .002


def require(ok, error):
    if not ok:
        raise ValueError(error)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(runs, role):
    require(role in SIZES, "Only fitting and selection collections are eligible.")
    folder = runs / f"joint-probe-{role}-v1"
    path = folder / "complete.json"
    info = json.loads(path.read_text())
    n, k = SIZES[role]
    rows = sorted(info["rows"], key=lambda r: r["scene"])
    require(info["role"] == role and tuple(info["options"]) == PROBES and info["N"] == k
            and len(rows) == len({r["scene"] for r in rows}) == n and info["trials"] == n*k*6
            and all(sha(HERE / name) == value for name, value in info["programs"].items()),
            "Probe protocol, coverage or collector changed.")
    x, y = [], []
    for row in rows:
        name = row["file"]
        require(Path(name).name == name and name.startswith(role+"-") and row["role"] == role
                and sha(folder / name) == row["sha"], "Unexpected probe archive.")
        with np.load(folder / name, allow_pickle=False) as z:
            require(all(z[key].item() == row[key] for key in ("role", "scene", "task", "source")),
                    "The episode identity differs from its manifest.")
            x.append(z["joint"])
            y.append(z["observed"])
    x, y = np.stack(x), np.stack(y)
    require(x.shape == (n, 6, 13, 7) and y.shape == (n, k, 6, 13, 7)
            and np.isfinite(x).all() and np.isfinite(y).all(), "Incomplete probes.")
    np.testing.assert_array_equal(y[..., 0, :], np.broadcast_to(y[:, :1, :1, 0, :], y[..., 0, :].shape))
    return x, y, np.asarray([r["task"] for r in rows]), sha(path)


def contexts(role, tasks):
    """Pair two source movements and three different, unobserved routine targets."""
    if role == "fit":
        require(len(tasks) == 120 and np.unique(tasks).size == 6
                and all(len(set(block)) == 1 for block in tasks.reshape(6, 20)), "Expect six fitting tasks.")
        rng = np.random.default_rng(SEED)
        groups = np.stack([20*j + rng.permutation(20) for j in range(6)])
        rows = []
        for i in range(4):
            order = rng.permutation(6)
            for offset in range(6):
                rows.append([groups[order[(offset+j)%6], i*5+j] for j in range(5)])
        result = np.array(rows)
        require(len(np.unique(result)) == 120 and all(len(set(tasks[r])) == 5 for r in result),
                "Fitting contexts must use distinct tasks and cover every layout once.")
        return result
    require(role == "select" and len(tasks) == 16 and set(tasks) == {"cube_in_tray"}, "Unexpected selection tasks.")
    return (np.arange(16)[:, None]+np.array([0, 5, 7, 10, 13])) % 16


def pooled(q1, y1, q2, y2, nodes=NODES):
    """Combine two independent likelihoods and apply the original four-family prior once."""
    g, logw = evidence._grid(nodes)
    def stats(q, y):
        x = evidence._statistics(q.reshape(-1, 13, 7), y.reshape(-1, 13, 7), SIGMA, g)
        return [v.reshape(*q.shape[:2], *v.shape[1:]) for v in x]
    first, second = stats(q1, y1), stats(q2, y2)
    one = evidence._integrate(*first, g, logw, False)[0]
    combined = [a[:, :, None]+b[:, None] for a, b in zip(first, second, strict=True)]
    both = evidence._integrate(*combined, g, logw, False)[0]
    return one, both


def _describe(x):
    return np.stack([np.mean(abs(x), axis=-1), np.std(x, axis=-1), abs(x).max(axis=-1)], axis=-1)


def features(q1, y1, estimate, q2, start2):
    """The chooser sees the first physical response and only the second starting pose and possible commands."""
    dx, step = np.diff(q1, axis=-2), np.diff(q2, axis=-2)
    rms = lambda a: np.sqrt(np.mean(a*a, axis=-2))
    second = np.concatenate([_describe(rms(step)).reshape(len(step), -1), _describe(start2-q2[:, 0, 0])], axis=-1)
    static = np.concatenate([_describe(rms(dx)), _describe(y1[:, :, 0]-q1[:, :, 0]),
                             np.broadcast_to(second[:, None], (*q1.shape[:2], second.shape[-1]))], axis=-1)
    error = y1[:, :, 1:]-q1[:, :, 1:]
    residual = y1[:, :, 1:]-predict(q1, y1[:, :, 0], estimate)
    feedback = np.concatenate([_describe(z) for z in (estimate[:, :, 0], estimate[:, :, 1], rms(error),
                              rms(residual), error.mean(axis=-2), (dx*error).mean(axis=-2))], axis=-1)
    return static, feedback


def losses(theta, q, measured):
    """Keep one error per unobserved target. Each target has an independent exact starting position."""
    expand = (slice(None),) + (None,)*(theta.ndim-3)
    pred = predict(q[expand], measured[expand][..., 0, :], theta[..., None, :, :])
    return 1000*abs(pred-measured[expand][..., 1:, :]).mean(axis=(-1, -2))


def score_arrays(x, y, index, seed):
    c, arms = len(index), y.shape[1]
    arm = np.tile(np.arange(arms), c)
    layouts = np.repeat(index, arms, axis=0)
    rng = np.random.default_rng(seed)
    # Match the noise at a given visit across candidate movements. Visits use independent draws.
    noise = rng.normal(0., SENSOR, (len(arm), 3, 1, 12, 7))
    result = {k: [] for k in ("one", "error", "repeat", "static", "feedback")}
    check = []
    for start in range(0, len(arm), 16):
        s = slice(start, start+16)
        i, j = layouts[s, 0], layouts[s, 1]
        q1, q2 = x[i], x[j]
        y1, y2 = y[i, arm[s]].copy(), y[j, arm[s]].copy()
        y1[:, :, 1:] += noise[s, 0]
        y2[:, :, 1:] += noise[s, 1]
        ref = x[layouts[s, 2:], 0]
        answer = y[layouts[s, 2:], arm[s, None], 0]
        first, both = pooled(q1, y1, q2, y2)
        if start == 0:
            a = np.arange(len(i)) % 6
            b = (np.arange(len(i)) // 3) % 6
            rows = np.arange(len(i))
            exact = evidence.infer(q1[rows, a], y1[rows, a], q2[rows, b], y2[rows, b],
                                   noise=SIGMA, altered=False)[0]
            check.append(float(abs(losses(exact, ref, answer)-losses(both[rows, a, b], ref, answer)).max()))
        static, feedback = features(q1, y1, first, q2, y2[:, 0, 0])
        result["static"].append(static)
        result["feedback"].append(feedback)
        result["one"].append(losses(first, ref, answer))
        result["error"].append(losses(both, ref, answer))
        y2 = y[j, arm[s]].copy()
        y2[:, :, 1:] += noise[s, 2]
        repeated = pooled(q1, y1, q2, y2)[1]
        result["repeat"].append(losses(repeated, ref, answer))
    data = {}
    for k, pieces in result.items():
        array = np.concatenate(pieces, axis=0)
        require(np.isfinite(array).all(), "Invalid forecast or selector input.")
        data[k] = array.reshape(c, arms, *array.shape[1:])
    return dict(data, index=index), max(check)


def collect(runs, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for offset, role in enumerate(SIZES, 1):
        x, y, tasks, digest = read(runs, role)
        data, check = score_arrays(x, y, contexts(role, tasks), SEED+offset)
        path = dest / (role+".npz")
        with path.open("xb") as f:
            np.savez_compressed(f, **data, source=digest, full_grid_max_drift_mrad=check)
        print(role, "numerical check", check, "mrad", flush=True)


def cells(choices, values):
    """Gather one second cost per observation context and motor."""
    require(choices.shape == values.shape[:2] and values.shape[2] == 6, "Choice and observation mismatch.")
    return np.take_along_axis(values, choices[..., None], axis=2)[..., 0]


def bootstrap(k, seed=SEED+3):
    """Resample independent changed arms within family, preserving all paired contexts."""
    require(k > 0 and k % 4 == 0, "Expected equal offset and damping counts.")
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.multinomial(n, [1./n]*n, size=DRAWS) for n in (k//4, k//4, k//2)], axis=1)/k


def comparison(reference, candidate, weights):
    d = reference-candidate
    gain = d[:, 1:].mean(axis=0)
    require(weights.shape[1] == len(gain), "Bootstrap arm count changed.")
    draws = weights @ gain
    return dict(gain_mrad=float(gain.mean()), ci95_mrad=np.quantile(draws, [.025, .975]).tolist(),
                bootstrap_positive=float((draws > 1.e-10).mean()), changed_win_fraction=float((d[:, 1:] > 1.e-10).mean()),
                changed_loss_fraction=float((d[:, 1:] < -1.e-10).mean()), ordinary_gain_mrad=float(d[:, 0].mean()))


def pair_name(flat):
    return "/".join((PROBES[flat//6], PROBES[flat%6]))


def ranking(d, w):
    m = d["error"][:, 1:].mean(axis=(0, 4)).reshape(w.shape[1], 36)
    repeat = d["repeat"][:, 1:].mean(axis=(0, 4)).reshape(w.shape[1], 36)
    order = m.mean(0).argsort()
    draw = w @ m
    winner, second = int(order[0]), int(order[1])
    frequencies = np.bincount(draw.argmin(axis=1), minlength=36)/len(w)
    leave = (m.sum(0)-m).argmin(axis=1)
    # A tray layout appears in five roles. Drop every affected context together.
    all_layouts = np.unique(d["index"])
    omitted = []
    for layout in all_layouts:
        keep = ~(d["index"] == layout).any(axis=1)
        if keep.any():
            omitted.append(int(d["error"][keep, 1:].mean(axis=(0, 1, 4)).argmin()))
    return dict(best=pair_name(winner), second=pair_name(second),
                margin_mrad=float(m[:, second].mean()-m[:, winner].mean()),
                same_winner_after_omitting_arm=float(np.mean(leave == winner)),
                same_winner_after_omitting_layout=float(np.mean(np.asarray(omitted) == winner)),
                repeat_best=pair_name(int(repeat.mean(0).argmin())),
                rank_correlation_noise=float(np.corrcoef(rankdata(m.mean(0)), rankdata(repeat.mean(0)))[0, 1]),
                pairs=[dict(pair=pair_name(int(i)), changed_mrad=float(m[:, i].mean()),
                            ordinary_mrad=float(d["error"][:, 0, i//6, i%6].mean()),
                            bootstrap_first=float(frequencies[i])) for i in order])


FOREST = dict(n_estimators=32, min_samples_leaf=16, max_depth=6, max_features=.75,
              random_state=SEED, n_jobs=1)


def choice_features(d, first):
    x, z = d["static"][:, :, first], d["feedback"][:, :, first]
    np.testing.assert_array_equal(x, np.broadcast_to(x[:, :1], x.shape))
    return {"commands": x, "feedback": np.concatenate((x, z), axis=-1)}


def folds(shape):
    """Each held rectangle uses new layouts and new motors at the same time."""
    c, k = shape
    require(c % 4 == 0 and k > 1 and (k-1) % 16 == 0, "Unbalanced fitting blocks.")
    contexts = np.arange(c)[:, None] // (c//4)
    arms = (np.arange(k)[None]-1) % 4
    arms[0, 0] = 4  # Ordinary is a single setting. Hold it out as a unit.
    for a in range(4):
        for b in range(5):
            yield (contexts != a) & (arms != b), (contexts == a) & (arms == b)


def selectors(fit, first, query=None):
    """Fit a single preset cost regressor for each feature set. Query costs stay hidden."""
    x = choice_features(fit, first)
    y = .5*(fit["error"][:, :, first]+fit["repeat"][:, :, first]).mean(axis=-1)
    y = y-y.mean(axis=-1, keepdims=True)
    if query is None:
        use, pred = folds(y.shape[:2]), x
    else:
        pred = choice_features(query, first)
        use = [(np.ones(y.shape[:2], bool), np.ones(pred["feedback"].shape[:2], bool))]
    output = {k: np.full(pred["feedback"].shape[:2], -1, dtype=int)
              for k in ("commands", "feedback", "shuffled")}
    rng = np.random.default_rng(SEED+first)
    for train, hold in use:
        n = int(train[:, 1:].any(axis=0).sum())
        w = np.broadcast_to(np.r_[.12, np.full(y.shape[1]-1, .88/n)], train.shape)
        for name, features in x.items():
            model = ExtraTreesRegressor(**FOREST)
            model.fit(features[train], y[train], sample_weight=w[train])
            output[name][hold] = model.predict(pred[name][hold]).argmin(axis=1)
        # Commands are identical across motors within a row. Shuffle the first response
        # only for the decision, preserving correct physical evidence for each forecast.
        output["shuffled"][hold] = output["feedback"][hold]
        for i in np.flatnonzero(hold.any(axis=1)):
            ids = 1+np.flatnonzero(hold[i, 1:])
            if len(ids):
                require(len(ids) > 1, "Shuffling requires at least two changed arms.")
                perm = rng.permutation(ids)
                while np.any(perm == ids):
                    perm = rng.permutation(ids)
                output["shuffled"][i, ids] = output["feedback"][i, perm]
    require(all((v >= 0).all() for v in output.values()), "Incomplete cross-validation.")
    return output


def precision_choice(q1, start1, q2, start2, theta, reference):
    """Extend joint_choose.risk to visits with different commands and starting poses."""
    jac1 = design._sensitivities(q1[:, None], start1, theta)
    jac2 = design._sensitivities(q2, start2, theta)
    gram = lambda j: np.einsum("nptji,nptjk->npjik", j, j)/design.NOISE**2
    info = gram(jac1)+gram(jac2)
    a = info[..., 0, 0]+1./design.B_VAR
    b = info[..., 0, 1]
    d = info[..., 1, 1]+1./design.G_VAR
    velocity = design.SCALE*np.diff(reference, axis=1)
    v1, v2 = velocity.mean((0, 1)), (velocity**2).mean((0, 1))
    variance = (d+2*b*v1+a*v2)/(a*d-b**2)
    return variance.sum(-1).argmin(axis=-1)


def physical_selectors(source, fit_commands, index, first, seed, fitting):
    """Choose by expected inverse precision from the first estimate or a fixed prior."""
    x, y = source
    c, k = len(index), y.shape[1]
    noise = np.random.default_rng(seed).normal(0., SENSOR, (c, k, 3, 1, 12, 7))
    output = {key: np.empty((c, k), int) for key in ("physical_commands", "physical_feedback")}
    for row, (i, j, *_) in enumerate(index):
        # Exclude all held layouts, including target layouts, from the fitting reference.
        ref = fit_commands[:, 0]
        if fitting:
            block = (row//6)*6
            ref = np.delete(ref, index[block:block+6].ravel(), axis=0)
        y1 = y[i, :, first].copy()
        y1[:, 1:] += noise[row, :, 0, 0]
        q1 = np.broadcast_to(x[i, first], y1.shape)
        q2 = np.broadcast_to(x[j], (k, *x[j].shape))
        start2 = y[j, :, 0, 0]
        fitted = evidence.novel(q1, y1, noise=SIGMA, nodes=NODES, altered=False)[0]
        prior = np.zeros_like(fitted)
        prior[:, 1] = design.G_MEAN
        for key, theta in (("physical_commands", prior), ("physical_feedback", fitted)):
            output[key][row] = precision_choice(q1, y1[:, 0], q2, start2, theta, ref)
    return output


def same_arm_oracle(index, fresh):
    """Give a diagnostic selector the same motor's outcomes on disjoint layouts."""
    result = []
    for row in index:
        use = ~np.isin(index, row).any(axis=1)
        require(use.any(), "Need other disjoint contexts for the same arm.")
        result.append(fresh[use].mean(axis=0).argmin(axis=-1))
    return np.stack(result)


def verify_physics(source, d, seed):
    """Recompute a pair for every setting with the full quadrature and reference API."""
    x, y = source
    c, k = d["error"].shape[:2]
    motor = np.arange(k)
    row = motor % c
    slots = d["index"][row]
    first, second = (motor//6) % 6, motor % 6
    i, j = slots[:, 0], slots[:, 1]
    noise = np.random.default_rng(seed).normal(0., SENSOR, (c, k, 3, 12, 7))
    y1 = y[i, motor, first].copy()
    y1[:, 1:] += noise[row, motor, 0]
    q = x[slots[:, 2:], 0]
    actual = y[slots[:, 2:], motor[:, None], 0]
    checks = []
    for t, name in enumerate(("error", "repeat"), 1):
        y2 = y[j, motor, second].copy()
        y2[:, 1:] += noise[row, motor, t]
        theta = evidence.infer(x[i, first], y1, x[j, second], y2, noise=SIGMA, altered=False)[0]
        diff = losses(theta, q, actual)-d[name][row, motor, first, second]
        checks.append(float(abs(diff).max()))
    require(max(checks) < 1.e-6, "Full precision and cached forecast errors disagree.")
    return max(checks)


def held_target(errors, repeat):
    """Use two answers under independent second noise to choose for the remaining target."""
    require(errors.shape == repeat.shape and errors.shape[2:] == (6, 3), "Expected six actions and three targets.")
    return np.mean([cells(repeat[..., np.arange(3) != i].mean(-1).argmin(-1), errors[..., i])
                    for i in range(3)], axis=0)


def frequency(choice):
    return dict(zip(PROBES, np.bincount(choice.ravel(), minlength=6).tolist(), strict=True))


def costs(score):
    k = score.shape[1]-1
    return dict(changed_mrad=float(score[:, 1:].mean()), ordinary_mrad=float(score[:, 0].mean()),
                offset_mrad=float(score[:, 1:1+k//4].mean()),
                damping_mrad=float(score[:, 1+k//4:1+k//2].mean()),
                both_mrad=float(score[:, 1+k//2:].mean()))


def best_second(d, first):
    return int(d["error"][:, 1:, first].mean(axis=(0, 1, 3)).argmin())


def summarize_first(d, first, actions, w, fixed_second, fixed_pair):
    err, rep = d["error"][:, :, first], d["repeat"][:, :, first]
    cost, fresh = err.mean(-1), rep.mean(-1)
    j = best_second(d, first)
    panel = cost[:, :, j]
    fit_second = cost[:, :, fixed_second]
    fit_pair = d["error"][:, :, fixed_pair[0], fixed_pair[1]].mean(-1)
    best, other = cost.argmin(-1), fresh.argmin(-1)
    ordered = np.sort(cost[:, 1:], axis=-1)
    gain = panel[:, 1:]-ordered[:, :, 0]
    choices = dict(actions, hindsight=best, independent_noise_hindsight=other,
                   other_layouts_hindsight=same_arm_oracle(d["index"], fresh))
    scored = {name: cells(a, cost) for name, a in choices.items()}
    scored.update(fit_second=fit_second, panel_second=panel, fit_pair=fit_pair,
                  routine_twice=d["error"][:, :, 0, 0].mean(-1),
                  first_only=d["one"][:, :, first].mean(-1),
                  other_targets_hindsight=held_target(err, rep))
    methods = {}
    for name, val in scored.items():
        r = dict(**costs(val), versus_panel_second=comparison(panel, val, w),
                 versus_fit_second=comparison(fit_second, val, w), versus_fit_pair=comparison(fit_pair, val, w))
        if name in choices:
            choice = choices[name]
            r.update(changed_choices=frequency(choice[:, 1:]), ordinary_choices=frequency(choice[:, :1]),
                     changed_switch_fraction=float((choice[:, 1:] != fixed_second).mean()),
                     changed_hindsight_match=float((choice[:, 1:] == best[:, 1:]).mean()))
        methods[name] = r
    return dict(fit_second=PROBES[fixed_second], panel_second=PROBES[j],
                fixed={name: costs(cost[:, :, i]) for i, name in enumerate(PROBES)},
                competition=dict(gain_over_panel_second={str(t): float((gain > t).mean())
                                 for t in (.01, .05, .10)},
                                 close_top_two_within_005_mrad=float(((ordered[:, :, 1]-ordered[:, :, 0]) <= .05).mean()),
                                 best_repeats_with_fresh_noise=float((best[:, 1:] == other[:, 1:]).mean())),
                feedback_versus_commands=comparison(scored["commands"], scored["feedback"], w),
                feedback_versus_shuffled=comparison(scored["shuffled"], scored["feedback"], w),
                physical_feedback_versus_commands=comparison(scored["physical_commands"], scored["physical_feedback"], w),
                methods=methods, choices={k: v.tolist() for k, v in actions.items()})


def report(runs, dest):
    files, data = {}, {}
    for role, (n, k) in SIZES.items():
        path = dest / (role+".npz")
        with np.load(path, allow_pickle=False) as z:
            d = data[role] = dict(z)
        c = n//5 if role == "fit" else n
        digest = sha(runs / f"joint-probe-{role}-v1" / "complete.json")
        require(d["source"].item() == digest and d["index"].shape == (c, 5)
                and d["error"].shape == d["repeat"].shape == (c, k, 6, 6, 3)
                and d["one"].shape == (c, k, 6, 3)
                and all(np.isfinite(v).all() for key, v in d.items() if key != "source")
                and d["full_grid_max_drift_mrad"].item() < 1e-6, "Incomplete or inconsistent screen.")
        files[role] = dict(source=digest, archive=sha(path), contexts=c, changed_arms=k-1,
                           spot_check_mrad=d["full_grid_max_drift_mrad"].item())
    fit = data["fit"]
    fixed_pair = divmod(int(fit["error"][:, 1:].mean((0, 1, 4)).argmin()), 6)
    ranks, panels = [], {}
    for offset, (role, d) in enumerate(data.items(), 1):
        x, y, tasks, _ = read(runs, role)
        np.testing.assert_array_equal(d["index"], contexts(role, tasks))
        files[role]["full_grid_all_arms_max_drift_mrad"] = verify_physics((x, y), d, SEED+offset)
        if role == "fit":
            fit_commands = x
        w = bootstrap(d["error"].shape[1]-1)
        ranks.append(rankdata(d["error"][:, 1:].mean((0, 1, 4)).ravel()))
        panels[role] = dict(ranking=ranking(d, w), first={})
        for first in sorted({0, fixed_pair[0]}):
            active = selectors(fit, first, None if role == "fit" else d)
            active.update(physical_selectors((x, y), fit_commands, d["index"], first, SEED+offset, role == "fit"))
            result = summarize_first(d, first, active, w, best_second(fit, first), fixed_pair)
            panels[role]["first"][PROBES[first]] = result
            print(role, PROBES[first], {name: round(v["changed_mrad"], 6)
                                      for name, v in result["methods"].items()}, flush=True)
    output = dict(format="joint-probe-choice-screen-v1", inputs=files, panels=panels,
                  fit_fixed_pair=pair_name(6*fixed_pair[0]+fixed_pair[1]),
                  fixed_rank_correlation=float(np.corrcoef(*ranks)[0, 1]),
                  estimator=dict(nodes=NODES, effective_noise_rad=SIGMA, sensor_sd_rad=SENSOR,
                                 initial_state="exact", prior=[.12, .22, .22, .44]),
                  forest=FOREST, seed=SEED, bootstrap_draws=DRAWS, options=PROBES,
                  versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
                  programs={name: sha(HERE/name) for name in ("joint_probe_choice.py", "joint_evidence.py",
                            "joint_prefix.py", "joint_mixture.py", "joint_identify.py", "joint_probes.py", "joint_choose.py")},
                  interpretation=[
                      "Each visit starts at a separate reset. One second choice serves all three future routine movements.",
                      "The objective averages absolute joint forecast errors across seven joints, twelve ticks and three targets.",
                      "Fitting uses six tasks in disjoint five-layout groups. Selection rotates the same sixteen tray layouts.",
                      "Feedback uses the first response and candidate commands. Both policies pool actual measurements for forecasting.",
                      "Fitting predictions hold out both the arm and the five-layout group. Selection uses the full fitting model.",
                      "The physical rule minimizes local inverse variance using fitting command ramps and a 0.001 radian noise scale.",
                      "The physical rule evaluates the first posterior mean and a shared prior separately. Each visit has an independent start.",
                      "Shuffling moves only the decision across changed arms in the same context. Ordinary has one setting.",
                      "The other-layout diagnostic receives same-arm outcomes under independent noise from disjoint contexts.",
                      "Hindsight uses future answers. The other-target diagnostic also uses privileged answers, with a separate choice per target.",
                      "Positive gains mean smaller errors. Intervals resample changed arms within family, conditional on layouts and fitted models.",
                      "Bootstrap frequencies describe resampling stability. The screen assesses prediction only."])
    with (dest/"complete.json").open("x") as f:
        json.dump(output, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    collect(args.runs, args.dest)
    report(args.runs, args.dest)
