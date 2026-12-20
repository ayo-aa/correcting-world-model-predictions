"""Independent CPU endpoint replay for a prespecified subset of the bounded study.

Use one exact return and one of four secondary conditions in every layout.
Recompute geometry, hold latches, physical commands and event summaries on a
fresh reset per execution. The original archive supplies only the desired
trajectory and frozen early estimates. Archived observations, parameters and
outcomes serve as checks after independent simulation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import bounded_stream as design
import joint_update
from collect_response import sha

HERE = Path(__file__).resolve().parent
LOCK = "8bfa2a6c3d6b42c0887dadfc60fef55ffa8dd84b0a2731f4e3f6a0c5ca558cab"
SENSORS = "eed932bfa20dc797d4c07d44cb84e5e820b299ba0622c507ddae13157a1a4609"
METHODS = ("original","local","learned","scales","local_fixed","learned_fixed","scales_fixed","wait","wait001")
KEYS = ("success","confirmed","continuous","late_hit","hit","pinch_mm","object_mm","offset_mrad",
        "command_clipped","peak_edit_mrad","misses","off_table")
SEED = 40521293
SHIFT,EARLY,REFIT,TAIL = 21,23,33,15


def require(ok,message):
    if not ok:
        raise ValueError(message)


def selection(goals):
    """Choose the two labels before reading any outcome or assignment file."""
    require(goals.shape==(648,11),"Unexpected layout schedule.")
    g = np.random.default_rng(SEED)
    selected = []
    for layout in range(108):
        col = layout%4
        second = 8+col if col<3 else 6+(layout//4)%2
        for column in (layout%6,second):
            choices = np.flatnonzero(goals[:,column]==layout)
            require(len(choices)==6,"Unbalanced scene assignments.")
            selected.append((layout,int(g.choice(choices)),column))
    return np.array(selected).reshape(108,2,3)


def cases(column):
    """Both histories have equal standing for shared secondary queries."""
    column = int(column)
    if column<8:
        learned = [("matched","learned",column%2),("replaced","learned",1-column%2)]
    else:
        learned = [("bank_a","learned",0),("bank_b","learned",1)]
    return [*learned,("local","local",0),("original","original",0)]


def geometry(task,data):
    """Derive target and distractor predicates from centers and pad contacts."""
    ids,top,size = task._ids,task.cfg.table_top_z,task.cfg.cube_size
    pads = task._pad_ids
    touches = set()
    for con in data.contact:
        if con.geom1 in pads:
            touches.add(con.geom2)
        if con.geom2 in pads:
            touches.add(con.geom1)

    def pos(k):
        return data.xpos[ids[k+"_body"]]

    def released(k):
        return ids[k+"_geom"] not in touches

    def inside(k):
        return np.linalg.norm(pos(k)[:2]-task.bowl_xy)<task.radius-size/2 and released(k)

    def above(a,b,height,tol):
        return (abs(pos(a)[2]-(pos(b)[2]+height))<.012
                and np.linalg.norm(pos(a)[:2]-pos(b)[:2])<tol and released(a))

    name = task.name
    cube = pos("cube")
    if name=="block_in_bowl":
        goal = inside("cube") and cube[2]-task.rest_z<.03
    elif name=="block_in_small_bowl":
        goal = inside("cube") and abs(cube[2]-(top+.006+size/2))<task.floor_tol
    elif name=="block_out_of_bowl":
        goal = (np.linalg.norm(cube[:2]-task.bowl_xy)>task.out_distance
                and abs(cube[2]-(top+size/2))<.01 and released("cube"))
    elif name=="two_blocks_in_bowl":
        goal = all(inside(k) and pos(k)[2]-(top+size/2)<.03 for k in ("cube","green"))
    elif name=="color_block_in_bowl":
        placed = {k for k in task.colours if inside(k) and pos(k)[2]-task.rest[k]<.03}
        return task.target in placed,bool(placed-{task.target})
    elif name=="stack_color_blocks":
        pairs = {(a,b) for a in task.colours for b in task.colours if a!=b and above(a,b,size,size/2)}
        expected = (task.target,task.base)
        return expected in pairs,bool(pairs-{expected})
    elif name in ("stack_block","stack_small_block"):
        goal = above("cube","target",task.target_half+size/2,getattr(task,"centre_tol",task.target_half))
    elif name=="stack_three_blocks":
        goal = False
        for base in ("cube","green","blue"):
            if abs(pos(base)[2]-(top+size/2))>.01:
                continue
            stack = [base]
            for _ in range(2):
                nxt = next((k for k in ("cube","green","blue") if k not in stack
                            and above(k,stack[-1],size,task.centre_tol)),None)
                if nxt is None:
                    break
                stack.append(nxt)
            goal |= len(stack)==3
    else:
        raise ValueError(f"Unexpected task {name}.")
    return bool(goal),False


class Events:
    def __init__(self,hold):
        require(hold>0,"Invalid hold.")
        self.hold = hold
        self.hit = -1
        self.consecutive = 0
        self.wrong = self.fallen = False
        self.conditions = [False]

    def step(self,goal,distractor,fallen):
        self.fallen |= bool(fallen)
        self.wrong |= bool(distractor and self.hit<0)
        self.conditions.append(bool(goal and not self.wrong))
        self.consecutive = self.consecutive+1 if self.conditions[-1] else 0
        if self.consecutive>=self.hold and self.hit<0:
            self.hit = len(self.conditions)-1

    def check(self,env,obs):
        task = env.task
        cube = env.data.xpos[task._ids["cube_body"]]
        lo,hi = env.table_xy
        inside = np.all((cube[:2]>=lo)&(cube[:2]<=hi)) and cube[2]>task.cfg.table_top_z-.02
        self.step(*geometry(task,env.data),not inside and cube[2]-task.rest_z<task.cfg.lift_height)
        state = obs.status
        require(obs.tick==state.ticks==len(self.conditions)-1 and state.hold_ticks==self.consecutive
                and self.conditions[-1]==task.condition(env.data,obs.grip)
                and state.success==(self.hit>=0) and state.success_tick==(None if self.hit<0 else self.hit)
                and state.failed==(self.wrong or self.fallen),"Predicate, clock or latch mismatch.")

    def summary(self,stop):
        require(len(self.conditions)==stop+TAIL+1,"Incomplete endpoint extension.")
        ok = 0<self.hit<=stop
        window = self.conditions[self.hit:self.hit+TAIL+1] if ok else []
        return (ok,ok and window[-1],ok and all(window),self.hit>stop,self.hit if ok else -1)


@contextmanager
def drive(arm,truth,early,noise,update):
    """Advance the native physics substeps using an independent control loop."""
    import mujoco
    m,d,ids = arm.model,arm.data,arm.act_ids
    old = m.actuator_biasprm[ids].copy()
    k = m.actuator_gainprm[ids,0]
    ratio = arm.kv_over_kp.copy()
    require(arm.feedforward and np.all(ratio==.1) and np.all(old[:,0]==0.)
            and np.array_equal(old[:,1],-k) and np.array_equal(-old[:,2]/k,ratio)
            and np.all((k>0)&(m.actuator_gaintype[ids]==0)&(m.actuator_biastype[ids]==1)),
            "Unexpected nominal servos.")
    shifted = old.copy()
    shifted[:,0] = k*truth[0]
    shifted[:,2] = old[:,2]*(1.+truth[1])
    lo,hi = m.actuator_ctrlrange[ids].T
    log = {"q":[arm.q_cmd.copy()],"sensor":[d.qpos[arm.qpos_adr].copy()],"edits":[],"limited":[],
           "parameters":[early.copy()],"refit":-1}
    def apply(a,b):
        t = len(log["edits"])
        require(np.array_equal(a,log["q"][-1]) and np.array_equal(log["sensor"][-1],d.qpos[arm.qpos_adr]),
                "State discontinuity.")
        if t==SHIFT:
            m.actuator_biasprm[ids] = shifted
        require(np.array_equal(m.actuator_biasprm[ids],shifted if t>=SHIFT else old),"Motor change mistimed.")
        if t==REFIT and update:
            cmd = np.array(log["q"][SHIFT:])
            observed = np.array(log["sensor"][SHIFT:])+noise
            used = np.array(log["edits"][SHIFT:])
            log["parameters"].append(joint_update.infer(cmd[None],observed[None],used[None],
                                                        noise=.002,nodes=321)[0])
            log["refit"] = t
        delta = b-a
        bias,damping = log["parameters"][-1]
        edit = np.clip(-bias+damping*ratio*15*delta,-.12,.12) if t>=EARLY and update else np.zeros(7)
        limits = np.stack((a+delta/arm.substeps,b))+edit+ratio*delta*15
        log["limited"].append(bool(((limits<lo)|(limits>hi)).any()))
        start,end = (a+edit,b+edit) if edit.any() else (a,b)
        # Preserve floating-point order when substeps recompute the ramp.
        ramp = end-start
        ff = ratio*ramp*15.
        d.ctrl[arm.grip_act] = 255.*arm.grip_cmd
        for sub in range(1,arm.substeps+1):
            d.ctrl[ids] = start+ramp*(sub/arm.substeps)+ff
            mujoco.mj_step(m,d)
        d.ctrl[ids] = end
        log["q"].append(b.copy())
        log["sensor"].append(d.qpos[arm.qpos_adr].copy())
        log["edits"].append(edit)
    try:
        with patch.object(arm,"run_substeps",apply):
            yield log
    finally:
        m.actuator_biasprm[ids] = old


def execute(env,scene,commands,truth,early,noise,update,qpos,qvel,reference=None):
    """Start from reset. Only the nominal replay must follow all archived states."""
    obs = env.reset(scene)
    hold = max(1,int(np.ceil(env.task.cfg.hold_s*15.-1.e-9)))
    events = Events(hold)
    stop = len(commands)
    bodies = [env.model.body(x.name).id for x in env.task.objects()]
    poses,objects = [],[]
    def check(t):
        require(np.array_equal(env.data.qpos,qpos[t]) and np.array_equal(env.data.qvel,qvel[t]),
                f"Original state mismatch at tick {t}.")
    check(0)
    with drive(env.arm,truth,early,noise,update) as log:
        for t in range(1,stop+TAIL+1):
            cmd = commands[min(t,stop)-1]
            obs = env.step(cmd[:12],float(cmd[12]))
            events.check(env,obs)
            if t<=SHIFT or (reference is None and t<=stop):
                check(t)
            if SHIFT<t<=stop:
                poses.append(env.arm.pinch())
                objects.append(env.data.xpos[bodies].copy())
            if t==stop:
                summary = env.summary()
                failure = events.fallen or events.wrong
                wrong,fallen = events.wrong,events.fallen
    require(env.arm.bad_rows==0 and events.hit not in range(SHIFT+1)
            and log["refit"]==(REFIT if update else -1),"Unexpected action or update time.")
    if not update:
        log["parameters"].append(early.copy())
    for name in ("q","edits","sensor","limited","parameters"):
        log[name] = np.array(log[name])
    require(len(log["edits"])==stop+TAIL and not log["edits"][:EARLY].any()
            and (update or not log["edits"].any()),"Wrong control schedule.")
    frames = (np.array(poses),np.array(objects))
    ref = frames if reference is None else reference
    pinch,obj = [1000.*np.linalg.norm(a-b,axis=-1).mean() for a,b in zip(frames,ref,strict=True)]
    angle = 1000.*np.abs(log["sensor"][SHIFT+1:stop+1]-log["q"][SHIFT+1:stop+1]).mean()
    metrics = np.array((*events.summary(stop),pinch,obj,angle,log["limited"][SHIFT:stop].mean(),
                        np.abs(log["edits"][SHIFT:stop]).max()*1000.,summary["ik_misses"],failure),float)
    log.update(conditions=np.array(events.conditions),wrong=wrong,fallen=fallen,values=metrics)
    return log,frames,summary


def compare(log,expected,parameters,positions,cmd,z,update):
    """The primary run supplies only the first twelve responses and event summaries."""
    require(np.isfinite(log["values"]).all() and np.isfinite(expected).all(),"Nonfinite metric.")
    np.testing.assert_array_equal(log["q"][SHIFT:REFIT+1],cmd)
    until = EARLY if update else REFIT
    np.testing.assert_array_equal(log["sensor"][SHIFT:until+1],z[:until-SHIFT+1])
    np.testing.assert_array_equal(log["sensor"][SHIFT+1:REFIT+1],positions)
    np.testing.assert_array_equal(log["parameters"],parameters)
    np.testing.assert_array_equal(log["values"][[0,1,2,3,4,10,11]],expected[[0,1,2,3,4,10,11]])
    np.testing.assert_allclose(log["values"],expected,rtol=0.,atol=1.e-10)


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    config,source,sensors,prior,out,entry,ids,chosen,truth,noise,initial = job
    name = entry["file"]
    with np.load(source/name,allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        u,q,v = f["original"],f["qpos"],f["qvel"]
        np.testing.assert_array_equal(u,f["physical"])
    stop = len(u)
    hit = meta["summary"]["success_tick"]
    require(meta["role"]=="fresh" and meta["world"]==0 and meta["method"]=="native"
            and meta["task"]==entry["task"] and meta["scene"]==entry["scene"]
            and stop==(meta["deadline"] if hit is None else min(meta["deadline"],hit+TAIL))
            and stop>=REFIT and len(q)==len(v)==stop+1 and u.shape==(stop,13)
            and np.isfinite(u).all(),"Recording or original deadline changed.")
    with np.load(sensors/name,allow_pickle=False) as f:
        np.testing.assert_array_equal(ids,f["ids"])
        cmd,z = f["command"],f["observed"]
    cfg = from_dict(SimConfig,config)
    cfg.task.name = meta["task"]
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    rows,traces = [],[]
    zero = np.zeros((2,7))
    with SimEnv(spec) as env:
        nominal,frames,summary = execute(env,meta["scene"],u,zero,zero,noise[0],False,q,v)
        require(summary==meta["summary"] and env.prompt==meta["prompt"]
                and env.max_ticks==meta["deadline"],"Nominal replay changed.")
        np.testing.assert_array_equal(nominal["q"][SHIFT:REFIT+1],cmd)
        for j,(_,b,c) in enumerate(chosen):
            for label,method,h in cases(c):
                theta = initial[method][j,h]
                dynamic = method!="original"
                log,_,_ = execute(env,meta["scene"],u,truth[j],theta,noise[j],dynamic,q,v,frames)
                np.testing.assert_array_equal(log["q"],nominal["q"])
                traces.append(log)
                rows.append(dict(block=int(b),column=int(c),label=label,method=method,history=h,
                                 wrong=bool(log["wrong"]),fallen=bool(log["fallen"])))
    # Read the outcome matrix only after completing all nine fresh simulations.
    with np.load(prior/name,allow_pickle=False) as f:
        require(tuple(f["keys"])==KEYS and tuple(f["methods"])==METHODS
                and int(f["scene"])==meta["scene"] and str(f["task"])==meta["task"]
                and str(f["sensor"])==sha(sensors/name),"Scene identity changed.")
        np.testing.assert_array_equal(ids,f["ids"])
        np.testing.assert_allclose(nominal["values"],f["nominal"],rtol=0.,atol=1.e-10)
        values,params,positions = f["values"],f["parameters"],f["positions"]
    expected = []
    for row,log in zip(rows,traces,strict=True):
        b,c,h,m = row["block"],row["column"],row["history"],row["method"]
        idx = np.flatnonzero((ids==[b,c]).all(1))
        require(len(idx)==1,"Missing or duplicate query.")
        i = int(idx[0])
        key = i,h,METHODS.index(m)
        if m!="learned":
            for array in (values,params,positions):
                np.testing.assert_array_equal(array[key],array[i,1,key[-1]])
        compare(log,values[key],params[key],positions[key],cmd,z[i],m!="original")
        expected.append(values[key])
    data = {field:np.stack([t[field] for t in traces])
            for field in ("conditions","sensor","edits","limited","parameters","values","refit")}
    event_ids = [0,1,2,3,11]
    counts = data["values"][:,event_ids].sum(axis=0).astype(int)
    np.testing.assert_array_equal(counts,np.array(expected)[:,event_ids].sum(0))
    with (out/name).open("xb") as f:
        np.savez_compressed(f,**data,rows=json.dumps(rows,sort_keys=True),joint=nominal["q"],stop=stop,
                            keys=KEYS,source=entry["sha"],replay=sha(prior/name))
    print("Checked",meta["scene"],len(rows),flush=True)
    return dict(scene=meta["scene"],task=meta["task"],file=name,sha=sha(out/name),stop=stop,
                events={KEYS[i]:int(n) for i,n in zip(event_ids,counts,strict=True)},
                branches=len(rows),trials=rows)


def load_json(path,expected=None):
    if expected is not None:
        require(sha(path)==expected,f"Changed file {path}.")
    return json.loads(path.read_text())


def jobs(runs,locked,out):
    from bounded_replay import VERSIONS
    d,entries = design.assignments(runs)
    chosen = selection(d["goal"])
    # Rebuild independent post-command sensor noise in original row order.
    noise = np.random.default_rng(19707424).normal(0.,.001,(648,11,13,7))
    noise[:,:,0] = 0.
    info = load_json(locked/"complete.json",LOCK)
    require(info["stream"]==SENSORS and sha(locked/"assigned.npz")==info["assigned"],
            "Wrong estimates or sensing run.")
    with np.load(locked/"assigned.npz",allow_pickle=False) as f:
        theta = {k:f[k] for k in ("learned","local","original")}
    require(not theta["original"].any() and np.array_equal(theta["local"][:,:,0],theta["local"][:,:,1]),
            "Original or local estimates changed.")
    cfg = load_json(runs/"option-b-capture-v2/settings.json",design.SETTINGS_SHA)["config"]
    stream = runs/"bounded-stream-v1"
    sensors = load_json(stream/"complete.json",SENSORS)
    panel = runs/"contact-fresh-a6-v1"
    load_json(panel/"complete.json",design.PANEL)
    roots = [runs/f"bounded-roll-{p}-v2" for p in range(4)]
    require(all((r/"complete.json").is_file() for r in roots),"Wait for all four replay archives.")
    archives,records = [],{}
    versions = {n:sha(HERE/n) for n in VERSIONS}
    for p,folder in enumerate(roots):
        wanted = dict(format="bounded-replay-v1",part=p,shards=4,methods=list(METHODS),
                      reference=LOCK,programs=versions,settings=design.SETTINGS_SHA)
        plan = load_json(folder/"plan.json")
        done = load_json(folder/"complete.json")
        require(plan==wanted and {k:v for k,v in done.items() if k not in ("rows","job")}==wanted
                and len(done["rows"])==27,"Wrong replay shard.")
        archives.append(sha(folder/"complete.json"))
        for record in done["rows"]:
            name = record["file"]
            require(name==Path(name).name and name not in records,"Ambiguous replay file.")
            records[name] = p,record
    source = runs/design.SOURCE
    result = []
    for (bank,entry,ids),sensor in zip(entries,sensors["rows"],strict=True):
        if bank!="query":
            continue
        name = entry["file"]
        part,record = records.pop(name)
        layout = len(result)
        require(layout%4==part and len(ids)==record["observations"]==66 and
                (d["goal"][tuple(ids.T)]==layout).all() and record["scene"]==entry["scene"]
                and record["task"]==entry["task"] and sha(roots[part]/name)==record["sha"]
                and sha(source/name)==record["source"]==entry["sha"]==sensor["source"]
                and sha(stream/name)==record["sensor"]==sensor["sha"] and name==sensor["file"]
                and record["panel"]==sha(panel/name),"Layout, source or branch changed.")
        pair = chosen[layout]
        ix = tuple(pair[:,1:].T)
        start = {key:t[ix] for key,t in theta.items()}
        result.append((cfg,source,stream,roots[part],out,entry,ids,pair,d["query"][ix],noise[ix],start))
    require(len(result)==108 and not records,"Missing or extra scene.")
    return result,archives,chosen


def run(runs,locked,out,workers):
    import mujoco
    from praxis_sim import assets
    require(0<workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers))
            and not os.environ.get("SLURM_JOB_GPUS"),"Use a CPU allocation.")
    assets.ensure_assets(os.environ["PRAXIS_SIM_CACHE"],download=False)
    todo,archives,chosen = jobs(runs,locked,out)
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker,todo))
    require(sum(r["branches"] for r in rows)==864 and all(sha(out/r["file"])==r["sha"] for r in rows),
            "Incomplete endpoint check.")
    events = {k:sum(r["events"][k] for r in rows) for k in rows[0]["events"]}
    report = dict(format="bounded-endpoint-v1",seed=SEED,selection=chosen.tolist(),archives=archives,
                  reference=LOCK,stream=SENSORS,settings=design.SETTINGS_SHA,source=design.SRC,
                  versions={n:sha(HERE/n) for n in ("bounded_endpoint.py","joint_update.py","joint_prefix.py",
                                                    "joint_mixture.py","bounded_stream.py")},
                  numpy=np.__version__,mujoco=mujoco.__version__,job=os.environ.get("SLURM_JOB_ID"),
                  branches=864,queries=216,nominal=108,events=events,rows=rows)
    with (out/"complete.json").open("x") as f:
        json.dump(report,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
    print("Verified 108 nominal trajectories and 864 replay endpoints",sha(out/"complete.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs","locked","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--workers",type=int,default=12)
    run(**vars(parser.parse_args()))
