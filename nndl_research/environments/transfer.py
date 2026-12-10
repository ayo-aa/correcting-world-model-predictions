"""Franka transfer tasks on the released Praxis MuJoCo rig."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

import praxis_sim  # noqa: F401  Select the graphics backend before importing MuJoCo.
import mujoco
import numpy as np
from praxis_sim.robot import Cameras, SimArm, GRIP_CTRL_MAX, pos_rot_to_pose12
from praxis_sim.scene import (
    CONTROL_HZ,
    PINCH_OFFSET,
    SceneConfig,
    WorldCamera,
    build_model,
)
from praxis_sim.scripted import down_rotation
from praxis_sim.suite_hard import PickColorBlock, block_name
from praxis_sim.tasks import TaskConfig

ROOT = Path(__file__).resolve().parents[2]
BOX = mujoco.mjtGeom.mjGEOM_BOX
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class OutcomeRules:
    """Provisional development thresholds. Heights and distances use metres."""

    lift_primary: str = "praxis-pick-color-block"
    drawer_rule: str = "final-hold-inclusive"
    drawer_hold_s: float = 0.25
    lift_height: float = 0.03
    raise_distance: float = 0.10
    goal_radius: float = 0.03
    goal_hold_s: float = 0.25
    settling_s: float = 0.50
    drawer_extension: float = 0.05
    source_travel_tolerance: float = 1e-5

    def __post_init__(self):
        if self.lift_primary not in ("terminal-height", "praxis-pick-color-block"):
            raise ValueError("Unknown lift completion rule")
        if self.drawer_rule not in ("full-settle-strict", "final-hold-inclusive"):
            raise ValueError("Unknown drawer completion rule")
        if not all(np.isfinite(v) and v > 0 for k, v in vars(self).items() if k not in {"lift_primary", "drawer_rule"}):
            raise ValueError("All outcome thresholds must be positive and finite")
        if max(self.goal_hold_s, self.drawer_hold_s) > self.settling_s:
            raise ValueError("The goal hold must fit within the settling interval")


def add_fixture(spec, goal, goal_radius, offset=(0.0, 0.0), variant="standard"):
    if variant not in ("standard", "wide"):
        raise ValueError("Unknown drawer geometry")
    dx, dy = offset
    width = 0.014 if variant == "wide" else 0.0
    world = spec.worldbody

    def box(body, name, pos, size, color, **kwargs):
        return body.add_geom(
            type=BOX, name=name, pos=pos, size=size, rgba=color, **kwargs
        )

    wood = [0.34, 0.21, 0.13, 1]
    for side in [-1, 1]:
        box(
            world,
            f"cabinet_{side}",
            [0.63 + dx, -0.25 + dy + side * (0.077 + width), 0.06],
            [0.075, 0.007, 0.06],
            wood,
        )
    box(
        world,
        "cabinet_back",
        [0.71 + dx, -0.25 + dy, 0.06],
        [0.006, 0.08 + width, 0.06],
        wood,
    )
    body = world.add_body(name="drawer", pos=[0.55 + dx, -0.25 + dy, 0.065])
    body.add_joint(
        name="drawer_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[-1, 0, 0],
        limited=True,
        range=[0, 0.13],
        damping=1,
        frictionloss=0.28,
    )
    box(
        body,
        "drawer_front",
        [0, 0, 0],
        [0.008, 0.064 + width, 0.043],
        [0.48, 0.32, 0.2, 1],
        mass=0.18,
    )
    box(
        body,
        "drawer_floor",
        [0.07, 0, -0.037],
        [0.063, 0.06 + width, 0.005],
        wood,
        mass=0.09,
    )
    for side in [-1, 1]:
        box(
            body,
            f"post_{side}",
            [-0.04, side * (0.029 + width / 2), 0.018],
            [0.035, 0.005, 0.005],
            [0.32, 0.34, 0.35, 1],
            mass=0.01,
        )
    box(
        body,
        "handle",
        [-0.078, 0, 0.018],
        [0.008, 0.036 + width / 2, 0.008],
        [0.68, 0.72, 0.75, 1],
        mass=0.025,
        friction=[1.3, 0.005, 0.0001],
        condim=4,
    )
    body.add_site(
        name="front_center", pos=[-0.008, 0, 0], size=[0.001], rgba=[0, 0, 0, 0]
    )
    if goal is not None:
        world.add_geom(
            name="goal",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[*goal, 0.0002],
            size=[goal_radius, 0.0002],
            rgba=[0.94, 0.91, 0.86, 1],
            contype=0,
            conaffinity=0,
        )


class MeasuredArm(SimArm):
    """Collect contacts at each native physics substep using the released control law."""

    sample_callback = None

    def run_substeps(self, q_prev, q_new):
        if self.sample_callback is None:
            return super().run_substeps(q_prev, q_new)
        delta = q_new - q_prev
        ff = self.kv_over_kp * delta * CONTROL_HZ if self.feedforward else 0.0
        self.data.ctrl[self.grip_act] = GRIP_CTRL_MAX * self.grip_cmd
        for i in range(self.substeps):
            self.data.ctrl[self.act_ids] = (
                q_prev + delta * ((i + 1) / self.substeps) + ff
            )
            mujoco.mj_step(self.model, self.data)
            self.sample_callback()
        if self.feedforward:
            self.data.ctrl[self.act_ids] = q_new


class TransferEnv:
    """One seeded staged decision. Each native command has one 15 Hz tick."""

    def __init__(
        self,
        task,
        seed=0,
        render=False,
        rules=None,
        fixture_variant="standard",
        scene_scheme="legacy",
    ):
        self.rules = OutcomeRules() if rules is None else rules
        if task not in ("lift", "push", "drawer"):
            raise ValueError("Expected lift, push or drawer")
        self.task, self.seed = task, int(seed)
        rng = np.random.default_rng(seed)
        self.blocks = PickColorBlock(TaskConfig(cube_yaw_deg=(0, 0)))
        names = list(self.blocks.colours)
        rng.shuffle(names)
        self.scene_scheme = scene_scheme
        self.approach_yaw_deg = 0.0
        self.layout_family = "legacy"
        self.layout_region = "legacy"
        self.rejected_placements = 0
        self.push_direction = np.array([1.0, 0.0])
        if scene_scheme == "legacy":
            anchors = np.array(
                [[0.48, 0.04], [0.47, 0.24], [0.61, 0.24], [0.68, 0.06], [0.40, -0.12]]
            )
            points = anchors + rng.uniform(-0.008, 0.008, (5, 2))
        elif scene_scheme == "source-v1" and task in ("lift", "push"):
            # Four target regions per task with a continuous draw within each region.
            index = self.seed % 4
            self.layout_region = f"{task}-region-{index}"
            self.layout_family = f"{task}-source-v1-{self.seed}"
            centers = {
                "lift": [(0.46, 0.00), (0.51, 0.09), (0.53, 0.00), (0.46, 0.11)],
                "push": [(0.45, 0.02), (0.48, 0.10), (0.50, 0.00), (0.45, 0.12)],
            }
            target = np.array(centers[task][index]) + rng.uniform(-0.022, 0.022, 2)
            self.approach_yaw_deg = float(rng.uniform(-15.0, 15.0))
            theta = np.deg2rad(self.approach_yaw_deg)
            self.push_direction = np.array([np.cos(theta), np.sin(theta)])
            points = [target]
            # Protect the open-finger approach and the full push corridor.
            origin = target - 0.06 * self.push_direction
            span = 0.19 * self.push_direction
            for _ in range(400):
                point = rng.uniform([0.34, -0.11], [0.72, 0.28])
                along = np.clip(np.dot(point - origin, span) / np.dot(span, span), 0, 1)
                blocked = (
                    task == "push"
                    and np.linalg.norm(point - (origin + along * span)) < 0.10
                )
                if blocked or any(
                    np.linalg.norm(point - prior) < 0.115 for prior in points
                ):
                    self.rejected_placements += 1
                    continue
                points.append(point)
                if len(points) == 5:
                    break
            if len(points) != 5:
                raise ValueError(
                    "The candidate layout exhausted its placement attempts"
                )
        else:
            raise ValueError(
                "Expected legacy or source-v1; source-v1 requires lift or push"
            )
        self.block_xy = dict(zip(names, points))
        self.fixture_offset = rng.uniform(-0.012, 0.012, 2)
        self.fixture_variant = fixture_variant
        self.color = names[0]
        self.goal = self.block_xy[self.color] + 0.095 * self.push_direction
        local_cache = ROOT / ".runtime" / "cpu-assets"
        default_cache = local_cache if local_cache.is_dir() else ROOT / "assets"
        self.scene = SceneConfig(
            assets_dir=os.environ.get("PRAXIS_SIM_CACHE", str(default_cache)),
            download=False,
            msaa_samples=0,
            exterior=WorldCamera((0.10, -0.55, 0.40), (0.53, -0.02, 0.10), 70.0),
            overview_width=0,
            overview_height=0,
        )
        self.model = build_model(
            self.scene,
            self.blocks.objects(),
            [],
            lambda s: add_fixture(
                s,
                self.goal if task == "push" else None,
                self.rules.goal_radius,
                self.fixture_offset,
                self.fixture_variant,
            ),
        )
        self.data = mujoco.MjData(self.model)
        self.arm = MeasuredArm(self.model, self.data)
        self.blocks.bind(self.model)
        self.blocks.set_target(self.color)
        self.arm.reset()
        self.blocks.put_blocks(rng, self.data, self.block_xy)
        mujoco.mj_forward(self.model, self.data)
        self.arm.settle(0.3)
        self.target_id = "drawer_front" if task == "drawer" else block_name(self.color)
        self.prompt = {
            "lift": self.blocks.prompt,
            "push": f"Push the {self.color} block onto the disk.",
            "drawer": "Open the drawer.",
        }[task]
        self.target_geom = self.model.geom(self.target_id).id
        self.robot_geoms = {
            i
            for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i]
            and self.model.body_rootid[self.model.geom_bodyid[i]]
            == self.model.body_rootid[self.model.body("link7").id]
        }
        self.fixture_geoms = {
            self.model.geom(n).id
            for n in (
                "cabinet_-1",
                "cabinet_1",
                "cabinet_back",
                "drawer_front",
                "drawer_floor",
                "post_-1",
                "post_1",
                "handle",
            )
        }
        self.block_geoms = {self.model.geom(block_name(c)).id for c in names}
        self.slide = int(self.model.joint("drawer_slide").qposadr[0])
        # The source pilot uses the symmetric finger axis closest to the home wrist.
        base_yaw = -np.pi / 2 if scene_scheme == "source-v1" else np.pi / 2
        rot = down_rotation(
            0 if task == "drawer" else base_yaw + np.deg2rad(self.approach_yaw_deg)
        )
        flange = self.data.site_xmat[self.arm.flange_site].reshape(3, 3)
        self.rot = rot @ flange.T @ self.arm.site_pose()[1]
        target = self.data.geom_xpos[self.target_geom].copy()
        if task == "drawer":
            target = self.data.geom_xpos[self.model.geom("handle").id].copy()
        shift = {
            "lift": [0, 0, 0.026],
            "push": [*(-0.06 * self.push_direction), 0.008],
            "drawer": [0, 0, 0.043],
        }[task]
        self.staged_pinch = target + shift
        for offset in [0.12, 0.07, 0.035, 0]:
            row = self._row(self.staged_pinch + [0, 0, offset])
            for _ in range(10):
                self.arm.tick(row, 1.0 if task == "push" else 0.0)
        mujoco.mj_forward(self.model, self.data)
        self.blocks.start(self.model, self.data)
        self.start = self.xyz().copy()
        self.staging_position_error_m = float(
            np.linalg.norm(self.arm.pinch() - self.staged_pinch)
        )
        cos_angle = (np.trace(self.rot.T @ self.arm.site_pose()[1]) - 1.0) / 2.0
        self.staging_rotation_error_deg = float(
            np.rad2deg(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        )
        if scene_scheme == "source-v1" and (
            self.staging_position_error_m > 0.002
            or self.staging_rotation_error_deg > 2.0
        ):
            raise ValueError(
                "The seeded source approach exceeds the 2 mm or 2 degree staging tolerance"
            )
        target_contact, fixture_contact = self._contacts()
        if (
            target_contact
            or (scene_scheme == "source-v1" and fixture_contact)
            or abs(self.data.qpos[self.slide]) > self.rules.source_travel_tolerance
        ):
            raise ValueError(
                "The seeded decision starts in contact or with an open drawer"
            )
        if (
            task == "push"
            and np.linalg.norm(self.start[:2] - self.goal) <= self.rules.goal_radius
        ):
            raise ValueError("The seeded push starts inside the goal")
        self.camera = Cameras(self.model, self.scene) if render else None
        self.tick = 0
        self.done = False
        self.audit = {
            "fixture_contact": False,
            "max_extension_m": 0.0,
            "robot_contact": False,
            "off_table": False,
        }
        self.physics_trace = []
        self.trace_colours = sorted(self.blocks.colours, key=lambda c: self.model.geom(block_name(c)).id)
        self.trace_qpos = [int(self.model.joint(block_name(c) + "_joint").qposadr[0]) for c in self.trace_colours]
        self.trace_drawer_origin = (self.data.site_xpos[self.model.site("front_center").id].copy()
                                    + [self.data.qpos[self.slide], 0., 0.])
        self.arm.sample_callback = self._sample
        self._initial = self.snapshot()
        if render and scene_scheme == "source-v1":
            staged = self.observe()
            if not (staged["fixture_visible"] and staged["executed_visible"]):
                self.close()
                raise ValueError(
                    "The staged source frame must show the target point and drawer front"
                )

    def _row(self, pinch):
        return pos_rot_to_pose12(np.asarray(pinch) + [0, 0, PINCH_OFFSET], self.rot)

    def xyz(self):
        if self.task == "drawer":
            return self.data.site_xpos[self.model.site("front_center").id]
        return self.data.geom_xpos[self.target_geom]

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, STATE))
        mujoco.mj_getState(self.model, self.data, state, STATE)
        return dict(
            state=state,
            q_cmd=self.arm.q_cmd.copy(),
            grip=self.arm.grip_cmd,
            tick=self.tick,
            done=self.done,
            audit=copy.deepcopy(self.audit),
            seed=self.seed,
            fixture_variant=self.fixture_variant,
            scene_scheme=self.scene_scheme,
            layout_family=self.layout_family,
            layout_region=self.layout_region,
            approach_yaw_deg=self.approach_yaw_deg,
            block_xy={k: np.asarray(v).tolist() for k, v in self.block_xy.items()},
            fixture_offset=self.fixture_offset.tolist(),
            goal_xy=self.goal.tolist(),
            rejected_placements=self.rejected_placements,
            staging_position_error_m=self.staging_position_error_m,
            staging_rotation_error_deg=self.staging_rotation_error_deg,
            task=self.task,
            status=copy.deepcopy(self.blocks.status),
            wrong=self.blocks.wrong,
            ik_misses=self.arm.ik_misses,
            bad_rows=self.arm.bad_rows,
        )

    def restore(self, snapshot=None):
        s = self._initial if snapshot is None else snapshot
        if (
            s["task"],
            s["seed"],
            s["fixture_variant"],
            s.get("scene_scheme", "legacy"),
        ) != (
            self.task,
            self.seed,
            self.fixture_variant,
            self.scene_scheme,
        ):
            raise ValueError("The saved scene differs from this task or seed")
        self.physics_trace.clear()
        mujoco.mj_setState(self.model, self.data, s["state"], STATE)
        mujoco.mj_forward(self.model, self.data)
        self.arm.q_cmd, self.arm.grip_cmd = s["q_cmd"].copy(), s["grip"]
        self.arm.ik_misses, self.arm.bad_rows = s["ik_misses"], s["bad_rows"]
        self.blocks.status, self.blocks.wrong = copy.deepcopy(s["status"]), s["wrong"]
        self.tick, self.done, self.audit = (
            s["tick"],
            s["done"],
            copy.deepcopy(s["audit"]),
        )

    def projection(self):
        cam = self.model.camera("exterior").id
        w, h = self.scene.image_width, self.scene.image_height
        f = h / (2 * np.tan(np.deg2rad(self.model.cam_fovy[cam]) / 2))
        r = np.diag([1, -1, -1]) @ self.data.cam_xmat[cam].reshape(3, 3).T
        return np.array(
            [[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]]
        ) @ np.column_stack((r, -r @ self.data.cam_xpos[cam]))

    def _contacts(self):
        pairs = [set(map(int, c.geom)) for c in self.data.contact]
        target = (
            self.fixture_geoms
            - {
                self.model.geom(n).id
                for n in ("cabinet_-1", "cabinet_1", "cabinet_back")
            }
            if self.task == "drawer"
            else {self.target_geom}
        )
        return (
            any(p & target and p & self.robot_geoms for p in pairs),
            any(
                p & self.fixture_geoms and p & (self.robot_geoms | self.block_geoms)
                for p in pairs
            ),
        )

    def observe(self):
        xyz = self.xyz().copy()
        p = self.projection()
        uvw = p @ np.r_[xyz, 1.0]
        out = dict(
            time_s=float(self.data.time),
            tick=self.tick,
            target_xyz=xyz,
            target_xy_px=uvw[:2] / uvw[2],
            projection=p,
            extension_m=float(self.data.qpos[self.slide]),
            contact=self._contacts()[0],
            ee_pose=self.arm.ee_pose(),
            grip=self.arm.grip(),
            target_id=self.target_id,
            executed_visible=None,
            fixture_visible=None,
            target_body_quat=self.data.xquat[
                self.model.geom_bodyid[self.target_geom]
            ].copy(),
            drawer_body_xyz=self.data.xpos[self.model.body("drawer").id].copy(),
            contact_geom_pairs=[tuple(map(int, c.geom)) for c in self.data.contact],
        )
        if self.camera is not None:
            out.update(self.camera.render(self.data, overview=False))
            renderer = self.camera.model_views
            renderer.enable_segmentation_rendering()
            try:
                renderer.update_scene(self.data, camera="exterior")
                seg = renderer.render()
                out["fixture_visible"] = bool(
                    np.any(
                        (seg[:, :, 0] == self.model.geom("drawer_front").id)
                        & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                    )
                )
                u, v = np.rint(out["target_xy_px"]).astype(int)
                out["executed_visible"] = bool(
                    uvw[2] > 0
                    and 0 <= u < seg.shape[1]
                    and 0 <= v < seg.shape[0]
                    and tuple(seg[v, u])
                    == (self.target_geom, int(mujoco.mjtObj.mjOBJ_GEOM))
                )
            finally:
                renderer.disable_segmentation_rendering()
        return out

    def _sample(self):
        contact, fixture = self._contacts()
        self.audit["robot_contact"] |= contact
        self.audit["fixture_contact"] |= fixture
        self.audit["max_extension_m"] = max(
            abs(self.data.qpos[self.slide]), self.audit["max_extension_m"]
        )
        pos = self.xyz()
        self.audit["off_table"] |= bool(
            pos[2] < 0 or abs(pos[0] - 0.6) > 0.45 or abs(pos[1]) > 0.7
        )
        # Read integrated coordinates directly. Derived geom poses can lag one substep between forward passes.
        blocks = [self.data.qpos[i:i+3] for i in self.trace_qpos]
        extension = float(self.data.qpos[self.slide])
        point = (self.trace_drawer_origin - [extension, 0., 0.] if self.task == "drawer"
                 else blocks[self.trace_colours.index(self.color)])
        row = [float(self.data.time), *point, extension, float(contact), float(fixture), *np.concatenate(blocks)]
        # The final forward pass at a tick boundary refreshes Cartesian coordinates.
        if self.physics_trace and self.physics_trace[-1][0] == row[0]:
            self.physics_trace[-1] = row
        else:
            self.physics_trace.append(row)
        return np.linalg.norm(pos[:2] - self.goal), self.data.qpos[self.slide]

    def step(self, pose12, grip):
        if self.done:
            raise RuntimeError(
                "Restore the staged scene before starting another attempt"
            )
        self.arm.tick(pose12, grip)
        mujoco.mj_forward(self.model, self.data)
        self.tick += 1
        self._sample()
        self.blocks.update(
            self.data,
            self.arm.pinch(),
            self.arm.grip(),
            (np.array([0.15, -0.7]), np.array([1.05, 0.7])),
        )
        return self.observe()

    def scripted_chunk(self, positive=True, n=21):
        """Return a development controller in absolute policy coordinates."""
        if n < 1:
            raise ValueError("A chunk needs at least one command")
        for t in np.arange(1, n + 1) / n:
            pinch = self.staged_pinch.copy()
            grip = float(self.task == "push")
            if positive:
                if self.task == "push":
                    pinch[:2] += self.push_direction * 0.126 * min(t / 0.9, 1.0)
                else:
                    pinch[2] -= (0.027 if self.task == "lift" else 0.043) * min(
                        t / 0.22, 1.0
                    )
                    grip = float(t > 0.22)
                    if self.task == "drawer":
                        pinch[0] -= 0.09 * np.clip((t - 0.56) / 0.44, 0, 1)
            yield self._row(pinch), grip

    def scripted_lift_motion_diagnostic(self):
        """Script a grasp and an 8 cm hand raise within one 21-command interval."""
        if self.task != "lift":
            raise ValueError("The lift-motion diagnostic requires a lifting task")
        for i, (pose, grip) in enumerate(self.scripted_chunk(True), start=1):
            pose = pose.copy()
            pose[2] += 0.08 * np.clip((i - 11) / 10, 0, 1)
            yield pose, grip

    def finish(self, continuation_observer=None):
        if self.done or self.tick == 0:
            raise RuntimeError("Execute a native chunk once before finishing")
        native_ticks = self.tick
        if self.task == "lift":
            pos, rot = self.arm.site_pose()
            for i in range(1, 16):
                obs = self.step(
                    pos_rot_to_pose12(
                        pos + [0, 0, self.rules.raise_distance * i / 15], rot
                    ),
                    self.arm.grip_cmd,
                )
                if continuation_observer is not None:
                    continuation_observer(obs)
        else:
            samples = [self._sample()]
            steps = round(self.rules.settling_s / self.model.opt.timestep)
            for i in range(1, steps + 1):
                mujoco.mj_step(self.model, self.data)
                mujoco.mj_forward(self.model, self.data)
                samples.append(self._sample())
                if continuation_observer is not None and (
                    i % self.arm.substeps == 0 or i == steps
                ):
                    continuation_observer(self.observe())
        pos = self.xyz()
        lift = float(pos[2] - self.start[2])
        distance = float(np.linalg.norm(pos[:2] - self.goal))
        ext = float(self.data.qpos[self.slide])
        if self.task == "lift":
            success = lift >= self.rules.lift_height
            shortfall = max(0.0, self.rules.lift_height - lift)
            if self.rules.lift_primary == "praxis-pick-color-block":
                success = self.blocks.status.success
                shortfall = 0.0 if success else max(0.0, self.blocks.cfg.lift_height - lift)
        elif self.task == "push":
            tail = int(np.ceil(self.rules.goal_hold_s / self.model.opt.timestep)) + 1
            shortfall = max(
                0.0, max(d for d, _ in samples[-tail:]) - self.rules.goal_radius
            )
            success = (
                all(d <= self.rules.goal_radius for d, _ in samples[-tail:])
                and not self.audit["off_table"]
            )
        else:
            if self.rules.drawer_rule == "final-hold-inclusive":
                tail = int(np.ceil(self.rules.drawer_hold_s / self.model.opt.timestep)) + 1
                extensions = [e for _, e in samples[-tail:]]
                success = min(extensions) >= self.rules.drawer_extension
            else:
                extensions = [e for _, e in samples]
                success = min(extensions) > self.rules.drawer_extension
            shortfall = max(0.0, self.rules.drawer_extension - min(extensions))
        fixture_clean = (
            not self.audit["fixture_contact"]
            and self.audit["max_extension_m"] <= self.rules.source_travel_tolerance
        )
        self.done = True
        return dict(
            success=bool(success),
            native_ticks=native_ticks,
            lift_m=lift,
            extension_m=ext,
            goal_distance_m=distance if self.task == "push" else None,
            task_shortfall_m=float(shortfall),
            source_fixture_clean=bool(fixture_clean),
            source_training_eligible=bool(
                self.task in ("lift", "push") and fixture_clean
            ),
            terminal_lift_3cm=bool(lift >= 0.03) if self.task == "lift" else None,
            stock_lift=bool(self.blocks.status.success),
            wrong_block=bool(self.blocks.wrong),
            **self.audit,
        )

    def close(self):
        if self.camera is not None:
            self.camera.close()
            self.camera = None
