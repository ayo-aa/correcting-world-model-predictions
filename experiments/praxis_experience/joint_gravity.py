"""Change the gravity compensation of three robot body groups at a fixed pose.

The groups are link0 through link3, link4 through link7, and the attachment
with every g/ gripper body. Task objects retain their own compensation.
Let c_i and d_i be the ordinary and disturbed compensation of body i.
At its center of mass the missing support force is

    F_i = -(c_i - d_i) m_i gravity.

The missing generalized torque is the sum of J_i(q).T @ F_i, where J_i is
the translational Jacobian of that center of mass. The controller divides
each arm component by the corresponding actuator gain and clips the ramp
offset to the existing joint edit limit. The fixed control evaluates the
same expression once at the common starting pose. The oracle recomputes
the torque before each tick using only the current joint positions.
"""
from __future__ import annotations

from contextlib import contextmanager
from itertools import product

import numpy as np

from joint_response import DOF, MAX_EDIT, require

LEVELS = (.25, .50, .75)
GROUPS = ("link0 through link3", "link4 through link7", "attachment and g/ bodies")
SIGNS = tuple(product((-1, 1), repeat=3))
TOLERANCE_NM = 1.e-10


def machines():
    """Index zero is ordinary. Each severity uses the same eight ordered sign patterns."""
    return np.asarray([(1., 1., 1.), *(1. + level*np.asarray(sign) for level in LEVELS for sign in SIGNS)])


def groups(model):
    """Return one group index per body. The value -1 preserves all other bodies."""
    result = np.full(model.nbody, -1, dtype=int)
    for i in range(model.nbody):
        name = model.body(i).name
        if name in ("link0", "link1", "link2", "link3"):
            result[i] = 0
        elif name in ("link4", "link5", "link6", "link7"):
            result[i] = 1
        elif name == "attachment" or name.startswith("g/"):
            result[i] = 2
    require(np.sum(result == 0) == np.sum(result == 1) == 4 and np.sum(result == 2) >= 2,
            "Expected the seven-link robot with its gripper.")
    return result


class Gravity:
    """Compute the missing arm torque with a separate kinematic workspace."""

    def __init__(self, arm, factors):
        import mujoco
        self.arm, self.model = arm, arm.model
        m = self.model
        self.factors = np.asarray(factors, dtype=float)
        require(self.factors.shape == (3,) and np.isfinite(self.factors).all()
                and (self.factors >= .25).all() and (self.factors <= 1.75).all(),
                "Supply three compensation factors between 0.25 and 1.75.")
        group = groups(m)
        robot = group >= 0
        self.nominal = m.body_gravcomp.copy()
        require(np.all(self.nominal[robot] == 1.) and np.linalg.norm(m.opt.gravity) > 0.,
                "Start from ordinary gravity compensation.")
        self.changed = self.nominal.copy()
        self.changed[robot] *= self.factors[group[robot]]
        ids = arm.act_ids
        self.gain = m.actuator_gainprm[ids, 0].copy()
        j = m.actuator_trnid[ids, 0]
        self.dof = m.jnt_dofadr[j].copy()
        require(len(ids) == len(set(self.dof.tolist())) == DOF and np.all(self.gain > 0.)
                and np.array_equal(m.jnt_qposadr[j], arm.qpos_adr)
                and np.all(m.actuator_gear[ids, 0] == 1.), "Unexpected arm transmission.")
        force = -((self.nominal-self.changed)*m.body_mass)[:, None] * m.opt.gravity
        self.forces = [(int(i), force[i].copy()) for i in np.flatnonzero(robot & np.any(force != 0., axis=1))]
        self.work = mujoco.MjData(m)
        self.zero = np.zeros(3)
        self.verifications = 0
        self.max_error_nm = 0.

    def torque(self):
        """Refresh kinematics from qpos without changing the live solver or its warm start."""
        import mujoco
        m, d = self.model, self.work
        d.qpos[:] = self.arm.data.qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        result = np.zeros(m.nv)
        for i, force in self.forces:
            mujoco.mj_applyFT(m, d, force, self.zero, d.xipos[i], i, result)
        return result[self.dof]

    def verify(self):
        """Independently subtract MuJoCo's two passive compensation torque readings."""
        import mujoco
        m, d = self.model, self.work
        require(np.array_equal(m.body_gravcomp, self.changed), "Gravity compensation changed during a branch.")
        predicted = self.torque()
        mujoco.mj_forward(m, d)
        altered = d.qfrc_gravcomp[self.dof].copy()
        try:
            m.body_gravcomp[:] = self.nominal
            mujoco.mj_forward(m, d)
            difference = d.qfrc_gravcomp[self.dof] - altered
        finally:
            m.body_gravcomp[:] = self.changed
        error = float(np.max(abs(predicted-difference)))
        require(error <= TOLERANCE_NM, "Computed support torques disagree with the simulator.")
        self.verifications += 1
        self.max_error_nm = max(self.max_error_nm, error)
        return error

    def edit(self):
        return np.clip(self.torque()/self.gain, -MAX_EDIT, MAX_EDIT)

    def policy(self, previous, requested, measured, ratio):
        return self.edit()


@contextmanager
def gravity(arm, factors):
    """Change only the selected body coefficients and restore them on every exit."""
    field = Gravity(arm, factors)
    try:
        field.model.body_gravcomp[:] = field.changed
        field.verify()
        yield field
    finally:
        field.model.body_gravcomp[:] = field.nominal
