"""Fixed split and interventions for held-out response correction.

This benchmark starts from saved histories. At each decision a new delay
takes effect with a FIFO primed by the actual preceding commands. Friction
changes at that same decision. The projector never receives the world ID.
"""
from __future__ import annotations

import numpy as np

HORIZON = 12
HISTORY = 6
MAX_OBJECTS = 5
GROUPS = {
    "train": ("lift_cube", "pick_color_block", "move_block",
              "cube_on_plate", "cube_on_small_plate", "cube_on_color"),
    "validation": ("cube_in_tray",),
    "bowl": ("block_in_bowl", "block_in_small_bowl", "block_out_of_bowl",
             "color_block_in_bowl", "two_blocks_in_bowl"),
    "stack": ("stack_block", "stack_color_blocks", "stack_small_block",
              "stack_three_blocks"),
    "stress": ("peg_in_hole_6mm", "press_button"),
}
GROUP = {t: g for g, names in GROUPS.items() for t in names}
assert len(GROUP) == sum(map(len, GROUPS.values())) == 18

# Indices 7 and 8 are new pairings of familiar values. Index 9 is interpolation.
# The first row in each action set is the untouched proposal.
WORLDS = ((0, 1.), (2, 1.), (4, 1.), (0, .35), (0, 1.6), (2, .35), (4, 1.6),
          (4, .35), (2, 1.6), (3, .65))
FIT = tuple(range(7))
RECOMBINE = (7, 8)
INTERPOLATE = (9,)
ACTIONS = ("native", "arm", "grip", "both")


def choices(sequence, grip_sign):
    """Advance the arm by two ticks or vary closure. Leave row zero intact."""
    assert sequence.ndim == 2 and sequence.shape[1] == 13 and len(sequence) >= HORIZON
    assert grip_sign in (-1, 1)
    sequence = sequence[:HORIZON]
    u = np.stack([sequence] * len(ACTIONS))
    t = np.arange(HORIZON)
    indices = np.minimum(t + np.minimum(t, 2), len(sequence) - 1)
    u[[1, 3], :, :12] = sequence[indices, :12]
    change = grip_sign * .36 * np.minimum(1., t / 3.)
    u[[2, 3], :, 12] = np.clip(sequence[:HORIZON, 12] + change, 0., 1.)
    u[:, 0] = sequence[0]
    return u


def deliver(past, proposals, lag):
    """Delay Cartesian poses while leaving the fingers on their own clock."""
    if not 0 <= lag <= len(past) or lag != int(lag):
        raise ValueError("The arm delay needs sufficient command history.")
    if lag == 0:
        return proposals.copy()
    result = proposals.copy()
    result[..., lag:, :12] = proposals[..., :-lag, :12]
    result[..., :lag, :12] = past[-lag:, :12]
    return result
