"""Leg-level motor layer: the validated tripod CPG with a two-channel drive.

The drive mapping follows FlyGym's ``HybridTurningController`` (amplitude =
|drive| per side, frequency sign = sign of drive) without its sensory
correction rules. The foreleg *probe* overlay is a scripted diagnostic
animation used to make object interactions visible; it is not a model of
any biological behaviour.
"""
from __future__ import annotations

import math

import numpy as np
from flygym.examples.locomotion import PreprogrammedSteps

from experiments.flygym_smoke import make_cpg

TICK_SECONDS = 1e-4
LEGS = ("LF", "LM", "LH", "RF", "RM", "RH")
# Joint offsets (rad) from the neutral pose for a raised, forward-reaching
# foreleg: coxa pitch, coxa roll, coxa yaw, femur, femur roll, tibia, tarsus1.
# Chosen by a measured posture search (tip ~1.4 mm ahead of the thorax,
# ~0.6 mm above the floor; the tap lowers it toward ~0.3 mm).
PROBE_OFFSET = np.array([-0.5, -0.7, 0.0, 0.0, 0.0, -0.6, 0.0])
TAP_OFFSET = np.array([0.15, 0.05, 0.0, 0.18, 0.0, 0.2, 0.0])
TAP_HZ = 4.0
# Software smoothing of the two-channel drive command: each side changes by at
# most this much per second (0 -> 1 in 0.125 s). The CPG and its parameters are
# unchanged; this only ramps the commanded input instead of stepping it.
DRIVE_SLEW_PER_S = 8.0


class Gait:
    """CPG + preprogrammed steps, with smoothly blended foreleg probing."""

    def __init__(self, seed: int):
        self.cpg = make_cpg(TICK_SECONDS, seed)
        self.steps = PreprogrammedSteps()
        self.cpg.random_state.seed(seed)
        self.cpg.reset()
        self.drive = np.zeros(2)
        self.drive_target = np.zeros(2)
        self.probe_level = 0.0     # 0 = gait, 1 = full probe posture (forelegs)
        self.probe_target = 0.0
        self.probe_phase = 0.0
        self._neutral = {leg: self.steps.neutral_pos[leg].ravel() for leg in LEGS}
        self.set_drive(0.0, 0.0, immediate=True)

    def set_drive(self, left: float, right: float, immediate: bool = False):
        """Command a drive; it is reached by a bounded ramp unless ``immediate``."""
        self.drive_target[:] = (float(np.clip(left, -1.0, 1.2)),
                                float(np.clip(right, -1.0, 1.2)))
        if immediate:
            self._apply(*self.drive_target)

    def _apply(self, left: float, right: float):
        self.drive[:] = (left, right)
        self.cpg.intrinsic_amps[:] = np.repeat(np.abs(self.drive), 3)
        freqs = np.full(6, 12.0)
        freqs[:3] *= 1 if left >= 0 else -1
        freqs[3:] *= 1 if right >= 0 else -1
        self.cpg.intrinsic_freqs[:] = freqs

    def set_probe(self, active: bool):
        self.probe_target = 1.0 if active else 0.0

    def action(self):
        """Advance the oscillators by one tick and return the FlyGym action."""
        if self.drive[0] != self.drive_target[0] or self.drive[1] != self.drive_target[1]:
            limit = DRIVE_SLEW_PER_S * TICK_SECONDS
            change = np.clip(self.drive_target - self.drive, -limit, limit)
            self._apply(*(self.drive + change))
        self.cpg.step()
        step = 1.0 / (0.15 / TICK_SECONDS)   # 150 ms posture blend
        if self.probe_level < self.probe_target:
            self.probe_level = min(self.probe_target, self.probe_level + step)
        elif self.probe_level > self.probe_target:
            self.probe_level = max(self.probe_target, self.probe_level - step)
        if self.probe_level > 0:
            self.probe_phase += 2 * math.pi * TAP_HZ * TICK_SECONDS
        joints, adhesion = [], []
        for i, leg in enumerate(LEGS):
            phase = self.cpg.curr_phases[i]
            angles = self.steps.get_joint_angles(leg, phase, self.cpg.curr_magnitudes[i])
            stance = self.cpg.intrinsic_amps[i] == 0 or self.steps.get_adhesion_onoff(leg, phase)
            if leg[1] == "F" and self.probe_level > 0:
                sign = np.array([1, -1, -1, 1, -1, 1, 1]) if leg[0] == "R" else 1
                tap = 0.5 * (1 - math.cos(self.probe_phase + (math.pi if leg[0] == "R" else 0)))
                posture = self._neutral[leg] + sign * (PROBE_OFFSET + tap * TAP_OFFSET)
                angles = (1 - self.probe_level) * angles + self.probe_level * posture
                stance = stance and self.probe_level < 0.5
            joints.append(angles)
            adhesion.append(stance)
        return {"joints": np.concatenate(joints), "adhesion": np.asarray(adhesion, dtype=int)}

    def snapshot(self):
        algo, keys, pos, has_g, g = self.cpg.random_state.get_state()
        return {"phases": self.cpg.curr_phases.tolist(),
                "magnitudes": self.cpg.curr_magnitudes.tolist(),
                "drive": self.drive.tolist(), "drive_target": self.drive_target.tolist(),
                "probe": [self.probe_level, self.probe_target,
                                                        self.probe_phase],
                "rng": [algo, keys.tolist(), pos, has_g, g]}

    def restore(self, snap):
        self.set_drive(*snap["drive"], immediate=True)
        self.drive_target[:] = snap.get("drive_target", snap["drive"])
        self.cpg.curr_phases[:] = snap["phases"]
        self.cpg.curr_magnitudes[:] = snap["magnitudes"]
        self.probe_level, self.probe_target, self.probe_phase = snap["probe"]
        algo, keys, pos, has_g, g = snap["rng"]
        self.cpg.random_state.set_state((algo, np.asarray(keys, dtype=np.uint32), pos, has_g, g))
