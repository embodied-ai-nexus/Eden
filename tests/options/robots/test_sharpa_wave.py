"""Sharpa Wave, both sides, built: Sharpa's position-mode joint dynamics, the firmware's soft limits over the URDF's
stops, and the firmware's coupled abduction ranges through ``PosLimitClip``.

The expected values are Sharpa's own numbers in Sharpa's units (``sharpa-urdf-usd-xml`` ``wave_01``: the USD's
per-degree drive gains, the MJCF's friction loss and damping, the firmware limits in degrees), so a unit slip in the
preset shows here.
"""

from __future__ import annotations

import math

import pytest
import torch

from eden.managers.modifiers.actions import PosLimitClip
from eden.managers.modifiers.base import ACTION_MODIFIER_REGISTRY
from eden.options.robots import SharpaWave_L, SharpaWave_R
from tests.options.robots.conftest import build_scene, set_dofs

pytestmark = pytest.mark.requires_genesis

DEG = math.pi / 180.0

# Joint class -> (USD kp per deg, USD kd per deg, armature, MJCF frictionloss, MJCF damping, URDF effort).
_CLASSES = {
    "thumb_CMC_FE": (0.12138, 0.004206, 0.0032, 0.132, 4.2e-5, 3.3),
    "thumb_CMC_AA": (0.2304, 0.0078826, 0.0032, 0.132, 4.2e-5, 3.3),
    "MCP_FE": (0.083078, 0.003194, 0.00265, 0.07456, 2.38e-5, 1.864),
    "thumb_MCP_FE": (0.083078, 0.003194, 0.00265, 0.07456, 2.38e-5, 1.864),
    "MCP_AA": (0.11557, 0.00363, 0.00265, 0.07456, 2.38e-5, 1.864),
    "PIP": (0.01584, 0.000698, 0.00061, 0.01276, 4.06e-6, 0.638),
    "thumb_IP": (0.01584, 0.000698, 0.00061, 0.01276, 4.06e-6, 0.638),
    "DIP": (0.01578, 0.00055, 0.00042, 0.00378738, 1.21e-6, 0.189369),
    "pinky_CMC": (0.02409, 0.000685, 0.00012, 0.012, 4.2e-5, 0.5285),
}
# Joint class -> (firmware soft limits, URDF limits), in degrees.
_LIMITS_DEG = {
    "thumb_CMC_FE": ((-5, 105), (-10, 110)),
    "thumb_CMC_AA": ((-18, 18), (-20, 20)),
    "thumb_MCP_FE": ((-25, 75), (-30, 80)),
    "MCP_AA": ((-18, 18), (-20, 20)),
    "thumb_IP": ((0, 95), (0, 100)),
    "MCP_FE": ((-10, 84), (-10, 90)),
    "PIP": ((0, 95), (0, 100)),
    "DIP": ((0, 75), (0, 80)),
    "pinky_CMC": ((0, 15), (0, 15)),
}
_HANDS = {"right": SharpaWave_R, "left": SharpaWave_L}


def _joint_class(dof: str, table: dict) -> str:
    """The most specific key of ``table`` the joint name (side prefix stripped) ends with."""
    joint = dof.split("_", 1)[1]
    return next(key for key in sorted(table, key=len, reverse=True) if joint.endswith(key))


@pytest.fixture(scope="module")
def _env():
    return build_scene(
        **{
            side: cls(is_fixed_base=True, default_root_pos=(0.4 * i, 0.0, 0.3))
            for i, (side, cls) in enumerate(_HANDS.items())
        }
    )


@pytest.fixture
def env(_env):
    yield _env
    _env.reset()


@pytest.mark.parametrize("side", _HANDS)
def test_the_solver_runs_sharpas_position_mode_joint_dynamics(env, side):
    hand = env.entities[side]
    lower, upper = hand.get_dofs_force_range()
    got = {
        "kp": hand.get_dofs_kp(),
        "kd": hand.get_dofs_kd(),
        "armature": hand.get_dofs_armature(),
        "frictionloss": hand.get_dofs_frictionloss(),
        "damping": hand.get_dofs_damping(),
        "force": upper,
        "-force": -lower,
    }
    got = {field: value.reshape(-1, hand.num_dofs)[0].cpu().double() for field, value in got.items()}
    for column, dof in enumerate(hand.dofs_name):
        kp_deg, kd_deg, armature, frictionloss, damping, effort = _CLASSES[_joint_class(dof, _CLASSES)]
        # The USD's gains are per degree; the solver's are per radian.
        expected = {
            "kp": kp_deg / DEG,
            "kd": kd_deg / DEG,
            "armature": armature,
            "frictionloss": frictionloss,
            "damping": damping,
            "force": effort,
            "-force": effort,
        }
        for field, value in expected.items():
            assert got[field][column].item() == pytest.approx(value, rel=1e-3), f"{dof} {field}"


@pytest.mark.parametrize("side", _HANDS)
def test_the_firmware_soft_limits_narrow_edens_view_but_not_the_joint_stops(env, side):
    hand = env.entities[side]
    soft = hand.get_soft_dofs_pos_limits()[0].cpu().double()
    hard = torch.stack(hand.get_dofs_limit(), dim=-1).reshape(-1, hand.num_dofs, 2)[0].cpu().double()
    for column, dof in enumerate(hand.dofs_name):
        (soft_deg, hard_deg) = _LIMITS_DEG[_joint_class(dof, _LIMITS_DEG)]
        assert soft[column].tolist() == pytest.approx([v * DEG for v in soft_deg], abs=1e-5), dof
        assert hard[column].tolist() == pytest.approx([v * DEG for v in hard_deg], abs=1e-3), dof


@pytest.mark.parametrize("side", _HANDS)
def test_each_abduction_joint_is_coupled_to_its_own_flexion_joint(side):
    coupled = _HANDS[side].firmware_coupled_pos_limits()
    assert {joint: table.partner for joint, table in coupled.items()} == {
        f"{side}_thumb_CMC_AA": f"{side}_thumb_CMC_FE",
        f"{side}_thumb_MCP_AA": f"{side}_thumb_MCP_FE",
        **{f"{side}_{finger}_MCP_AA": f"{side}_{finger}_MCP_FE" for finger in ("index", "middle", "ring", "pinky")},
    }
    assert all(len(table.lower) == 180 for table in coupled.values())


def _firmware_clip(env, side):
    """A ``PosLimitClip`` with the firmware tables, built on every DOF the way a controller over the hand builds it."""
    hand = env.entities[side]
    options = PosLimitClip.configure(coupled=_HANDS[side].firmware_coupled_pos_limits())
    clip = ACTION_MODIFIER_REGISTRY.get(options.name)(env, options)
    clip.build(num_envs=env.num_envs, device=str(env.device), entity=hand, dofs_idx_local=hand.dofs_idx_local)
    return hand, clip


@pytest.mark.parametrize("side", _HANDS)
@pytest.mark.parametrize(
    ("fe_deg", "aa_target", "aa_clipped"),
    [
        # Straight finger: the firmware's table allows +0.1204 rad (6.9 deg) of index abduction.
        (0.0, 0.3, 0.1204),
        # Halfway between the 60 and 61 deg entries, 0.267 and 0.2716 rad.
        (60.5, 0.3, 0.2693),
        # Below the table's lower bound (-0.3142 rad) the soft limit, -18 deg, is the tighter of the two.
        (0.0, -0.4, -18 * DEG),
        # Inside both ranges the target passes untouched.
        (0.0, 0.05, 0.05),
    ],
)
def test_index_abduction_is_clipped_to_the_range_at_the_measured_flexion(env, side, fe_deg, aa_target, aa_clipped):
    hand, clip = _firmware_clip(env, side)
    set_dofs(hand, {f"{side}_index_MCP_FE": fe_deg * DEG})
    target = torch.zeros(1, hand.num_dofs, device=env.device)
    aa = hand.dofs_name.index(f"{side}_index_MCP_AA")
    target[0, aa] = aa_target
    out = clip.modify_processed_action(target)
    assert out[0, aa].item() == pytest.approx(aa_clipped, abs=1e-4)
    # The other joints sit at 0, inside every range: untouched.
    assert torch.count_nonzero(torch.cat([out[0, :aa], out[0, aa + 1 :]])) == 0


@pytest.mark.parametrize("side", _HANDS)
def test_every_joint_is_clipped_to_its_firmware_soft_limit(env, side):
    hand, clip = _firmware_clip(env, side)
    set_dofs(hand, {})
    out = clip.modify_processed_action(torch.full((1, hand.num_dofs), 3.0, device=env.device))
    soft = hand.get_soft_dofs_pos_limits()[0, :, 1]
    coupled = {hand.dofs_name.index(joint) for joint in _HANDS[side].firmware_coupled_pos_limits()}
    for column, dof in enumerate(hand.dofs_name):
        if column not in coupled:
            assert out[0, column].item() == pytest.approx(soft[column].item(), abs=1e-6), dof
        else:
            assert out[0, column].item() <= soft[column].item() + 1e-6, dof
