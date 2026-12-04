"""Sharpa Wave, both sides on both assets, built: which URDF each preset loads, Sharpa's position-mode joint
dynamics, the firmware's soft limits over the URDF's stops, and the firmware's coupled abduction ranges through
``PosLimitClip``.

The expected values are Sharpa's own numbers in Sharpa's units (``sharpa-urdf-usd-xml`` ``wave_01``: the USD's
per-degree drive gains, the MJCF's friction loss and damping, the firmware limits in degrees), so a unit slip in the
preset shows here.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import ClassVar

import pytest
import torch

from eden.managers.modifiers.actions import PosLimitClip
from eden.managers.modifiers.base import ACTION_MODIFIER_REGISTRY
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import GroupedEntityOptions
from eden.options.robots import SharpaHA4_L, SharpaHA4_R, SharpaWave01_L, SharpaWave01_R
from eden.utils.configs import EdenConfig
from tests.options.robots.conftest import build_scene, set_dofs
from tests.support.envs import build_env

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
_HANDS = {"right": SharpaWave01_R, "left": SharpaWave01_L}
# The HA4 presets carry the same joint dynamics and limits on the older asset.
_HA4 = {f"ha4_{side}": cls for side, cls in (("right", SharpaHA4_R), ("left", SharpaHA4_L))}
# Entity -> the sum of its URDF's link masses (kg), which tells the two assets apart.
_URDF_MASS = {"right": 1.243265, "left": 1.245265, "ha4_right": 1.299695, "ha4_left": 1.299695}


def _joint_class(dof: str, table: dict) -> str:
    """The most specific key of ``table`` the joint name (side prefix stripped) ends with."""
    joint = dof.split("_", 1)[1]
    return next(key for key in sorted(table, key=len, reverse=True) if joint.endswith(key))


@pytest.fixture(scope="module")
def _env():
    return build_scene(
        **{
            name: cls(is_fixed_base=True, default_root_pos=(0.4 * i, 0.0, 0.3))
            for i, (name, cls) in enumerate({**_HANDS, **_HA4}.items())
        }
    )


@pytest.fixture
def env(_env):
    yield _env
    _env.reset()


@pytest.mark.parametrize("name", _URDF_MASS)
def test_each_preset_loads_its_own_urdf(env, name):
    """SharpaWave01 loads Sharpa's ``wave_01`` model, the SE hand's; SharpaHA4 the older HA4 model (57 g heavier)."""
    hand = env.entities[name]
    assert sum(link.get_mass() for link in hand.links) == pytest.approx(_URDF_MASS[name], abs=1e-4)
    assert hand.num_dofs == 22


@pytest.mark.parametrize("name", [*_HANDS, *_HA4])
def test_the_solver_runs_sharpas_position_mode_joint_dynamics(env, name):
    hand = env.entities[name]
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


@pytest.mark.parametrize("name", [*_HANDS, *_HA4])
def test_the_firmware_soft_limits_narrow_edens_view_but_not_the_joint_stops(env, name):
    hand = env.entities[name]
    soft = hand.get_soft_dofs_pos_limits()[0].cpu().double()
    hard = torch.stack(hand.get_dofs_limit(), dim=-1).reshape(-1, hand.num_dofs, 2)[0].cpu().double()
    for column, dof in enumerate(hand.dofs_name):
        (soft_deg, hard_deg) = _LIMITS_DEG[_joint_class(dof, _LIMITS_DEG)]
        assert soft[column].tolist() == pytest.approx([v * DEG for v in soft_deg], abs=1e-5), dof
        assert hard[column].tolist() == pytest.approx([v * DEG for v in hard_deg], abs=1e-3), dof


@pytest.mark.parametrize("side", _HANDS)
def test_each_abduction_joint_is_coupled_to_its_own_flexion_joint(side):
    coupled = _HANDS[side].coupled_dofs_pos_limits
    assert {joint: table.partner for joint, table in coupled.items()} == {
        f"{side}_thumb_CMC_AA": f"{side}_thumb_CMC_FE",
        f"{side}_thumb_MCP_AA": f"{side}_thumb_MCP_FE",
        **{f"{side}_{finger}_MCP_AA": f"{side}_{finger}_MCP_FE" for finger in ("index", "middle", "ring", "pinky")},
    }
    assert all(len(table.lower) == 180 for table in coupled.values())


def _clip(env, name, dofs_name=None, **options):
    """A ``PosLimitClip`` built the way a controller over ``dofs_name`` (every DOF by default) builds it."""
    hand = env.entities[name]
    options = PosLimitClip.configure(**options)
    clip = ACTION_MODIFIER_REGISTRY.get(options.name)(env, options)
    dofs_idx_local = hand.dofs_idx_local if dofs_name is None else hand.find_named_dofs(dofs_name).dofs_idx_local
    clip.build(num_envs=env.num_envs, device=str(env.device), entity=hand, dofs_idx_local=dofs_idx_local)
    return hand, clip


def _firmware_clip(env, side):
    """``PosLimitClip()`` with its defaults over every DOF: the preset's soft limits and coupled ranges."""
    return _clip(env, side)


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
    coupled = {hand.dofs_name.index(joint) for joint in _HANDS[side].coupled_dofs_pos_limits}
    for column, dof in enumerate(hand.dofs_name):
        if column not in coupled:
            assert out[0, column].item() == pytest.approx(soft[column].item(), abs=1e-6), dof
        else:
            assert out[0, column].item() <= soft[column].item() + 1e-6, dof


@pytest.mark.parametrize("name", _HA4)
def test_the_ha4_presets_carry_the_same_coupled_ranges(name):
    side = name.removeprefix("ha4_")
    assert _HA4[name].coupled_dofs_pos_limits == _HANDS[side].coupled_dofs_pos_limits


def test_a_term_over_some_joints_takes_only_their_coupled_ranges(env):
    """A term driving the index finger alone clips its abduction; the other fingers' tables are other terms'."""
    index = ["right_index_MCP_FE", "right_index_MCP_AA", "right_index_PIP", "right_index_DIP"]
    hand, clip = _clip(env, "right", dofs_name=index)
    set_dofs(hand, {"right_index_MCP_FE": 0.0})
    out = clip.modify_processed_action(torch.full((1, 4), 0.3, device=env.device))
    # Straight finger: the table's +0.1204 rad, under the soft limit's 18 deg.
    assert out[0, 1].item() == pytest.approx(0.1204, abs=1e-4)


def test_coupled_empty_applies_the_soft_limits_alone(env):
    hand, clip = _clip(env, "right", coupled={})
    set_dofs(hand, {"right_index_MCP_FE": 0.0})
    aa = hand.dofs_name.index("right_index_MCP_AA")
    out = clip.modify_processed_action(torch.full((1, hand.num_dofs), 0.3, device=env.device))
    assert out[0, aa].item() == pytest.approx(0.3, abs=1e-6)  # inside the soft limit's 18 deg (0.314 rad)


class _UncoupledHA4_R(SharpaHA4_R):
    """An HA4 right hand that declares no coupled ranges: a variant the group cannot clip alike."""

    coupled_dofs_pos_limits: ClassVar = MappingProxyType({})


def test_a_heterogeneous_hand_takes_its_variants_shared_coupled_ranges_and_refuses_differing_ones():
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=2),
            scene_options=SceneOptions(
                same=GroupedEntityOptions(
                    grouped_entities=[SharpaWave01_R(), SharpaHA4_R()], is_fixed_base=True, default_root_pos=(0, 0, 0.3)
                ),
                mixed=GroupedEntityOptions(
                    grouped_entities=[SharpaWave01_R(), _UncoupledHA4_R()],
                    is_fixed_base=True,
                    default_root_pos=(0.5, 0, 0.3),
                ),
            ),
        )
    )
    assert env.entities["same"].coupled_dofs_pos_limits == SharpaWave01_R.coupled_dofs_pos_limits
    with pytest.raises(ValueError, match=r"Entity 'mixed': its variants declare different coupled_dofs_pos_limits"):
        env.entities["mixed"].coupled_dofs_pos_limits
