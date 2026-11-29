"""Wuji Hand 2 hand2_2 built, covered and skeleton, both sides: wuji-sim's joint dynamics, the frames, the mount
root, and a fist that does not collide with itself.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
import torch
from genesis.utils import geom as gu

from eden.options.robots import (
    DexManipulatorOptions,
    FrankaResearch3,
    WujiHand2_2_L,
    WujiHand2_2_R,
    WujiHand2_2Skeleton_L,
    WujiHand2_2Skeleton_R,
    WujiHand2Beta2WithMount_R,
)
from eden.options.robots.wuji_hand2_2 import _WujiHand2_2
from eden.utils.mesh import get_link_mesh
from tests.options.robots.conftest import build_scene, dofs_in_declared_order, link_pose, links_pos, set_dofs

pytestmark = pytest.mark.requires_genesis

_TIPS = ["thumb_tip", "index_finger_tip", "middle_finger_tip", "ring_finger_tip", "pinky_tip"]
# Entity name -> (options class, joint prefix, is_fixed_base). The ``free_*`` hands keep the presets' default free
# base, which loads ``floating_file``; the others load upstream's MJCF, welded to the world.
_HANDS = {
    "r": (WujiHand2_2_R, "r", True),
    "l": (WujiHand2_2_L, "l", True),
    "skeleton_r": (WujiHand2_2Skeleton_R, "r", True),
    "skeleton_l": (WujiHand2_2Skeleton_L, "l", True),
    "free_r": (WujiHand2_2_R, "r", False),
    "free_skeleton_l": (WujiHand2_2Skeleton_L, "l", False),
}


@pytest.fixture(scope="module")
def _env():
    hands = {
        name: cls(default_root_pos=(0.5 * i, 0.0, 0.3), **({"is_fixed_base": True} if fixed else {}))
        for i, (name, (cls, _, fixed)) in enumerate(_HANDS.items())
    }
    # An arm rig with the hand at its preset defaults, as ``test_g1_wuji`` / ``test_oli_wuji`` weld it to the
    # humanoids. The FR3 flange's +z points out of the arm and the Wuji fingers run along the hand's -z, so the mount
    # turns the hand half a turn about x; at the identity, beta2 and hand2_2 alike fold back into link5 and link6.
    arm_rig = DexManipulatorOptions(
        arm=FrankaResearch3(default_root_pos=(4.0, 0.0, 0.0)),
        ee_link="attachment",
        attach_quat=(0.0, 1.0, 0.0, 0.0),
        hand=WujiHand2_2_R(),
    )
    return build_scene(
        **hands,
        beta2_r=WujiHand2Beta2WithMount_R(is_fixed_base=True, default_root_pos=(3.0, 0.0, 0.3)),
        robot=arm_rig,
    )


def _frames(prefix: str) -> list[str]:
    return [f"{prefix}_wrist", f"{prefix}_wrist_imu_frame"] + [f"{prefix}_{t}" for t in _TIPS]


@pytest.fixture
def env(_env):
    yield _env
    _env.reset()


@pytest.mark.parametrize("name", _HANDS)
def test_every_declared_joint_and_frame_resolves_on_the_mount_root(env, name):
    """The fingertip and IMU frames are sites in upstream's MJCF; Eden's MJCF wraps each in a body Genesis keeps."""
    hand, (cls, prefix, _) = env.entities[name], _HANDS[name]
    declared = cls.model_fields["dofs_name"].default
    assert hand.num_dofs == 20
    assert dofs_in_declared_order(hand, declared) == declared
    assert declared == [n.replace("r_", f"{prefix}_", 1) for n in WujiHand2Beta2WithMount_R().dofs_name]
    assert hand.base_link_name == f"{prefix}_mount"
    kept = _frames(prefix)
    assert set(hand.find_named_links_idx_local(kept, preserve_order=True)[0]) == set(kept)


@pytest.mark.parametrize("name", _HANDS)
def test_is_fixed_base_picks_the_mjcf_so_a_default_hand_floats_like_beta2(env, name):
    """Upstream's MJCF has no free joint: a free hand loads ``floating_file``, whose mount carries one, so a composite
    rig can weld it as it welds ``WujiHand2Beta2WithMount``. The saved ``file`` stays upstream's either way.
    """
    hand, (cls, prefix, fixed) = env.entities[name], _HANDS[name]
    options = cls(**({"is_fixed_base": True} if fixed else {}))
    assert options.file == cls.model_fields["file"].default
    assert options.resolve_runtime_file() == (options.file if fixed else cls.floating_file)
    assert hand.has_immobile_base is fixed
    assert [joint.name for joint in hand.free_joints] == ([] if fixed else [f"{prefix}_floating_base"])
    assert cls().is_fixed_base is False


def test_a_default_hand_welds_to_an_arm_flange_and_stays_on_it(env):
    """The weld removes the floating file's free joint, seats the mount on the flange, and holds it there while the
    hand tracks its own PD targets without touching the arm.
    """
    arm, hand = env.entities["robot"], env.entities["hand"]
    assert (hand.num_dofs, hand.has_immobile_base, hand.free_joints) == (20, True, [])

    def seat():
        flange_pos, flange_quat = link_pose(arm, "attachment")
        mount_pos, mount_quat = link_pose(hand, "r_mount")
        return mount_pos - flange_pos, gu.quat_to_R(flange_quat).T @ gu.quat_to_R(mount_quat)

    offset0, rot0 = seat()
    np.testing.assert_allclose(offset0, 0.0, atol=1e-6)
    flange_pos, flange_quat = link_pose(arm, "attachment")
    tips = (links_pos(hand, [f"r_{t}" for t in _TIPS]) - flange_pos) @ gu.quat_to_R(flange_quat)
    assert tips[:, 2].mean() > 0.1  # out along the flange axis, not back along the arm
    probe = ("r_index_finger_mcp_flex", "r_middle_finger_mcp_flex", "r_thumb_cmc_flex")
    target = hand.get_dofs_pos().clone()
    for name in probe:
        target[:, hand.dofs_name.index(name)] = 0.8
    hand.control_dofs_pos(target)
    try:
        for _ in range(300):
            env.scene.step()
        offset, rot = seat()
        np.testing.assert_allclose(offset, 0.0, atol=1e-4)
        np.testing.assert_allclose(rot, rot0, atol=1e-4)
        assert int(hand.get_contacts(with_entity=arm)["valid_mask"].sum()) == 0
        reached = hand.get_dofs_pos()
        for name in probe:
            assert float(reached[0, hand.dofs_name.index(name)]) == pytest.approx(0.8, abs=0.05)
    finally:
        hand.control_dofs_pos(torch.zeros_like(target))


def test_a_file_of_your_own_loads_as_given():
    """Only the preset's own ``file`` has a floating copy to switch to."""
    assert WujiHand2_2_R(file="my_hand.xml").resolve_runtime_file() == "my_hand.xml"


def test_a_subclass_with_a_file_of_its_own_does_not_inherit_the_floating_copy():
    """``floating_file`` belongs to the ``file`` of the class that sets it, not to a subclass's own asset."""

    class MyHand(WujiHand2_2_R):
        file: str = "my_hand.xml"

    class MyFloatingHand(WujiHand2_2_R):
        file: str = "my_hand.xml"
        floating_file: ClassVar[str] = "my_hand_floating.xml"

    assert MyHand().resolve_runtime_file() == "my_hand.xml"
    assert MyFloatingHand().resolve_runtime_file() == "my_hand_floating.xml"
    assert MyFloatingHand(is_fixed_base=True).resolve_runtime_file() == "my_hand.xml"


def test_a_hand2_2_class_without_a_floating_file_names_it_for_a_free_base():
    class Bare(_WujiHand2_2):
        file: str = "my_hand.xml"

    assert Bare(is_fixed_base=True).resolve_runtime_file() == "my_hand.xml"
    with pytest.raises(TypeError, match=r"Bare sets no `floating_file`.*is_fixed_base=True"):
        Bare().resolve_runtime_file()


@pytest.mark.parametrize("name", ["skeleton_r", "skeleton_l", "r"])
def test_each_link_has_one_visual_surface_though_genesis_renders_its_collision_geom_too(env, name):
    """The MJCF pairs each visual geom with a group-2 collision geom of the same mesh, which Genesis renders as well:
    every bare-hand link with geometry holds two coincident visual geoms, and ``get_link_mesh`` counts the surface
    once. (The covered hand adds visual-only cylinders to some links.)"""
    hand, prefix = env.entities[name], _HANDS[name][1]
    if name.startswith("skeleton"):
        with_geometry = [link for link in hand.links if len(link.vgeoms)]
        assert with_geometry and all(len(link.vgeoms) == 2 for link in with_geometry)
        for link in with_geometry:
            assert get_link_mesh(link, use_visual_mesh=True).area == pytest.approx(link.vgeoms[0].get_trimesh().area)
    beta2_mount = env.entities["beta2_r"].get_link("r_mount")
    assert get_link_mesh(hand.get_link(f"{prefix}_mount"), use_visual_mesh=True).area == pytest.approx(
        get_link_mesh(beta2_mount, use_visual_mesh=True).area, rel=1e-3
    )  # the same plate, rendered once in beta2's URDF


@pytest.mark.parametrize(("covered", "skeleton", "prefix"), [("r", "skeleton_r", "r"), ("l", "skeleton_l", "l")])
def test_the_cover_adds_contact_geometry_and_mass_on_the_same_frames(env, covered, skeleton, prefix):
    """wuji-description v2026.11.26: 21 cover pieces, 95.8 g in all, so 783.6 g against the bare hand's 687.8 g."""
    hands = env.entities[covered], env.entities[skeleton]
    for hand in hands:
        set_dofs(hand, {})
    rel = [links_pos(h, _frames(prefix)) - links_pos(h, _frames(prefix))[:1] for h in hands]
    np.testing.assert_allclose(rel[0], rel[1], atol=1e-6)
    masses = [sum(float(link.get_mass()) for link in h.links) for h in hands]
    np.testing.assert_allclose(masses, [0.7836, 0.6878], atol=1e-6)
    assert [len(h.geoms) for h in hands] == [48, 27]


# wuji-sim v2026.11.23 ``wuji_sim/model_overrides.toml``, in ``dofs_name`` order: ``joint_armature`` and
# ``joint_torque_limit`` ("1.5 A current limit x torque constant", given to 1e-3 N*m).
_WUJI_SIM = {
    "armature": [
        1.457162066834878e-4, 1.3663892981144644e-4, 1.2735528418833324e-4, 8.768902139971928e-5,
        1.1304740105532539e-4, 5.1271605241470905e-5, 4.843782959990254e-5, 7.906192627320932e-5,
        2.0110478286346846e-4, 7.106655434321573e-5, 6.05474605842666e-5, 5.659271669130923e-5,
        1.3938973043403448e-4, 3.544107855351169e-5, 5.233973575843903e-5, 6.0479482928204684e-5,
        9.70625901007757e-5, 3.8260542056944675e-5, 4.664456024117704e-5, 4.74377771614785e-5,
    ],
    "force_limits": [
        0.620, 0.532, 0.332, 0.200, 0.620, 0.251, 0.251, 0.251, 0.620, 0.251, 0.251, 0.251,
        0.620, 0.251, 0.251, 0.251, 0.669, 0.167, 0.167, 0.167,
    ],
}  # fmt: skip
# wuji-sim's pen-spin example (``examples/_shared/pen_spin.py``): MIT kp 3.0 and kd by joint position, through
# 1.91147 A per MIT unit and each joint's torque constant.
_TORQUE_CONSTANT = (
    [0.4136, 0.3545, 0.2216, 0.1329] + [0.4136, 0.1673, 0.1673, 0.1673] * 3 + [0.4461, 0.1115, 0.1115, 0.1115]
)
_JOINT_GAIN = [kt * 1.9114709702965849 for kt in _TORQUE_CONSTANT]
_MIT_KD = [0.075, 0.07, 0.05, 0.05] * 5


@pytest.mark.parametrize("name", _HANDS)
def test_the_solver_runs_wuji_sims_joint_dynamics(env, name):
    """Per-joint armature, wuji-sim's torque limits, zero friction loss and damping, and the pen-spin gains, in place
    of the MJCF's own armature and position-actuator gains.
    """
    hand = env.entities[name]
    lower, upper = hand.get_dofs_force_range()
    expected = {
        "kp": [3.0 * g for g in _JOINT_GAIN],
        "kd": [kd * g for kd, g in zip(_MIT_KD, _JOINT_GAIN)],
        "armature": _WUJI_SIM["armature"],
        "damping": [0.0] * 20,
        "frictionloss": [0.0] * 20,
    }
    for field, got in (
        ("kp", hand.get_dofs_kp()),
        ("kd", hand.get_dofs_kd()),
        ("armature", hand.get_dofs_armature()),
        ("damping", hand.get_dofs_damping()),
        ("frictionloss", hand.get_dofs_frictionloss()),
    ):
        got = got.reshape(-1, hand.num_dofs)[0].cpu().double()
        torch.testing.assert_close(got, torch.tensor(expected[field]).double(), atol=1e-9, rtol=1e-5, msg=field)
    for bound in (upper, -lower):
        got = bound.reshape(-1, hand.num_dofs)[0].cpu().double()
        torch.testing.assert_close(got, 1.5 * torch.tensor(_TORQUE_CONSTANT).double())
        # Within wuji-sim's rounding, except thumb IP: wuji-sim lists 0.200 N*m, and 1.5 A times its 0.1329 N*m/A
        # (the torque constant its pen-spin example also uses) is 0.19935.
        torch.testing.assert_close(got, torch.tensor(_WUJI_SIM["force_limits"]).double(), atol=7e-4, rtol=0)


@pytest.mark.parametrize("name", _HANDS)
def test_up_and_front_load_the_hand_fingers_up_palm_forward(env, name):
    """``up``/``front`` map the model's finger axis (-Z) to world +Z and the palm normal (+/-Y) to world +X."""
    hand, prefix = env.entities[name], _HANDS[name][1]
    frames = [f"{prefix}_wrist"] + [f"{prefix}_{t}" for t in _TIPS]
    set_dofs(hand, {})
    rest = links_pos(hand, frames)
    finger_axis = rest[1:].mean(axis=0) - rest[0]
    assert finger_axis[2] / np.linalg.norm(finger_axis) > 0.9

    set_dofs(
        hand, {f"{prefix}_{f}_{j}": 0.5 for f in ("index_finger", "middle_finger") for j in ("mcp_flex", "pip", "dip")}
    )
    curl = (links_pos(hand, frames)[1:] - rest[1:]).mean(axis=0)
    assert curl[0] / np.linalg.norm(curl) > 0.5


def test_the_fingertips_are_not_where_beta2_puts_them(env):
    """hand2_2 is a new kinematic model: at the zero pose its fingertips sit more than 1 mm off beta2's."""
    frames = ["r_wrist"] + [f"r_{t}" for t in _TIPS]
    for name in ("skeleton_r", "beta2_r"):
        set_dofs(env.entities[name], {})
    new, old = links_pos(env.entities["skeleton_r"], frames), links_pos(env.entities["beta2_r"], frames)
    offsets = np.linalg.norm((new[1:] - new[0]) - (old[1:] - old[0]), axis=1)
    assert offsets.max() > 1e-3


# wuji-sim v2026.11.23 ``wuji_sim/scene.py`` ``_FIST``, whose straight path from the open hand upstream keeps free of
# self-contact.
_FIST = {
    "thumb_cmc_flex": 0.625, "thumb_cmc_abd": -1.0, "thumb_mcp": 1.085, "thumb_ip": 1.085,
    "index_finger_mcp_flex": 1.3, "index_finger_mcp_abd": -0.15, "index_finger_pip": 1.9, "index_finger_dip": 1.1,
    "middle_finger_mcp_flex": 1.3, "middle_finger_mcp_abd": 0.0, "middle_finger_pip": 1.9, "middle_finger_dip": 1.1,
    "ring_finger_mcp_flex": 1.3, "ring_finger_mcp_abd": 0.075, "ring_finger_pip": 1.9, "ring_finger_dip": 1.1,
    "pinky_mcp_flex": 1.3, "pinky_mcp_abd": 0.15, "pinky_pip": 1.9, "pinky_dip": 1.1,
}  # fmt: skip


@pytest.mark.parametrize("name", _HANDS)
def test_closing_into_wuji_sims_fist_brings_no_pair_the_mjcf_keeps_into_contact(env, name):
    """The MJCF's contact excludes reach Genesis: loaded from the URDF, which cannot carry them, the covered hand
    touches itself within the first fifth of the way, and the bare hand near the fist.

    Only the pairs the MJCF keeps can collide. On the covered hand that leaves out most cover-piece and sensor-pad
    pairs, so this shows the excludes are honoured, not that the cover never meets the fingers.
    """
    hand, prefix = env.entities[name], _HANDS[name][1]
    for alpha in np.linspace(0.0, 1.0, 11):
        set_dofs(hand, {f"{prefix}_{joint}": alpha * q for joint, q in _FIST.items()})
        assert len(hand.detect_collision()) == 0, f"self-contact at {alpha:.1f} of the way to the fist"
