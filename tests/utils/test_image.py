"""Tests for ``eden.utils.image``: the uint8 layout helpers and the openpi-client ``resize_with_pad`` port."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eden.utils.image import resize_uint8, resize_with_pad, to_chw_uint8, to_uint8_hwc


def _rand_uint8(h, w, c=3, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, c), dtype=np.uint8)


def test_to_uint8_hwc_drops_single_batch_axis_and_alpha():
    rgba = torch.from_numpy(_rand_uint8(4, 6, 4)).unsqueeze(0)
    out = to_uint8_hwc(rgba)
    assert out.shape == (4, 6, 3)
    np.testing.assert_array_equal(out, rgba[0, ..., :3].numpy())


def test_to_uint8_hwc_rejects_float_and_batched_inputs():
    with pytest.raises(TypeError, match="uint8"):
        to_uint8_hwc(torch.zeros(1, 4, 4, 3))
    with pytest.raises(ValueError, match="leading axis 1"):
        to_uint8_hwc(torch.zeros(2, 4, 4, 3, dtype=torch.uint8))
    with pytest.raises(ValueError, match="channels"):
        to_uint8_hwc(torch.zeros(4, 4, 2, dtype=torch.uint8))


def test_to_chw_uint8_is_contiguous_transpose():
    hwc = _rand_uint8(3, 5)
    chw = to_chw_uint8(hwc)
    assert chw.shape == (3, 3, 5) and chw.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(chw, hwc.transpose(2, 0, 1))


@pytest.mark.parametrize(("h", "w", "th", "tw"), [(12, 16, 8, 8), (16, 12, 8, 8), (10, 10, 12, 20), (8, 8, 8, 8)])
def test_resize_with_pad_matches_openpi_client(h, w, th, tw):
    """The inline port must be bit-exact with ``openpi_client.image_tools.resize_with_pad``."""
    image_tools = pytest.importorskip("openpi_client.image_tools")
    img = _rand_uint8(h, w)
    np.testing.assert_array_equal(resize_with_pad(img, th, tw), image_tools.resize_with_pad(img, th, tw))
    batched = np.stack([img, _rand_uint8(h, w, seed=1)])
    np.testing.assert_array_equal(resize_with_pad(batched, th, tw), image_tools.resize_with_pad(batched, th, tw))


def test_resize_with_pad_letterboxes_without_distortion():
    img = np.full((10, 20, 3), 255, dtype=np.uint8)
    out = resize_with_pad(img, 20, 20)
    assert out.shape == (20, 20, 3)
    # 10x20 -> 10x20 content centred vertically in a 20x20 zero canvas.
    assert out[:5].max() == 0 and out[15:].max() == 0 and out[5:15].min() == 255


def test_resize_uint8_resizes_without_cv2_and_preserves_matching_size():
    img = _rand_uint8(12, 16)
    same = resize_uint8(img, (12, 16))
    np.testing.assert_array_equal(same, img)

    resized = resize_uint8(img, (6, 8))
    assert resized.shape == (6, 8, 3) and resized.dtype == np.uint8
    assert resized.flags.writeable and resized.flags.c_contiguous
    resized[0, 0, 0] = 42  # writable in-place

    # Non-contiguous / flipped slice, single-channel (H, W, 1), and 2D (H, W) inputs all work cleanly.
    flipped = img[:, ::-1]
    assert not flipped.flags.c_contiguous
    resized_flipped = resize_uint8(flipped, (6, 8))
    assert resized_flipped.shape == (6, 8, 3) and resized_flipped.flags.writeable
    np.testing.assert_array_equal(resized_flipped, resize_uint8(np.ascontiguousarray(flipped), (6, 8)))

    gray3 = _rand_uint8(12, 16, c=1)
    resized_gray3 = resize_uint8(gray3, (6, 8))
    assert resized_gray3.shape == (6, 8, 1) and resized_gray3.dtype == np.uint8 and resized_gray3.flags.writeable

    gray2 = gray3[:, :, 0]
    resized_gray2 = resize_uint8(gray2, (6, 8))
    assert resized_gray2.shape == (6, 8) and resized_gray2.dtype == np.uint8 and resized_gray2.flags.writeable
    np.testing.assert_array_equal(resized_gray2, resized_gray3[:, :, 0])

    # Constant and float inputs resample accurately in float32 before rounding to uint8.
    const = np.full((10, 12, 3), 137, dtype=np.uint8)
    np.testing.assert_array_equal(resize_uint8(const, (5, 6)), np.full((5, 6, 3), 137, dtype=np.uint8))

    # Un-prefiltered 2x2 bilinear in float32 before rounding: [0.8, 100.8, 100.8, 200.8] averages to [50.8, 150.8]
    # -> rounds to [51, 151] (truncating to uint8 first would have given [50, 150]).
    ramp = np.array([[0.8, 100.8, 100.8, 200.8]] * 2, dtype=np.float32)[:, :, None]
    down = resize_uint8(ramp, (1, 2))
    np.testing.assert_array_equal(down, np.array([[[51], [151]]], dtype=np.uint8))

    # Same-size float inputs round, clamp to [0, 255], and return writable C-contiguous uint8 even for Fortran /
    # transposed non-contiguous arrays; signed/unsigned integer inputs clamp identically on both paths.
    out_of_range = np.array([[-5.0, 100.8, 300.0]], dtype=np.float32)[:, :, None]
    same_float = resize_uint8(out_of_range, (1, 3))
    np.testing.assert_array_equal(same_float, np.array([[[0], [101], [255]]], dtype=np.uint8))
    assert same_float.flags.c_contiguous and same_float.flags.writeable
    np.testing.assert_array_equal(resize_uint8(out_of_range, (2, 3))[0], np.array([[0], [101], [255]], dtype=np.uint8))

    transposed_f = np.asfortranarray(np.full((6, 4, 3), 12.6, dtype=np.float32)).transpose(1, 0, 2)
    assert not transposed_f.flags.c_contiguous
    same_t = resize_uint8(transposed_f, (4, 6))
    assert same_t.shape == (4, 6, 3) and same_t.flags.c_contiguous and same_t.flags.writeable
    assert (same_t == 13).all()

    signed_int = np.array([[-10, 120, 400]], dtype=np.int16)[:, :, None]
    np.testing.assert_array_equal(resize_uint8(signed_int, (1, 3)), np.array([[[0], [120], [255]]], dtype=np.uint8))
    np.testing.assert_array_equal(resize_uint8(signed_int, (2, 3))[0], np.array([[0], [120], [255]], dtype=np.uint8))

    u16 = np.array([[0, 200, 1000]], dtype=np.uint16)[:, :, None]
    np.testing.assert_array_equal(resize_uint8(u16, (1, 3)), np.array([[[0], [200], [255]]], dtype=np.uint8))
    np.testing.assert_array_equal(resize_uint8(u16, (2, 3))[0], np.array([[0], [200], [255]], dtype=np.uint8))

    readonly = img.copy()
    readonly.flags.writeable = False
    assert resize_uint8(readonly, (12, 16)) is readonly
    resized_ro = resize_uint8(readonly, (6, 8))
    assert resized_ro.flags.writeable and resized_ro.flags.c_contiguous

    readonly_f32 = np.full((4, 6, 3), 12.6, dtype=np.float32)
    readonly_f32.flags.writeable = False
    same_ro_f32 = resize_uint8(readonly_f32, (4, 6))
    assert same_ro_f32.flags.writeable and same_ro_f32.flags.c_contiguous and (same_ro_f32 == 13).all()

    huge_f64 = np.full((4, 6, 3), 1e300, dtype=np.float64)
    assert (resize_uint8(huge_f64, (4, 6)) == 255).all()
    assert (resize_uint8(huge_f64, (2, 3)) == 255).all()

    # Non-finite float inputs (NaN / inf) fail fast on both same-size and resize paths.
    for bad in (np.nan, np.inf, -np.inf):
        bad_arr = np.full((4, 4, 3), bad, dtype=np.float32)
        with pytest.raises(ValueError, match="non-finite"):
            resize_uint8(bad_arr, (4, 4))
        with pytest.raises(ValueError, match="non-finite"):
            resize_uint8(bad_arr, (2, 2))

    # Invalid ndim (1D or 4D, including when 4D leading shape[:2] matches image_size) raises ValueError.
    with pytest.raises(ValueError, match="2D .* or 3D"):
        resize_uint8(np.zeros((6,), dtype=np.uint8), (6, 8))
    with pytest.raises(ValueError, match="2D .* or 3D"):
        resize_uint8(np.zeros((6, 8, 3, 1), dtype=np.uint8), (6, 8))
