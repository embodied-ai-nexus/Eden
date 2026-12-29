"""Carry the shadows the sim casts on background surfaces over to a composited background.

A camera's background composite (:class:`~eden.entities.camera_overlays.BackgroundComposite`) replaces the pixels
of its ``entities`` with another image (for example a static backdrop). The replacement is by segmentation mask, so
the shadows the robot and objects cast onto those surfaces in the sim pass would otherwise be thrown away and the
objects would look like they float above the table.

:func:`background_shadow_factor` recovers those shadows by comparing the shadowed sim pass with a second render of
the same view with shadows turned off (``unshadowed_rgb``, produced by Lux via ``lux.Renderer.shadows = False``).
On the named background surfaces, each pixel's shadowed brightness divided by its unshadowed brightness is the
fraction of light that reached it, exact for any surface, texture, and lighting.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def background_shadow_factor(
    rgb: torch.Tensor,
    segm: torch.Tensor,
    surface_ids: Sequence[int] | torch.Tensor,
    strength: float,
    unshadowed_rgb: torch.Tensor,
) -> torch.Tensor:
    """Per-pixel multiplier that puts the sim's shadows on a replacement background.

    Parameters
    ----------
    rgb : torch.Tensor
        Sim-pass colour, ``(H, W, C)`` or ``(N, H, W, C)`` with ``C >= 3``, any numeric dtype.
    segm : torch.Tensor
        Segmentation ids matching ``rgb``, ``(H, W)`` or ``(N, H, W)``.
    surface_ids : Sequence[int] | torch.Tensor
        Segmentation ids of the background surfaces that receive shadows. A tensor on ``segm``'s
        device is used without a host-to-device copy; it is only cast if its dtype differs from
        ``segm``'s.
    strength : float
        How much a fully shadowed pixel is darkened, in ``[0, 1]``: ``0`` leaves the background
        unchanged, ``1`` turns a pixel that receives no light black.
    unshadowed_rgb : torch.Tensor
        The same view rendered without shadows, shaped like ``rgb``. Each pixel is compared with
        its own unshadowed brightness.

    Returns
    -------
    torch.Tensor
        Float multiplier in ``[1 - strength, 1]`` with shape ``segm.shape + (1,)``, equal to ``1``
        outside the surfaces.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}.")
    if rgb.shape[:-1] != segm.shape:
        raise ValueError(f"rgb {tuple(rgb.shape)} and segm {tuple(segm.shape)} do not cover the same pixels.")
    if unshadowed_rgb.shape != rgb.shape:
        raise ValueError(f"unshadowed_rgb {tuple(unshadowed_rgb.shape)} does not match rgb {tuple(rgb.shape)}.")

    n_envs = 1 if segm.ndim == 2 else segm.shape[0]
    # Channel sums accumulate in float32 directly: `.float()` first would materialise a float copy
    # of the whole (N, H, W, C) frame.
    brightness = rgb[..., :3].sum(dim=-1, dtype=torch.float32).reshape(n_envs, -1)
    lit = unshadowed_rgb[..., :3].sum(dim=-1, dtype=torch.float32).reshape(n_envs, -1)
    segm_flat = segm.reshape(n_envs, -1)
    surface_ids_t = torch.as_tensor(surface_ids, device=segm_flat.device, dtype=segm_flat.dtype)
    on_surface = torch.isin(segm_flat, surface_ids_t)

    # A pixel that is black even without shadows carries no information about light: leave it alone.
    keep = ~(on_surface & (lit > 0))
    # Both are channel sums, so their ratio is the ratio of the channel means.
    light = brightness.div_(lit.clamp_(min=1e-6)).clamp_(max=1.0).masked_fill_(keep, 1.0)

    # 1 - strength * (1 - light), in place.
    return light.mul_(strength).add_(1.0 - strength).reshape(*rgb.shape[:-1], 1)
