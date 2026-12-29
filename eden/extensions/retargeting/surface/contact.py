"""Contact generation and batched capsule rows for the surface solver."""

from __future__ import annotations

import torch

from eden.extensions.retargeting.otretarget.capsules import build_link_capsules
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.temporal import contact_mask, stick_intervals
from eden.utils.geom import quat_to_R, segment_closest_points, skew


class SelfCollision:
    def __init__(self, rig, kin, local, links, rest, exclude):
        capsules = build_link_capsules(
            dict(zip(links, local)),
            kin.link_parent,
            [rest],
            radius_quantile=0.72,
            link_names=kin.link_names,
            exclude=list(exclude),
            link_body=kin.link_rigid_root,
            excluded_pairs=kin.link_contact_exclusions,
        )
        lookup = {int(l): i for i, l in enumerate(links)}
        self.columns = rig.index([lookup[int(l)] for l in capsules.link])
        self.pairs = rig.index(capsules.pairs)
        self.a = rig.tensor(capsules.a)
        self.b = rig.tensor(capsules.b)
        self.radius = rig.tensor(capsules.radius)

    def rows(self, geometry, center, *, limit=24, project=False):
        c, R, jv, jw = geometry
        i, j = self.pairs.T
        a = c[:, self.columns] + mv(R[:, self.columns], self.a - center[self.columns])
        b = c[:, self.columns] + mv(R[:, self.columns], self.b - center[self.columns])
        fused = c.is_cuda and c.dtype == torch.float32
        if fused:
            from eden.extensions.retargeting.surface._cuda import capsule_gaps

            gap = capsule_gaps(a, b, self.pairs, self.radius)
        else:
            x, y = segment_closest_points(a[:, i], b[:, i], a[:, j], b[:, j])
            gap = (x - y).norm(dim=-1) - self.radius[i] - self.radius[j]
        # Bound the dense Jacobian cost. Expose overflow for independent verification.
        count = min(limit, len(i))
        d, idx = gap.topk(count, dim=1, largest=False)
        ii, jj = self.columns[i[idx]], self.columns[j[idx]]
        batch = torch.arange(len(c), device=c.device)[:, None]
        if fused:
            li, lj = i[idx], j[idx]
            xp, yp = segment_closest_points(a[batch, li], b[batch, li], a[batch, lj], b[batch, lj])
            d = (xp - yp).norm(dim=-1) - self.radius[li] - self.radius[lj]
        else:
            xp = x.gather(1, idx[..., None].expand(-1, -1, 3))
            yp = y.gather(1, idx[..., None].expand(-1, -1, 3))
        n = torch.nn.functional.normalize(xp - yp, dim=-1)

        def jac(link, p):
            return jv[batch, link] - skew(p - c[batch, link]) @ jw[batch, link]

        if project and fused:
            from eden.extensions.retargeting.surface._cuda import pair_rows

            J = pair_rows(jv, jw, c, xp, yp, ii, jj, n)
        else:
            J = (n.unsqueeze(-2) @ (jac(ii, xp) - jac(jj, yp))).squeeze(-2)
        return J, d.clamp_max(0), (d < 0.001).to(d) * 12, (gap < 0).sum(-1) > count


def stance(mapping, goal, raw, valid, fps, floor=0.0, weight=18.0):
    """Select three sole samples per foot, lock their horizontal targets during stance."""
    from eden.extensions.retargeting.surface.solver import Anchors

    rig = mapping.rig
    samples = []
    for side in ("left", "right"):
        name = f"{side}_ankle_roll_link"
        if name not in mapping.link_names:
            continue
        i = mapping.link_names.index(name)
        xyz = mapping.rest_world[i]
        sole = xyz[:, 2] < xyz[:, 2].min() + 0.025
        for axis, sign in [(0, -1), (0, 1), (1, 1)]:
            score = sign * xyz[:, axis] - 3 * (xyz[:, 2] - xyz[:, 2].min())
            samples.append(i * mapping.solver.k + int(score.masked_fill(~sole, -torch.inf).argmax()))
    if not samples:
        return None
    idx = rig.index(samples)
    y = goal.points.flatten(2, 3).index_select(2, idx)
    src = raw.flatten(2, 3).index_select(2, idx)
    foot = src.reshape(*valid.shape, -1, 3, 3)
    center = foot.mean(-2)
    speed = torch.nn.functional.pad(center.diff(dim=1).norm(dim=-1) * fps, (0, 0, 1, 0))
    h = foot[..., 2].amin(-1) - floor
    enter = ((h < 0.065) & (speed < 0.23)).repeat_interleave(3, dim=-1)
    stay = ((h < 0.09) & (speed < 0.40)).repeat_interleave(3, dim=-1)
    on = contact_mask(enter, stay, valid)
    # Center each stance interval to avoid bias towards the landing position.
    start = on & ~torch.nn.functional.pad(on[:, :-1], (0, 0, 1, 0))
    # Deterministic prefix sums avoid atomic reductions into the same stance.
    t = torch.arange(y.shape[1], device=y.device)[None, :, None]
    begin = torch.where(start, t, 0).cummax(1).values
    end = torch.where(on, y.shape[1], t).flip(1).cummin(1).values.flip(1)
    prefix = torch.nn.functional.pad(y.cumsum(1), (0, 0, 0, 0, 1, 0))
    total = prefix.gather(1, end[..., None].expand_as(y)) - prefix.gather(1, begin[..., None].expand_as(y))
    locked = total / (end - begin).clamp_min(1)[..., None]
    rest = mapping.rest_world.flatten(0, 1)[idx, 2].reshape(-1, 3)
    lowest = mapping.sole_height[idx.reshape(-1, 3)[:, 0] // mapping.solver.k, None]
    locked[..., 2] = floor + (rest - lowest).flatten() + 0.002
    return Anchors(idx, locked, weight * on.to(y))


def grasp(mapping, raw, poses, field, valid, *, fixed=False, weight=5.0, prior=6.0, budget=None, reduce=False):
    """One persistent witness per material sample with confidence normalized per link."""
    from eden.extensions.retargeting.surface.solver import Anchors, ObjectTrack

    rig = mapping.rig
    ids = [i for i, n in enumerate(mapping.link_names) if n.startswith(("l_", "r_")) and ("mount" not in n)]
    if not ids:
        ids = list(range(len(mapping.link_names)))
    k = mapping.solver.k
    index = (rig.index(ids)[:, None] * k + torch.arange(k, device=raw.device)).flatten()
    x = raw.flatten(2, 3).index_select(2, index)
    local = (x - poses[:, :, None, :3]) @ quat_to_R(poses[..., 3:])
    d, normal = field.query(local)
    witness = local - normal * torch.where(d.isfinite(), d, 0.0)[..., None]
    locked, active = stick_intervals(
        witness, (d < 0.014) & (d > -0.045), (d < 0.024) & (d > -0.06), max_slide=0.018, valid=valid
    )
    confidence = active.to(raw) * ((0.025 - d.clamp_min(0)) / 0.015).clamp(0, 1)
    w = confidence.reshape(*valid.shape, len(ids), k)
    w = w / w.sum(-1, keepdim=True).clamp_min(1)
    if budget is not None:
        from eden.extensions.retargeting.surface.constraints import normalize

        mass = w.sum(-1)
        target = normalize(mass, (budget[0][ids], budget[1][ids]), initial=True)
        w = w * (target / mass.clamp_min(1e-8))[..., None]
    if reduce:
        mass = w.sum(-1)
        coeff = w / mass[..., None].clamp_min(1e-8)
        idx = rig.index(ids)
        offsets = (coeff[..., None, :] @ mapping.solver.dx[idx]).squeeze(-2)
        target = (coeff[..., None, :] @ locked.view(*w.shape, 3)).squeeze(-2)
        anchors = Anchors(idx * k, target, weight * mass, offsets=offsets)
        return ObjectTrack(poses, anchors, fixed=fixed, prior=prior, field=field)
    w = w.flatten(2)
    keep = (w > 0).any(dim=(0, 1)).nonzero().flatten()
    anchors = Anchors(index[keep], locked.index_select(2, keep), weight * w.index_select(2, keep))
    return ObjectTrack(poses, anchors, fixed=fixed, prior=prior, field=field)


def opposition(mapping, raw, valid, weight=2.0, *, compact=False):
    """Preserve thumb-to-finger separation using a fixed opposing pair per clip and finger.

    Score each material pair by its closest demonstrated approach. Keep the winner
    over the entire clip to avoid switching witnesses mid-pinch.
    """
    from eden.extensions.retargeting.surface.solver import Anchors

    names = mapping.link_names
    pairs = []
    for side in ("l", "r"):

        def tip(finger, side=side):
            for end in ("tip", "distal"):
                name = f"{side}_{finger}_{end}"
                if name in names:
                    return names.index(name)

        a = tip("thumb")
        for finger in ("index_finger", "middle_finger", "ring_finger", "pinky"):
            b = tip(finger)
            if a is not None and b is not None:
                pairs.append((a, b))
    if not pairs:
        return None
    i, j = mapping.rig.index(pairs).T
    k = mapping.solver.k
    d = torch.cdist(raw.index_select(2, i), raw.index_select(2, j), compute_mode="donot_use_mm_for_euclid_dist")
    best = d.flatten(-2).masked_fill(~valid[..., None, None], torch.inf).amin(1).argmin(-1)
    if compact:
        # Only the material points vary by clip. The two link indices are
        # shared, so each row needs P constraints instead of B*P masked ones.
        x = raw.flatten(2, 3)
        a, b = i * k + best // k, j * k + best % k
        shape = (*valid.shape, len(i), 3)
        delta = x.gather(2, a[:, None, :, None].expand(shape)) - x.gather(2, b[:, None, :, None].expand(shape))
        confidence = ((0.08 - delta.norm(dim=-1)) / 0.06).clamp(0, 1) * valid[..., None]
        local = mapping.solver.dx.flatten(0, 1)
        return Anchors(
            i * k,
            delta,
            confidence * weight,
            j * k,
            offsets=local[a][:, None].expand(shape),
            relative_offsets=local[b][:, None].expand(shape),
        )
    a = (i * k + best // k).flatten()
    b = (j * k + best % k).flatten()
    x = raw.flatten(2, 3)
    delta = x.index_select(2, a) - x.index_select(2, b)
    # Each clip gets its own pair. Only its block contributes to that clip's solve.
    mask = torch.eye(len(raw), device=raw.device, dtype=raw.dtype).repeat_interleave(len(i), dim=1)
    confidence = ((0.08 - delta.norm(dim=-1)) / 0.06).clamp(0, 1) * valid[..., None] * mask[:, None]
    return Anchors(a, delta, confidence * weight, b)
