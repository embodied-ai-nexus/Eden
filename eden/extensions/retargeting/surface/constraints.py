"""Contact budgets and safeguarded joint refinement for Surface v4."""

from __future__ import annotations

import torch

from eden.extensions.retargeting.surface.rig import mv
from eden.utils.geom import quat_to_R, skew


def region_budget(names, rig):
    """Group links by anatomical digit. A welded cover shares its owner's budget."""
    groups = []
    priorities = []
    for name in names:
        part = name[2:] if name.startswith(("l_", "r_")) else ""
        digit = next((d for d in ("thumb", "index", "middle", "ring", "pinky") if part.startswith(d)), None)
        palm = part.startswith(("palm", "wrist"))
        groups.append((name[:2], digit or "palm") if digit or palm else None)
        priorities.append((1.2 if "tip" in part or "distal" in part else 1.0) if digit else 1.0)
    unique = list(dict.fromkeys(g for g in groups if g is not None))
    membership = rig.tensor([[float(g == u) for u in unique] for g in groups])
    return membership, rig.tensor(priorities)


def normalize(confidence, budget, *, initial=False):
    """Retain weak contact confidence and cap each digit's total influence."""
    membership, priority = budget
    cap = 4.0 if initial else 3.25
    w = confidence if initial else confidence * priority
    total = (w @ membership) @ membership.mT
    return w * (cap / total.clamp_min(cap))


def link_confidence(anchors, samples, links):
    """Strongest demonstrated material contact per frame and carrier."""
    weight = anchors.weight.flatten(0, 1)
    idx = anchors.sample // samples
    return weight.new_zeros(len(weight), links).scatter_reduce_(1, idx.expand(len(weight), -1), weight, "amax")


def grip_retention(depth, confidence):
    """Keep the fitted object-frame grip when clearance permits.

    A free prop couples all contacts in a frame. Release the additional
    stiffness across the whole grasp when any carrier is deeply trapped.
    Head guard rows are collision-only and have no grip target.
    """
    peak = depth.amax(1, keepdim=True)
    safe = ((0.005 - peak) / 0.003).clamp(0, 1)
    demonstrated = (confidence[:, : depth.shape[1]] / 8).clamp(0, 1)
    return (0.12 + 0.40 * safe * demonstrated)[..., None]


def contact_rows(amount, confidence):
    """Return normal displacement and weight for dense free-prop refinement.

    Positive amounts violate the clearance margin. Only a demonstrated link
    may close a gap. Taper the pull to zero for a release or a distant surface.
    """
    pull = (confidence / 8).clamp(0, 1) * ((amount + 0.022) / 0.0121).clamp(0, 1)
    # Never extrapolate an unbounded distance outside the sampled grid.
    residual = amount.clamp_min(-0.007) + (amount - 0.006).clamp(0, 0.016)
    weight = torch.where(amount < -0.0005, 18.0 * pull, 150.0)
    residual = torch.where(confidence > 0, residual, residual.clamp_min(0))
    return residual, weight


def deepest(local, field, *, clips=None):
    if local.is_cuda and local.dtype == torch.float32:
        from eden.extensions.retargeting.surface._cuda import deepest as fused

        return fused(local, field, clips=clips)
    d, n = field.query(local, clips=clips)
    v, i = d.min(-1)
    return -v, i, n.gather(-2, i[..., None, None].expand(*i.shape, 1, 3)).squeeze(-2)


def accept(old, new, valid, tolerance):
    """A feasible trajectory stays feasible. Otherwise reduce its violation
    without creating a new deep intersection or worsening the peak.
    """
    prior = (old - tolerance).clamp_min(0).masked_fill(~valid, 0.0)
    trial = (new - tolerance).clamp_min(0).masked_fill(~valid, 0.0)
    safe = (trial <= prior + 0.00025).all(-1) & (trial.amax(-1) <= prior.amax(-1))
    return safe & (trial.square().sum(-1) < prior.square().sum(-1))


def _motion_guard(old, valid, *, step_slack=0.003, check_peak=False, peak_rtol=0.0):
    """Prepare step and jerk bounds once for all trials against the same motion."""
    if valid.shape[1] < 2:
        return lambda new: torch.ones(len(valid), dtype=torch.bool, device=valid.device)

    def metrics(q):
        x = q.reshape(*valid.shape, -1)
        speed = x.diff(dim=1).masked_fill(~valid[:, 1:, None], 0)
        jerk = speed.diff(n=2, dim=1).masked_fill(~valid[:, 3:, None], 0)
        energy = jerk.square()
        peak = energy.sum(-1).amax(1) if check_peak and energy.shape[1] else None
        return speed.abs().amax((1, 2)), energy.sum((1, 2)), peak

    step, jerk, peak = metrics(old)
    step_limit = step + step_slack
    jerk_limit = jerk + 1e-10
    # Squared joint norms can differ by a few ulps when the other
    # arm receives a filtered correction.
    peak_limit = None if peak is None else peak * (1 + peak_rtol) + 1e-10

    def accept(new):
        new_step, new_jerk, new_peak = metrics(new)
        keep = (new_step <= step_limit) & (new_jerk <= jerk_limit)
        if peak_limit is not None:
            keep &= new_peak <= peak_limit
        return keep

    return accept


def _motion_safe(old, new, valid, *, step_slack=0.003, check_peak=False, peak_rtol=0.0):
    """Bound the extra pass's peak step and joint jerk on each valid prefix."""
    return _motion_guard(old, valid, step_slack=step_slack, check_peak=check_peak, peak_rtol=peak_rtol)(new)


def _correction(J, error, active, damping, limit, *, bounds=None):
    """Damped joint step with an optional second solve on the free coordinates."""
    from eden.extensions.retargeting.surface.solver import _solve

    H = J.mT @ J
    H.diagonal(dim1=-2, dim2=-1).add_(damping)
    rhs = mv(J.mT, error)
    delta, info = _solve(H, rhs, bounds is not None)
    if bounds is not None:
        joints, lower, upper = bounds
        block = ((joints <= lower + 0.001) & (delta < 0)) | ((joints >= upper - 0.001) & (delta > 0))
        # Zeroing columns in J removes the corresponding rows and columns
        # in the Gram matrix. Use unit pivots on these zero steps to reuse JᵀJ.
        H.masked_fill_(block[:, :, None] | block[:, None, :], 0.0)
        H.diagonal(dim1=-2, dim2=-1).add_(block)
        delta, info = _solve(H, rhs.masked_fill(block, 0.0), True)
    good = active.flatten() & (info == 0) & delta.isfinite().all(-1)
    delta = torch.where(good[:, None], delta, 0.0)
    return delta / (delta.abs().amax(-1, keepdim=True) / limit).clamp_min(1.0)


def _relax_curvature(joints, valid):
    """One descent step on squared second differences, with natural endpoints.

    The spectral norm of D² is at most four. A 1/16 step on (D²)ᵀD²
    damps alternating joint noise without reversing any frequency mode.
    """
    curvature = joints.diff(n=2, dim=1) * valid[:, 2:, None]
    gradient = torch.nn.functional.pad(curvature, (0, 0, 2, 2)).diff(n=2, dim=1)
    return joints - gradient * 0.0625


def _constrain_motion(joints, trial, depth, after, valid, tolerance):
    """Project a time-coupled proposal onto per-frame contact budgets.

    Each field depends only on its frame. Reverting an unsafe frame restores
    its exact measured depth. Test the jerk of this *projected* motion to
    reject discontinuities introduced at the edges of reverted intervals.
    """
    ceiling = torch.minimum(depth.clamp_min(tolerance) + 0.00025, depth.amax(1, keepdim=True))
    keep = valid & (after <= ceiling)
    for threshold in (0.005, 0.010):
        keep &= (depth > threshold) | (after <= threshold)
    projected = torch.where(keep[..., None], trial, joints)
    take = _motion_safe(joints, projected, valid, step_slack=0.0)
    return torch.where(take[:, None, None], projected, joints), torch.where(take[:, None] & keep, after, depth)


def _repair_blocks(indices):
    """Pad the last CUDA block so sparse FK and both solves keep the same shape.

    Each active frame is independent up to temporal blending. Discard the
    repeated indices before scattering to avoid duplicate writes.
    """
    width = 128 if indices.is_cuda else max(1, len(indices))
    for rows in indices.split(width):
        n = len(rows)
        if n:
            if n < width:
                rows = torch.cat((rows, rows[-1:].expand(width - n)))
            yield rows, n


def _measurer(rig, links, center, guards, tracks, held, protected, B, T, sparse):
    """Build the same nonlinear distance check for full clips and compact frame rows."""

    def measure(config, rows, subset=None):
        p, R = rig.fk(config, fused=sparse)
        rot = R.index_select(1, links)
        c = p.index_select(1, links) + mv(rot, center)
        fused = c.is_cuda and c.dtype == torch.float32
        if not fused:
            offsets = guards @ rot.mT
            points = c[:, :, None] + offsets
        depth = config.new_zeros(len(config), len(links))
        if rows:
            jv, jw = rig.jacobian(config, p, R, links, c)
            jac = []
            residual = []
        lost = torch.zeros(len(config), dtype=torch.bool, device=config.device)
        clips = None if subset is None else subset // T
        for k, (field, origin, Q) in enumerate(tracks):
            if subset is not None:
                origin, Q = origin[subset], Q[subset]
            if fused:
                from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards

                amount, index, n = reduce_guards(guards, field, (c, rot, origin, Q), clips=clips, depth_only=not rows)
            else:
                local = (points - origin[:, :, None]) @ Q[:, None]
                amount, index, n = deepest(local, field, clips=clips)
            depth = torch.maximum(depth, amount)
            if k == len(protected):
                protected.append(held[k] & (amount >= -0.003))
            contact = protected[k] if subset is None else protected[k][subset]
            lost |= (contact & (amount < (-0.012 if sparse else -0.005))).any(-1)
            if rows:
                if fused:
                    offset = mv(rot, guards[torch.arange(len(guards), device=c.device), index])
                else:
                    offset = offsets.gather(-2, index[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2)
                normal = n @ Q.mT
                point_jac = (jv - skew(offset) @ jw)[..., 6 if rig.floating else 0 :]
                J = (normal.unsqueeze(-2) @ point_jac).squeeze(-2)
                # Penalize sliding at active material points without opposing
                # outward correction along the contact normal.
                tangent = point_jac - normal[..., None] * J.unsqueeze(-2)
                jac.append((tangent * (0.32 * contact.to(config))[..., None, None]).flatten(1, 2))
                residual.append(torch.zeros_like(normal).flatten(1))
                # Include near-active inequalities to avoid transferring penetration
                # to the opposite side of a finger.
                keep = contact & (amount < -0.003) if sparse else False
                scale = ((amount - 0.001) * 400 + 1).clamp(1, 5) if sparse else torch.ones_like(amount)
                jac.append(J * (scale * ((amount > -0.001) | keep))[..., None])
                error = (amount + 0.0005).clamp(0, 0.012)
                if sparse:
                    error = torch.where(keep, (amount + 0.003).clamp_min(-0.006), error)
                residual.append(error * scale)
        d = depth.amax(-1)
        if subset is None:
            d = d.reshape(B, T)
        if not rows:
            return d if subset is not None else d.masked_fill(lost.view(B, T), torch.inf)
        return d, torch.cat(jac, 1), torch.cat(residual, 1)

    return measure


def _block_steps(q, lowest, idx, geometry, tolerance):
    """Three projected steps and a final depth-only check on one fixed-width tile."""
    measure = _measurer(**geometry)
    rig = geometry["rig"]

    def advance(_):
        best = q.clone()
        low = lowest
        for _ in range(3):
            error, J, rhs = measure(q, True, idx)
            best = torch.where((error < low)[:, None], q, best)
            low = torch.minimum(low, error)
            joints = q[:, rig.offset :]
            delta = _correction(J, rhs, error > tolerance * 0.6, 0.0015, 0.064, bounds=(joints, rig.lower, rig.upper))
            joints.copy_((joints + delta).clamp(rig.lower, rig.upper))
        error = measure(q, False, idx)
        q.copy_(torch.where((error < low)[:, None], q, best))

    return advance


def recover(
    solver, q, objects, poses, valid, temporal, guards, *, tolerance=0.002, sparse=False, passes=1, cuda_graphs=False
):
    """Projected active-set repair with frozen root and prop trajectories.

    Select a line search scale per clip using the moving props’ nonlinear
    fields. Check the assembled motion again after local curvature relaxation.
    """
    rig = solver.rig
    links = solver.links
    B, T = valid.shape
    tracks = [
        (o.field, poses[k][:, None, :3], quat_to_R(poses[k][:, 3:]))
        for k, o in objects.items()
        if not o.fixed and o.field is not None
    ]

    if not tracks:
        raise ValueError("Constrained repair requires a movable object with a distance field.")

    # Use the originally demonstrated contacts to protect the fitted grip.
    # Only active links already close to the object get a retention constraint.
    held = []
    for o in objects.values():
        if not o.fixed and o.field is not None:
            held.append(link_confidence(o.anchors, solver.k, len(links)) > 0)
    protected = []

    geometry = {
        "rig": rig,
        "links": links,
        "center": solver.center,
        "guards": guards,
        "tracks": tracks,
        "held": held,
        "protected": protected,
        "B": B,
        "T": T,
        "sparse": sparse,
    }
    measure = _measurer(**geometry)

    def blend(q, change, depth, repaired, *, extra=False, retry=None):
        if temporal is not None:
            change = temporal.apply(change).flatten(0, 1)
            if extra:
                # Dampen high-frequency motion already present in the fit as
                # well as the new displacement. Test the resulting motion and
                # the nonlinear contact distances before accepting this step.
                joints = q[:, rig.offset :]
                change = change + 0.55 * (temporal.apply(joints).flatten(0, 1) - joints)
        baseline = q
        pending = depth.amax(-1) > (tolerance if sparse and not extra else 0.004)
        if retry is not None:
            pending &= retry
        for scale in (1.0, 0.5 if sparse else 0.4):
            joints = (baseline[:, rig.offset :] + scale * change).clamp(rig.lower, rig.upper)
            trial = torch.cat((baseline[:, : rig.offset], joints), -1)
            after = measure(trial, False).masked_fill(~valid, 0.0)
            # Fade around regressions, then check the actual blended configuration.
            ceiling = depth.clamp_min(tolerance) + 0.001 if sparse else depth + 0.00025
            bad = (after > ceiling) | ((depth <= 0.005) & (after > 0.005))
            bad |= after > depth.amax(-1, keepdim=True)
            window = torch.nn.functional.max_pool1d(bad[:, None].to(q), 5, stride=1, padding=2)
            fade = torch.nn.functional.avg_pool1d(1 - window, 5, stride=1, padding=2, count_include_pad=False)
            joints = (baseline[:, rig.offset :] + scale * fade.reshape(-1, 1) * change).clamp(rig.lower, rig.upper)
            trial = torch.cat((baseline[:, : rig.offset], joints), -1)
            after = measure(trial, False).masked_fill(~valid, 0.0)
            take = pending & (after.amax(-1) <= depth.amax(-1))
            take &= ((depth > 0.005) | (after <= 0.005)).all(-1)
            take &= (after - tolerance).relu().square().sum(-1) < (depth - tolerance).relu().square().sum(-1)
            if extra:
                take &= _motion_safe(
                    baseline[:, rig.offset :], joints, valid, step_slack=0.003 if retry is None else 0.0
                )
                if retry is not None:
                    take &= ((depth > 0.010) | (after <= 0.010)).all(-1)
            q = torch.where(take.repeat_interleave(T)[:, None], trial, q)
            depth = torch.where(take[:, None], after, depth)
            pending &= ~take
            repaired |= take
            if not pending.any():
                break
        return q, depth, repaired

    repaired = torch.zeros(B, dtype=torch.bool, device=q.device)
    if sparse:
        # Gather only penetrating frames. Re-solve after freezing saturated
        # joints that would block propagation of the correction up the chain.
        depth = measure(q, False).masked_fill(~valid, 0.0)
        # Two-pass mode can relinearize a successful second-pass update
        # once, without spending the joint step allowance a second time.
        retry = None
        for step in range(3 if passes == 2 else 1):
            # Re-linearize remaining deep contacts after the first filtered
            # update. Keep the original grip protection and frozen base/props.
            extra = step > 0
            active = depth > (max(0.004, tolerance) if extra else tolerance)
            if retry is not None:
                active &= retry[:, None]
            indices = active.flatten().nonzero().flatten()
            if not len(indices):
                break
            change = torch.zeros_like(q[:, rig.offset :])
            for idx, count in _repair_blocks(indices):
                state = {
                    "q": q.index_select(0, idx),
                    "lowest": depth.flatten()[idx],
                    "idx": idx,
                    "geometry": geometry,
                    "tolerance": tolerance,
                }
                if cuda_graphs and q.is_cuda:
                    from eden.extensions.retargeting.surface.replay import run

                    run(_block_steps, state, [(0, 1)], outputs=("q",))
                else:
                    _block_steps(**state)(0)
                best = state["q"]
                active = idx[:count]
                change[active] = best[:count, rig.offset :] - q[active, rig.offset :]
            before = depth
            q, depth, repaired = blend(q, change, depth, repaired, extra=extra, retry=retry)
            if step == 1:
                retry = (depth < before).any(-1)
        if passes == 2 and temporal is not None and T > 2:
            # Repair can switch active fingers abruptly. Relax the fitted
            # joints as well as the displacement, then verify the real fields.
            joints = q[:, rig.offset :].reshape(B, T, -1)
            trial = _relax_curvature(joints, valid & repaired[:, None]).clamp(rig.lower, rig.upper)
            config = torch.cat((q[:, : rig.offset], trial.flatten(0, 1)), -1)
            after = measure(config, False).masked_fill(~valid, 0.0)
            joints, depth = _constrain_motion(joints, trial, depth, after, valid, tolerance)
            q = torch.cat((q[:, : rig.offset], joints.flatten(0, 1)), -1)
        return q, depth, repaired
    for _ in range(4):
        old, J, error = measure(q, True)
        if not ((old > tolerance) & valid).any():
            break
        delta = _correction(J, error, valid, 0.001, 0.045)
        if temporal is not None:
            delta = temporal.apply(delta).flatten(0, 1)
        before = q
        accepted = torch.zeros_like(repaired)
        for scale in (1.0, 0.3):
            joints = (before[:, rig.offset :] + scale * delta).clamp(rig.lower, rig.upper)
            trial = torch.cat((before[:, : rig.offset], joints), -1)
            after = measure(trial, False)
            take = accept(old, after, valid, tolerance) & ~accepted
            q = torch.where(take[:, None, None].expand(B, T, 1).reshape(-1, 1), trial, q)
            accepted |= take
            if (accepted | ~((old > tolerance) & valid).any(-1)).all():
                break
        repaired |= accepted
        if not accepted.any():
            break
    depth = measure(q, False).masked_fill(~valid, 0.0)
    if (depth > 0.004).any():
        # Optimize difficult frames independently, then filter the *total*
        # displacement and verify it again on the nonlinear fields.
        proposal = q
        for _ in range(6):
            old, J, error = measure(proposal, True)
            active = valid & (old > tolerance)
            delta = _correction(J, error, active, 0.0005, 0.028)
            joints = (proposal[:, rig.offset :] + delta).clamp(rig.lower, rig.upper)
            trial = torch.cat((proposal[:, : rig.offset], joints), -1)
            better = active.flatten() & (measure(trial, False) < old).flatten()
            proposal = torch.where(better[:, None], trial, proposal)
        change = proposal[:, rig.offset :] - q[:, rig.offset :]
        return blend(q, change, depth, repaired)
    return q, depth, repaired
