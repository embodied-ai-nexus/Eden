"""Small-deflection stiff strings parallel to world X. SI units throughout."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import RigidLink

import torch

SAMPLE_RATE = 48000


@dataclass(frozen=True)
class String:
    """Pinned endpoints at origin and origin + (length, 0, 0). Pitch specifies the ideal flexible string."""

    pitch: float
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    length: float = 0.56
    linear_density: float = 0.0018
    rigidity: float = 2e-5  # EI in N m²
    loss: float = 1.5  # sigma_0 in 1/s
    diffusion: float = 0.00045  # sigma_1 in m²/s

    def __post_init__(self):
        if len(self.origin) != 3 or not all(math.isfinite(x) for x in self.origin):
            raise ValueError(f"Expected a finite XYZ anchor in metres, got {self.origin}.")
        for key in ("pitch", "length", "linear_density", "rigidity", "loss", "diffusion"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0 or (value == 0 and key in ("pitch", "length", "linear_density")):
                raise ValueError(
                    f"Invalid {key}={value}. Use positive pitch, length and density and nonnegative stiffness and losses."
                )

    @property
    def tension(self):
        return self.linear_density * (2 * self.length * self.pitch) ** 2


@dataclass(frozen=True)
class LinkTip:
    """A spherical pick carried at a fixed offset in a Genesis rigid or articulated link frame."""

    link: "RigidLink"
    radius: float
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError(f"Expected a positive finite pick radius in metres, got {self.radius}.")
        if len(self.offset) != 3 or not all(math.isfinite(x) for x in self.offset):
            raise ValueError(f"Expected a finite XYZ link offset in metres, got {self.offset}.")

    def center(self):
        from genesis.utils.geom import transform_by_quat

        p = self.link.get_pos(relative=True).reshape(-1, 3)
        q = self.link.get_quat(relative=True).reshape(-1, 4)
        return p + transform_by_quat(p.new_tensor(self.offset).expand_as(p), q)


@dataclass(frozen=True)
class StringTrace:
    """Synchronized string outputs, with batch and string axes retained.

    bridge and reaction are mean transverse forces (N) per audio sample on
    the anchor and pick, respectively, shaped [batch, sample, string, Y/Z].
    normal_load is the summed compressive load (N) averaged over each sample,
    shaped [batch, sample, string]. displacement contains end-of-stride offsets
    (m) shaped [batch, frame, string, Y/Z, node], including pinned endpoints.
    """

    bridge: torch.Tensor
    reaction: torch.Tensor
    normal_load: torch.Tensor
    displacement: torch.Tensor


class VibrationSolver:
    """Integrate a bank of strings, accelerated by Quadrants on CUDA and CPU.

    Advance once per scene step with the sphere centres before and after the step.
    The pick motion is prescribed. No impulse is applied to the driving link.
    Contact ``stiffness`` (N/m²) and ``damping`` (N·s/m²) are distributed per metre
    of string length so contact forces and stability stay invariant to ``intervals``.
    Falls back to a pure-PyTorch reference path when Quadrants is unavailable on
    the solver's device.
    """

    def __init__(
        self, strings, *, device, batch=1, intervals=64, oversample=3, stiffness=7e5, damping=9.0, friction=0.18
    ):
        self.strings = tuple(strings)
        if not all(isinstance(s, String) for s in self.strings):
            raise TypeError("Every element of strings must be a String instance.")
        if (
            not self.strings
            or not all(type(n) is int and n > 0 for n in (batch, intervals, oversample))
            or not 4 <= intervals <= 256
        ):
            raise ValueError("Supply at least one string, positive batch and oversample, and 4 to 256 intervals.")
        if not all(math.isfinite(c) and c >= 0 for c in (stiffness, damping, friction)):
            raise ValueError("Pick stiffness, damping and friction must be finite and nonnegative.")
        self.oversample = oversample
        self.dt = 1 / (SAMPLE_RATE * oversample)
        self.batch = batch
        self.intervals = intervals
        params = []
        for s in self.strings:
            dx = s.length / intervals
            mass = s.linear_density * dx
            wave = s.tension / (mass * dx)
            bend = s.rigidity / (mass * dx**3)
            visc = 2 * s.diffusion / dx**2
            # Distributed contact stiffness/damping per unit length: dx cancels in (c * dx) / (rho * dx).
            contact_k = stiffness / s.linear_density
            contact_d = damping / s.linear_density
            # Highest frequency of the discrete string plus the local contact spring.
            omega2 = 4 * wave + 16 * bend + contact_k
            drag = 2 * s.loss + 4 * visc + contact_d
            if self.dt**2 * omega2 + 2 * self.dt * drag >= 3.6:
                raise ValueError(
                    f"Unstable step for {s.pitch} Hz at {oversample}x. Increase oversample or reduce intervals."
                )
            params.append(
                [
                    *s.origin,
                    dx,
                    wave,
                    bend,
                    2 * s.loss,
                    visc,
                    contact_k,
                    contact_d,
                    friction,
                    s.tension / dx,
                ]
            )
        self.params = torch.tensor(params, dtype=torch.float32, device=device)
        if self.params.device.type not in ("cpu", "cuda"):
            raise ValueError(f"Choose cpu or cuda, got {device}.")
        self._node_mass = self.params.new_tensor([s.linear_density * s.length / intervals for s in self.strings])
        # channel order: displacement Y/Z, velocity Y/Z
        self.state = self.params.new_zeros(batch, len(params), 4, intervals + 1)
        self._scratch: torch.Tensor | None = None
        self._trace_dummies: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def reset(self, envs=None):
        self.state[slice(None) if envs is None else envs] = 0

    def pluck(self, index, *, fraction=0.3, displacement=(0.0, 0.003), envs=None):
        """Set a triangular initial displacement and release from rest."""
        if type(index) is not int or not 0 <= index < len(self.strings):
            raise ValueError(f"Expected a string index in [0, {len(self.strings) - 1}], got {index!r}.")
        if not 0 < fraction < 1 or len(displacement) != 2 or not all(math.isfinite(d) for d in displacement):
            raise ValueError("Use a fraction strictly between 0 and 1 and a finite (Y, Z) displacement.")
        env_idx = slice(None) if envs is None else envs
        u = torch.linspace(0, 1, self.intervals + 1, device=self.state.device, dtype=self.state.dtype)
        profile = torch.minimum(u / fraction, (1 - u) / (1 - fraction))
        self.state[env_idx, index, :2] = self.state.new_tensor(displacement)[:, None] * profile
        self.state[env_idx, index, 2:] = 0

    @torch.no_grad()
    def advance(self, samples, *, start=None, end=None, radius=0.0, check_finite=None, trace_stride=None):
        """Return bridge forces in N as [batch, sample, string, Y/Z]. Interpolate one moving sphere per environment.

        Set ``trace_stride`` to a positive divisor of samples to return a StringTrace
        instead, recording displacement every trace_stride audio samples. Pick
        reactions are reported only. The caller controls any rigid-body feedback.

        ``check_finite`` defaults to ``True`` on CPU and ``False`` on CUDA so GPU stepping stays
        asynchronous and CUDA-graph compatible. Pass ``check_finite=True`` to validate CUDA tips.
        """
        if type(samples) is not int or samples <= 0:
            raise ValueError(f"Expected a positive integer audio sample count, got {samples}.")
        if trace_stride is not None and (type(trace_stride) is not int or trace_stride <= 0 or samples % trace_stride):
            raise ValueError(f"Expected trace_stride={trace_stride!r} to be a positive integer divisor of {samples}.")
        if start is None and end is None and radius == 0:
            tips = self.state.new_zeros((self.batch, 2, 3))
        else:
            if not math.isfinite(radius) or radius <= 0 or start is None or end is None:
                raise ValueError("Pass both start and end with positive finite pick radius, or omit all three.")
            endpoints = []
            for name, raw in (("start", start), ("end", end)):
                tensor = torch.as_tensor(raw, device=self.state.device, dtype=self.state.dtype)
                if tensor.shape != (self.batch, 3):
                    raise ValueError(
                        f"Expected {name} positions of shape ({self.batch}, 3), got {tuple(tensor.shape)}."
                    )
                endpoints.append(tensor)
            tips = torch.stack(endpoints, dim=1)
            should_check = (not self.state.is_cuda) if check_finite is None else bool(check_finite)
            if should_check and not torch.isfinite(tips).all():
                raise ValueError("Start and end tip positions must be finite (found NaN or Inf).")
        from eden.engine.solvers.vibration._kernels import MAX_NDARRAY_ELEMENTS, ensure_quadrants, integrate

        use_qd = ensure_quadrants(self.state.device)
        if use_qd:
            out_elems = self.batch * samples * len(self.strings) * 2
            disp_elems = (
                self.batch * (samples // trace_stride) * len(self.strings) * 2 * (self.intervals + 1)
                if trace_stride is not None
                else 0
            )
            max_elems = max(out_elems, disp_elems)
            if max_elems > MAX_NDARRAY_ELEMENTS:
                raise ValueError(
                    f"Requested output tensor ({max_elems} elements) exceeds Quadrants 32-bit ndarray "
                    "indexing limit (2^31 - 1). Reduce samples, batch size, or increase trace_stride."
                )
        out = self.state.new_empty(self.batch, samples, len(self.strings), 2)
        trace = None
        if trace_stride is not None:
            # Quadrants overwrites reaction and normal_load every sample when contact is active;
            # otherwise pre-zero them so no-contact calls and the PyTorch accumulator stay clean.
            if use_qd and radius > 0:
                rx = torch.empty_like(out)
                nl = out.new_empty(out.shape[:-1])
            else:
                rx = torch.zeros_like(out)
                nl = out.new_zeros(out.shape[:-1])
            trace = StringTrace(
                out,
                rx,
                nl,
                out.new_empty(self.batch, samples // trace_stride, len(self.strings), 2, self.intervals + 1),
            )
        if use_qd:
            if not self.state.is_cuda and self._scratch is None:
                self._scratch = self.state.new_zeros(self.batch, len(self.strings), 2, self.intervals + 1)
            if trace is None and self._trace_dummies is None:
                self._trace_dummies = (
                    self.state.new_empty(1, 1, 1, 2),
                    self.state.new_empty(1, 1, 1),
                    self.state.new_empty(1, 1, 1, 2, 1),
                )
            integrate(
                self.state,
                self.params,
                tips,
                radius,
                out,
                self.oversample,
                self.dt,
                trace,
                trace_stride,
                self._node_mass,
                self._scratch,
                self._trace_dummies,
            )
        else:
            self._reference(tips, radius, out, trace, trace_stride)
        return out if trace is None else trace

    def _reference(self, tips, radius, out, trace, trace_stride):
        """Symplectic Euler with pinned, zero-moment endpoints."""

        def lap(x):
            return torch.nn.functional.pad(x[..., 2:] + x[..., :-2] - 2 * x[..., 1:-1], (1, 1))

        u, v = self.state.split(2, dim=2)
        p = self.params
        x = p[:, 0, None] + p[:, 3, None] * torch.arange(self.intervals + 1, device=p.device, dtype=p.dtype)
        origin = p[:, 1:3, None]
        wave, bend, loss, visc, k, d, mu, scale = p[:, 4:, None, None].unbind(1)
        steps = out.shape[1] * self.oversample
        speed = (tips[:, 1] - tips[:, 0]) / (steps * self.dt)
        weight = self._node_mass / self.oversample if trace is not None else None
        for i in range(out.shape[1]):
            force = 0.0
            for j in range(self.oversample):
                force = force + u[..., 1] * scale[..., 0]
                curvature = lap(u)
                a = wave * curvature - bend * lap(curvature) - loss * v + visc * lap(v)
                if radius:
                    center = tips[:, 0] + (i * self.oversample + j) * self.dt * speed
                    delta = origin + u - center[:, None, 1:, None]
                    dx = x - center[:, None, 0, None]
                    distance = (dx.square() + delta.square().sum(2)).sqrt().clamp_min(1e-12)
                    n = delta / distance.unsqueeze(2)
                    rel = v - speed[:, None, 1:, None]
                    normal = (n * rel).sum(2, keepdim=True) - (dx / distance * speed[:, None, 0, None]).unsqueeze(2)
                    tangent = rel - normal * n
                    tx = -speed[:, None, 0, None] - normal.squeeze(2) * dx / distance
                    slip = (tangent.square().sum(2) + tx.square() + 1e-6).sqrt().unsqueeze(2)
                    depth = (radius - distance).unsqueeze(2)
                    load = (k * depth - d * normal).clamp_min(0) * (depth > 0)
                    fric = load * mu
                    # Semi-implicit tangential friction prevents explicit stick-slip chatter.
                    contact = load * n - (fric / (slip + self.dt * fric)) * tangent
                    a += contact
                    if trace is not None:
                        # Only interior nodes participate in the velocity update.
                        assert weight is not None
                        trace.reaction[:, i] -= contact[..., 1:-1].sum(-1) * weight[:, None]
                        trace.normal_load[:, i] += load[:, :, 0, 1:-1].sum(-1) * weight
                v[..., 1:-1] += self.dt * a[..., 1:-1]
                u += self.dt * v
            out[:, i] = force / self.oversample
            if trace is not None and (i + 1) % trace_stride == 0:
                trace.displacement[:, i // trace_stride] = u
