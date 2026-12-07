"""Reads of what the last step computed (forces, accelerations, contacts) after a write of the state.

genesis-world 1.5 refuses such a read (the getter returns ``None``) after any write to the state or the model, in
every env, until the next step computes it anew: a reset of one env, or a pose an interval event writes, would leave
every env's outputs unreadable for the observations of that step (phase 19) and the actions of the next. Eden reads
them per env instead, under one rule: **an env whose configuration was written since it last stepped reads no output
of that step** (zero forces and accelerations, no contact) until its next step, and every other env reads what the
step left. An env just reset therefore starts its episode from zero, never from the last values of the episode that
ended. A write of the velocities alone (a push) or of the model (a weld, a randomized mass) leaves the outputs
readable: the configuration they were computed at still stands.

- :func:`last_step_read` lifts Genesis' refusal on the reading thread;
- :class:`StepOutputStaleness` marks the envs a write of a solver's configuration reached since the solver last
  stepped, and applies the rule to what a read returned. :class:`~eden.envs.base.EnvBase` holds one per active solver
  (:meth:`~eden.envs.base.EnvBase.step_output_staleness`), and the step-output getters of
  :class:`~eden.entities.rigid.RigidEntity` and :meth:`~eden.entities.base.Entity._query_contacts` read through
  :meth:`~eden.entities.base.Entity._read_step_output`.

Both read private Genesis state, declared below through :func:`~eden.engine._surface.require_members`, and
``ChangeLog._n_commits``, an attribute of each instance, checked when the env builds. Genesis offers no public
equivalent: retire this module once it refuses a step output per env, or offers a read of the last step's outputs.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from typing import Any

import genesis as gs
import torch
from genesis.engine import state_change
from genesis.engine.state_change import StateChange, Subscriber
from genesis.utils import misc

from eden.engine._surface import require_members

require_members(
    __name__,
    {
        # Rebound inside `last_step_read`: the readers that a copy of a solver array (`qd_to_torch`, through
        # `maybe_refresh`), a TrackedCache (the contact arrays) and the guard of a kernel launch consult
        state_change: ("_ARRAY_READERS", "TrackedCache"),
        # Rebound inside `last_step_read` too, so that the cache keeps nothing computed from a stale array
        state_change.TrackedCache: ("get",),
    },
)


class _PermissiveReaders(MutableMapping):
    """Genesis' registry of array readers (``state_change._ARRAY_READERS``) as :func:`last_step_read` installs it.

    On a thread inside the block, a reader still runs (refreshing an array a refresh computes) and the read then goes
    on, so a step output that no refresh computes reads as it stands; the thread notes that it let a stale array
    through (``_lifted.passed_stale``). On any other thread it is the registry itself. Every write reaches the
    registry, so the arrays tracked or untracked meanwhile stay so after the block.

    Both lookups are served: ``get`` (a ``TrackedCache``, ``maybe_refresh``) and by item (the guard of a kernel launch
    reading a step output, such as the one computing the link accelerations). A reader takes the envs read
    (``envs_idx``, None for all), which it is passed on.
    """

    def __init__(self, readers: MutableMapping) -> None:
        self.readers = readers

    @staticmethod
    def _as_it_stands(read):
        if read is None or getattr(_lifted, "depth", 0) == 0:
            return read

        def read_as_it_stands(*args, **kwargs) -> bool:
            if not read(*args, **kwargs):
                _lifted.passed_stale = True
            return True

        return read_as_it_stands

    def get(self, key, default=None):
        read = self.readers.get(key)
        return default if read is None else self._as_it_stands(read)

    def __getitem__(self, key):
        return self._as_it_stands(self.readers[key])

    def __setitem__(self, key, value) -> None:
        self.readers[key] = value

    def __delitem__(self, key) -> None:
        del self.readers[key]

    def __iter__(self):
        return iter(self.readers)

    def __len__(self) -> int:
        return len(self.readers)


#: How deep the current thread is in :func:`last_step_read` (``depth``), the threads inside it in all, and the lock that
#: installs and restores the permissive registries.
_lifted = threading.local()
_lift_lock = threading.Lock()
_lift_count = 0


#: Genesis' own ``TrackedCache.get``, while :func:`_cache_get_as_it_stands` stands in for it.
_cache_get = None


def _cache_get_as_it_stands(cache):
    """``TrackedCache.get`` as :func:`last_step_read` installs it: nothing computed from a stale array is kept.

    The cache keeps the values a read computes (the contacts, by layout) until its arrays next change, and serves
    them to every later read, the guarded ones included. A read on a thread inside the block that passed a stale array
    gets a dict of its own instead, as Genesis gives a read past its guard, so that a guarded read after the block
    (or on another thread meanwhile) still finds the arrays stale. Values the cache kept while fresh are served as
    they are.
    """
    if getattr(_lifted, "depth", 0) == 0:
        return _cache_get(cache)
    _lifted.passed_stale = False
    values = _cache_get(cache)
    return {} if values is not None and _lifted.passed_stale else values


def _install_permissive_readers() -> None:
    global _cache_get
    state_change._ARRAY_READERS = _PermissiveReaders(state_change._ARRAY_READERS)
    _cache_get = state_change.TrackedCache.get
    state_change.TrackedCache.get = _cache_get_as_it_stands


def _restore_readers() -> None:
    global _cache_get
    # Only a registry still the one installed: something else may have rebound it since
    if isinstance(state_change._ARRAY_READERS, _PermissiveReaders):
        state_change._ARRAY_READERS = state_change._ARRAY_READERS.readers
    if state_change.TrackedCache.get is _cache_get_as_it_stands:
        state_change.TrackedCache.get = _cache_get
    _cache_get = None


@contextmanager
def last_step_read() -> Iterator[None]:
    """Read what the last step computed as it stands, on this thread, Genesis' refusal lifted.

    Only the refusal is lifted. Every reader of an array still runs first, so an array Genesis derives from the state
    (a link pose, a velocity) read inside the block is refreshed from the latest write, as outside it. And only on the
    thread inside the block: another thread (the interactive viewer's) reads under the guard meanwhile.

    What the block returns for an env written since the last step is that step's output, of a configuration the env
    no longer holds: :meth:`StepOutputStaleness.zero_stale` and :meth:`StepOutputStaleness.drop_stale_contacts` apply
    the module's rule to it. Read through :meth:`~eden.entities.base.Entity._read_step_output`, which does both.

    The readers live in ``genesis.engine.state_change._ARRAY_READERS``, which every guarded read consults: a copy of a
    solver array, the values a ``TrackedCache`` keeps of the contact arrays, and the guard of a kernel launch. The
    first thread to enter installs a wrapper over it (:class:`_PermissiveReaders`), and over ``TrackedCache.get``
    (:func:`_cache_get_as_it_stands`), which would otherwise keep what a read here computed from a stale array and
    serve it to guarded reads after the block; the last thread to leave restores both.
    Genesis' own ``no_read_guard`` would not do: within it no reader runs, so a derived array would read stale.
    """
    global _lift_count
    with _lift_lock:
        if _lift_count == 0:
            _install_permissive_readers()
        _lift_count += 1
    _lifted.depth = getattr(_lifted, "depth", 0) + 1
    try:
        yield
    finally:
        _lifted.depth -= 1
        with _lift_lock:
            _lift_count -= 1
            if _lift_count == 0:
                _restore_readers()


class StepOutputStaleness:
    """Which envs of a solver had their configuration written since the solver last stepped, and the rule of the
    module applied to what a read of the last step's outputs returned for them.

    An eager subscriber to the solver's change log marks each env a write of the configuration reaches (a reset, a pose
    an event sets). The marks hold until the change log next commits, which every substep of a step does.

    The marks live in one device buffer, which :meth:`stale_envs` always returns, so that a read captured into a CUDA
    graph (the graded phase) reads the marks of each replay's step. Clearing the marks a step outdated is a host
    decision, which :meth:`sync` makes: an eager read makes it first, a captured read cannot (the graph would replay
    the branch the capture took), so the env makes it before each replay, outside the graph
    (:meth:`~eden.envs.base.EnvBase.sync_device_fields`).

    The change log counts its commits in ``_n_commits`` and offers no public count: a step counter of the simulator
    would not do, since a reset sets it back to zero after the reset's own write was marked.

    Parameters
    ----------
    solver : genesis Solver
        The solver whose outputs the reads return: the rigid solver, or the MochiSolver.

    Raises
    ------
    RuntimeError
        If Genesis' change log no longer counts its commits in ``_n_commits``.
    """

    def __init__(self, solver) -> None:
        self._changelog = solver.changelog
        if not isinstance(getattr(self._changelog, "_n_commits", None), int):
            raise RuntimeError(
                "eden.entities.step_outputs.StepOutputStaleness: Genesis' ChangeLog has no `_n_commits` count any "
                "more, so the envs a write reached since the last step cannot be told apart, and their step outputs "
                "would read as those of their old configuration. Genesis renamed or restructured it: update "
                "StepOutputStaleness to how the change log now counts its commits (see ChangeLog.commit)."
            )
        self._is_batched = solver.n_envs > 0
        self._is_written = torch.zeros(max(solver.n_envs, 1), dtype=torch.bool, device=gs.device)
        self._marked_at = self._changelog._n_commits
        self._changelog.subscribe(Subscriber(frozenset({StateChange.GEOMETRY}), self._on_change))

    def sync(self) -> None:
        """Clear the marks once the change log committed since they were made, in place."""
        if self._changelog._n_commits != self._marked_at:  # the marks predate a step
            self._is_written.zero_()
            self._marked_at = self._changelog._n_commits

    def _on_change(self, change: StateChange, envs_idx=None, **indices) -> None:
        self.sync()
        if envs_idx is None:
            self._is_written.fill_(True)
        else:
            self._is_written[list(envs_idx) if isinstance(envs_idx, range) else envs_idx] = True

    def stale_envs(self) -> torch.Tensor:
        """``(n_envs,)`` bool: the envs written since the solver last stepped. Always the same buffer, synced first
        unless a CUDA graph is being captured (see the class).
        """
        if not (self._is_written.is_cuda and torch.cuda.is_current_stream_capturing()):
            self.sync()
        return self._is_written

    def zero_stale(self, value: torch.Tensor | None, envs_idx: Any = None) -> torch.Tensor | None:
        """``value`` (a read of a step output, its rows the envs of ``envs_idx``) with the rows of the stale envs zeroed.

        Parameters
        ----------
        value : torch.Tensor | None
            What the getter returned: env-first in a batched scene, ``(n_envs, ...)`` or ``(len(envs_idx), ...)``, and
            with no env axis otherwise.
        envs_idx : Any
            The envs the getter was given, None for all.
        """
        if value is None:
            return None
        stale = self.stale_envs()
        if not self._is_batched:
            return value.masked_fill(stale[0], 0)
        # The rows a getter returns for `envs_idx`, as Genesis selects them (a mask's in order), with no read to the
        # host: the getter checked `envs_idx` already.
        if isinstance(envs_idx, slice) or (isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool):
            stale = stale[envs_idx]
        elif envs_idx is not None:
            stale = stale[misc.sanitize_index(envs_idx, -1, stale.shape[0], 0, "envs_idx")]
        return value.masked_fill(stale.view(*stale.shape, *(1,) * (value.dim() - stale.dim())), 0)

    def drop_stale_contacts(self, contacts: dict[str, Any]) -> dict[str, Any]:
        """``contacts`` (a contact query of every env, env-first) with the slots of the stale envs marked invalid."""
        valid = contacts["valid_mask"]
        if valid.dim() != 2:  # a scene without parallel environments
            return {**contacts, "valid_mask": valid & ~self.stale_envs()[0]}
        return {**contacts, "valid_mask": valid & ~self.stale_envs()[:, None]}
