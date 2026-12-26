"""Genesis solvers that upstream Genesis does not ship, hosted by Eden on stock Genesis.

Upstream builds its solvers from a fixed list, so a solver here is not installed by importing it: each one ships a
``hosting`` module that adds it to one scene at a time (see :mod:`eden.engine.solvers.mochi.hosting`).

- :mod:`eden.engine.solvers.mochi` — the MochiSolver: a fully implicit solver of rigid, articulated and deformable
  bodies (solids, shells, rods) with smooth penalty contact.
- :mod:`eden.engine.solvers.aero` — incompressible air coupling on a MAC grid for Mochi shells and native Genesis
  rigid bodies.
- :mod:`eden.engine.solvers.vibration` — high-rate stiff-string vibration, FEM soundboards/membranes/cavities, 3D mesh
  vibrating regions, and offline acoustic rendering (explicitly stepped outside ``scene.step()``; paired with
  :mod:`eden.engine.couplers.acoustics` for native Genesis rigid-link coupling).
"""
