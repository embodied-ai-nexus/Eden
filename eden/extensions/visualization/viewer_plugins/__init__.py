"""Interactive Lux viewer plugins for Eden.

Reusable :class:`~lux.viewer.ViewerPlugin` subclasses that add mouse-driven
interaction to ``env.viewer`` (point selection, ...). Register one with
``env.viewer.add_plugin(...)`` after ``env.build()``.
"""

from eden.extensions.visualization.viewer_plugins.mesh_point_selector import (
    MeshPointSelectorPlugin,
    SelectedPoint,
)

__all__ = ["MeshPointSelectorPlugin", "SelectedPoint"]
