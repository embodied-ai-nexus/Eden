# Splat and Renderer Options

Options for photorealistic Gaussian-splat scenes and renderers. `SplatOptions` attaches one or more `.ply` or `.spz`
Gaussian splats (`PCDOptions`) to any `EdenConfig` (`EnvBase`, `RLEnvBase`, or `MimicRLEnvBase`) and renders them
natively inside Lux. `LuxRendererOptions`, `RayTracerOptions`, and `BatchRendererOptions` configure the scene's
renderer. The [sensors and rendering guide](../../guides/sensors-and-rendering.md) explains when to use each renderer,
and the [scenes guide](../../guides/scenes-and-terrains.md) covers real-to-sim splat scenes.

```python
from eden.options.renderer import LuxRendererOptions
from eden.options.splat import PCDOptions, SplatOptions
```

## Gaussian splats

::: eden.options.splat
    options:
      show_root_heading: false

## Renderers

::: eden.options.renderer
    options:
      show_root_heading: false

## See also

- [Sensors and rendering guide](../../guides/sensors-and-rendering.md)
- [Environments](../envs.md) and [configs](../configs.md)
- [Rendering utilities](../utils/rendering.md)
