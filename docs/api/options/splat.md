# Splat and Renderer Options

Options for photorealistic Gaussian-splat scene assets and the Lux renderer. `SplatOptions` places a `.ply` or `.spz`
Gaussian splat directly inside `SceneOptions` (rendered natively inside Lux on any `EdenConfig`, `EdenRLConfig`, or
`EdenMimicConfig`). `LuxRendererOptions` and `LuxLightOptions` configure the scene's renderer, lighting, and splat
rendering/tuning knobs (`splat_ray_traced`, `splat_shadows`, `splat_cache`, `env_map="splats"`). The
[sensors and rendering guide](../../guides/sensors-and-rendering.md) explains Lux's looks and options, and the
[scenes guide](../../guides/scenes-and-terrains.md) covers real-to-sim splat scenes.

```python
from eden.options.renderer import LuxRendererOptions
from eden.options.splat import SplatOptions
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
