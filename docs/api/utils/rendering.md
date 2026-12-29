# Rendering Utilities

Background shadow transfer that darkens a composited backdrop image (`BackgroundImageComposite`) where the simulation
casts a shadow. Gaussian-splat scenes are rendered directly by Lux (`eden.entities.lux_wrapper`) with native depth
occlusion and shadow casting. The [sensors and rendering guide](../../guides/sensors-and-rendering.md) explains when
each is used.

## Background shadows

::: eden.utils.background_shadows
    options:
      show_root_heading: false

## See also

- [Splat and renderer options](../options/splat.md)
- [Cameras and overlays](../entities.md#cameras)
