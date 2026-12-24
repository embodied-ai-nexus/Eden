# Acoustics

Modal vibration and acoustic rendering for 3D mesh assets, FEM surfaces, cavities, and string bridge forces. See the
[vibrating asset regions guide](../../guides/vibration-regions.md), the
[3D instruments and cavities guide](../../guides/resonance.md), and the
[vibrating strings guide](../../guides/vibration.md).

```python
from eden.extensions.acoustics import Asset, Region, RigidVibration, write_wav
```

## 3D asset regions and Genesis coupling

::: eden.extensions.acoustics.regions
    options:
      show_root_heading: false

::: eden.extensions.acoustics.coupling
    options:
      show_root_heading: false

## FEM surfaces, cavities and impacts

::: eden.extensions.acoustics.surfaces
    options:
      show_root_heading: false

::: eden.extensions.acoustics.body
    options:
      show_root_heading: false

::: eden.extensions.acoustics.impact
    options:
      show_root_heading: false

## String bridge audio

::: eden.extensions.acoustics.bridge
    options:
      show_root_heading: false

## See also

- [Vibrating asset regions on Genesis links](../../guides/vibration-regions.md)
- [3D instruments, soundboards and cavities](../../guides/resonance.md)
- [Vibrating strings and bridge audio](../../guides/vibration.md)
- [Engine API](../engine.md#vibration)
