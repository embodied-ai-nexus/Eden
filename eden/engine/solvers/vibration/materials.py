"""Isotropic thin-sheet material models and alloy presets for vibrating plates, cymbals, and shells."""

from dataclasses import dataclass

import numpy as np

from eden.engine.solvers.vibration.solver import SAMPLE_RATE
from eden.engine.solvers.vibration.surfaces import _positive


@dataclass(frozen=True)
class SheetMaterial:
    """Physical thin-sheet material in SI units for modal plate bending and acoustic radiation.

    Attributes
    ----------
    name : str
        Human-readable material identifier.
    young_modulus : float
        Young's modulus ``E`` in Pa.
    poisson : float
        Poisson's ratio ``nu`` in ``[0, 0.5)``.
    density : float
        Bulk volumetric density ``rho`` in kg/m³.
    damping : float
        Characteristic internal modal damping ratio ``zeta`` in ``(0, 1)``.
    contact_stiffness : float
        Effective Hertz contact stiffness in N/m^(3/2) for a drumstick/mallet strike.
    shimmer : float
        High-frequency geometric nonlinear (von Karman) shimmer weight (``0`` disables).
    shimmer_band_hz : tuple[float, float]
        ``(low_hz, high_hz)`` band for nonlinear high-frequency plate shimmer.
    shimmer_attack_ms : float
        Nonlinear energy-cascade bloom time constant in milliseconds.
    unbaffled : bool
        If True, apply free-air dipole roll-off below the patch's edge-diffraction cutoff.
    """

    name: str
    young_modulus: float
    poisson: float
    density: float
    damping: float = 0.002
    contact_stiffness: float = 2.5e7
    shimmer: float = 0.0
    shimmer_band_hz: tuple[float, float] = (2400.0, 14500.0)
    shimmer_attack_ms: float = 18.0
    unbaffled: bool = False

    def __post_init__(self):
        _positive(
            young_modulus=self.young_modulus,
            density=self.density,
            contact_stiffness=self.contact_stiffness,
            shimmer_attack_ms=self.shimmer_attack_ms,
        )
        if not np.isfinite(self.poisson) or not 0.0 <= self.poisson < 0.5:
            raise ValueError(f"Expected Poisson's ratio in [0, 0.5), got {self.poisson!r}.")
        if not np.isfinite(self.damping) or not 0.0 < self.damping < 1.0:
            raise ValueError(f"Expected modal damping ratio in (0, 1), got {self.damping!r}.")
        if not np.isfinite(self.shimmer) or self.shimmer < 0.0:
            raise ValueError(f"Expected finite nonnegative shimmer weight, got {self.shimmer!r}.")
        if len(self.shimmer_band_hz) != 2:
            raise ValueError(f"Expected (low_hz, high_hz) shimmer band, got {self.shimmer_band_hz!r}.")
        lo, hi = self.shimmer_band_hz
        nyquist = 0.5 * SAMPLE_RATE
        if not np.isfinite([lo, hi]).all() or not 0.0 < lo < hi < nyquist:
            raise ValueError(
                f"Expected shimmer_band_hz with 0 < low < high < {nyquist:.0f} Hz, got {self.shimmer_band_hz!r}."
            )

    @property
    def wave_speed(self) -> float:
        """Quasi-longitudinal thin-plate wave speed ``sqrt(E / (rho * (1 - nu^2)))`` in m/s."""
        return float(np.sqrt(self.young_modulus / (self.density * (1.0 - self.poisson**2))))

    def plate_rigidity(self, thickness: float) -> float:
        """Kirchhoff flexural rigidity ``D = E h^3 / (12 (1 - nu^2))`` in N·m for thickness ``h`` (m)."""
        _positive(thickness=thickness)
        return float(self.young_modulus * thickness**3 / (12.0 * (1.0 - self.poisson**2)))

    def areal_density(self, thickness: float) -> float:
        """Surface mass density ``mu = rho * h`` in kg/m² for thickness ``h`` (m)."""
        _positive(thickness=thickness)
        return float(self.density * thickness)

    def hertz_stiffness(
        self,
        tip_radius: float,
        *,
        tip_modulus: float = 1.2e9,
        tip_poisson: float = 0.35,
    ) -> float:
        """Hertz contact stiffness ``(4/3) E* sqrt(R)`` in N/m^(3/2) against a spherical striker tip.

        The default ``tip_modulus=1.2 GPa`` reflects the transverse cross-grain stiffness of a
        hardwood drumstick tip; pass a larger modulus for steel/nylon or smaller for felt mallets.
        """
        _positive(tip_radius=tip_radius, tip_modulus=tip_modulus)
        if not np.isfinite(tip_poisson) or not 0.0 <= tip_poisson < 0.5:
            raise ValueError(f"Expected tip_poisson in [0, 0.5), got {tip_poisson!r}.")
        inv_e = (1.0 - self.poisson**2) / self.young_modulus + (1.0 - tip_poisson**2) / tip_modulus
        return float((4.0 / 3.0) * (1.0 / inv_e) * np.sqrt(tip_radius))

    @classmethod
    def cu_zn(
        cls,
        copper_fraction: float,
        *,
        damping: float | None = None,
        shimmer: float = 0.85,
        shimmer_attack_ms: float = 22.0,
        unbaffled: bool = True,
    ) -> "SheetMaterial":
        """Construct a Cu-Zn brass alloy sheet material from copper mass fraction in ``[0.55, 1.0]``.

        Matches published C28000 (60/40), C27200/CuZn37 (63/37), C26000 (70/30), C23000 (85/15),
        and pure copper properties:
        - 62.5% Cu / 37.5% Zn (yellow brass): ``E ≈ 107 GPa, rho ≈ 8440 kg/m³, nu = 0.34``
        - 70% Cu / 30% Zn (cartridge brass): ``E ≈ 110 GPa, rho ≈ 8530 kg/m³, nu = 0.34``
        - 85% Cu / 15% Zn (red brass): ``E ≈ 115 GPa, rho ≈ 8750 kg/m³, nu = 0.34``
        """
        if not np.isfinite(copper_fraction) or not 0.55 <= copper_fraction <= 1.0:
            raise ValueError(
                f"Expected copper_fraction in [0.55, 1.0] for Cu-Zn brass alloys, got {copper_fraction!r}."
            )
        cu = float(copper_fraction)
        zn = 1.0 - cu
        # Piecewise-linear interpolation anchored to standard Cu-Zn brass handbook values
        cu_pts = np.array([0.55, 0.60, 0.63, 0.70, 0.85, 1.00])
        e_gpa = np.interp(cu, cu_pts, [103.0, 105.0, 107.0, 110.0, 115.0, 117.0])
        rho = np.interp(cu, cu_pts, [8320.0, 8390.0, 8440.0, 8530.0, 8750.0, 8960.0])
        # Higher zinc yellow brasses (CuZn37/40) are slightly drier/brighter than copper-rich red brass
        zeta = float(np.interp(cu, [0.55, 0.63, 0.70, 0.85, 1.00], [0.0020, 0.0018, 0.0015, 0.0013, 0.0022]))
        if damping is not None:
            zeta = float(damping)
        band_lo = float(np.interp(cu, [0.55, 0.63, 0.85, 1.00], [2500.0, 2400.0, 2000.0, 1800.0]))
        band_hi = float(np.interp(cu, [0.55, 0.63, 0.85, 1.00], [15000.0, 14500.0, 13200.0, 12000.0]))
        pct_cu, pct_zn = round(cu * 100.0, 1), round(zn * 100.0, 1)
        return cls(
            name=f"cu{pct_cu:g}_zn{pct_zn:g}",
            young_modulus=float(e_gpa * 1.0e9),
            poisson=0.34,
            density=float(rho),
            damping=zeta,
            contact_stiffness=2.5e7,
            shimmer=shimmer,
            shimmer_band_hz=(band_lo, band_hi),
            shimmer_attack_ms=shimmer_attack_ms,
            unbaffled=unbaffled,
        )


SHEET_MATERIALS: dict[str, SheetMaterial] = {
    "brass_cuzn37": SheetMaterial(
        name="brass_cuzn37",
        young_modulus=107.0e9,
        poisson=0.34,
        density=8440.0,
        damping=0.0018,
        contact_stiffness=2.5e7,
        shimmer=0.85,
        shimmer_band_hz=(2400.0, 14500.0),
        shimmer_attack_ms=22.0,
        unbaffled=True,
    ),
    "bronze_b20": SheetMaterial(
        name="bronze_b20",
        young_modulus=102.0e9,
        poisson=0.34,
        density=8750.0,
        damping=0.00095,
        contact_stiffness=2.4e7,
        shimmer=0.95,
        shimmer_band_hz=(1800.0, 13200.0),
        shimmer_attack_ms=28.0,
        unbaffled=True,
    ),
    "bronze_b8": SheetMaterial(
        name="bronze_b8",
        young_modulus=112.0e9,
        poisson=0.34,
        density=8800.0,
        damping=0.0013,
        contact_stiffness=2.6e7,
        shimmer=0.90,
        shimmer_band_hz=(2200.0, 15000.0),
        shimmer_attack_ms=24.0,
        unbaffled=True,
    ),
    "steel": SheetMaterial(
        name="steel",
        young_modulus=200.0e9,
        poisson=0.30,
        density=7850.0,
        damping=0.0007,
        contact_stiffness=3.2e7,
        shimmer=0.65,
        shimmer_band_hz=(2800.0, 16000.0),
        shimmer_attack_ms=16.0,
        unbaffled=True,
    ),
    "aluminum": SheetMaterial(
        name="aluminum",
        young_modulus=69.0e9,
        poisson=0.33,
        density=2700.0,
        damping=0.0015,
        contact_stiffness=2.0e7,
        shimmer=0.55,
        shimmer_band_hz=(2600.0, 14000.0),
        shimmer_attack_ms=15.0,
        unbaffled=True,
    ),
    "titanium": SheetMaterial(
        name="titanium",
        young_modulus=114.0e9,
        poisson=0.34,
        density=4430.0,
        damping=0.0010,
        contact_stiffness=2.8e7,
        shimmer=0.75,
        shimmer_band_hz=(3000.0, 16500.0),
        shimmer_attack_ms=18.0,
        unbaffled=True,
    ),
    "spruce": SheetMaterial(
        name="spruce",
        young_modulus=11.0e9,
        poisson=0.37,
        density=450.0,
        damping=0.006,
        contact_stiffness=4.0e6,
        shimmer=0.0,
        shimmer_band_hz=(1500.0, 8000.0),
        shimmer_attack_ms=10.0,
        unbaffled=False,
    ),
}

_ALIASES: dict[str, str] = {
    "brass": "brass_cuzn37",
    "cuzn37": "brass_cuzn37",
    "b20": "bronze_b20",
    "bell_bronze": "bronze_b20",
    "b8": "bronze_b8",
    "cusn8": "bronze_b8",
}


def get_sheet_material(name: str | SheetMaterial) -> SheetMaterial:
    """Resolve a :class:`SheetMaterial` by preset name or alias (case-insensitive)."""
    if isinstance(name, SheetMaterial):
        return name
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"Expected a SheetMaterial or preset name string, got {type(name).__name__}.")
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in SHEET_MATERIALS:
        available = ", ".join(sorted(SHEET_MATERIALS))
        aliases = ", ".join(sorted(_ALIASES))
        raise ValueError(
            f"Unknown sheet material {name!r}. Available presets: {available} (aliases: {aliases}), "
            f"or build a custom alloy with SheetMaterial(...) or SheetMaterial.cu_zn(copper_fraction)."
        )
    return SHEET_MATERIALS[key]


@dataclass(frozen=True)
class MembraneMaterial:
    """Tensioned drumhead / membrane material in SI units with shell and snare-wire acoustics.

    Attributes
    ----------
    name : str
        Human-readable material identifier.
    density : float
        Bulk film density ``rho`` in kg/m³ (e.g. ``1390`` for PET Mylar, ``1150`` for calfskin).
    thickness : float
        Film thickness ``h`` in metres (e.g. ``0.00025`` for 10-mil single-ply, ``0.00035`` two-ply).
    young_modulus : float
        Film Young's modulus ``E`` in Pa (gives realistic flexural stiffness alongside tension).
    poisson : float
        Poisson's ratio ``nu`` in ``[0, 0.5)``.
    damping : float
        Base modal damping ratio ``zeta`` in ``(0, 1)``.
    pitch_drop : float
        Nonlinear large-amplitude tension-relaxation pitch glide fraction (``>= 0``).
    pitch_tau_s : float
        Tension-relaxation time constant in seconds.
    hf_rolloff_hz : float
        Viscoelastic upper-mode roll-off frequency in Hz.
    attack_band_hz : tuple[float, float]
        Beater / stick contact transient band ``(low_hz, high_hz)`` in Hz.
    attack_gain : float
        Relative beater / stick transient weight (``>= 0``).
    snare_wires : float
        Resonant-head steel snare-wire strainer coupling weight (``0`` disables).
    shell_boost : float
        Wooden/metal shell cavity harmonic warmth weight (``>= 0``).
    """

    name: str
    density: float
    thickness: float
    young_modulus: float = 4.5e9
    poisson: float = 0.38
    damping: float = 0.012
    pitch_drop: float = 0.18
    pitch_tau_s: float = 0.036
    hf_rolloff_hz: float = 3800.0
    attack_band_hz: tuple[float, float] = (1400.0, 4800.0)
    attack_gain: float = 0.36
    snare_wires: float = 0.0
    shell_boost: float = 0.28

    def __post_init__(self):
        _positive(
            density=self.density,
            thickness=self.thickness,
            young_modulus=self.young_modulus,
            pitch_tau_s=self.pitch_tau_s,
            hf_rolloff_hz=self.hf_rolloff_hz,
        )
        if not np.isfinite(self.poisson) or not 0.0 <= self.poisson < 0.5:
            raise ValueError(f"Expected Poisson's ratio in [0, 0.5), got {self.poisson!r}.")
        if not np.isfinite(self.damping) or not 0.0 < self.damping < 1.0:
            raise ValueError(f"Expected modal damping ratio in (0, 1), got {self.damping!r}.")
        for field_name in ("pitch_drop", "attack_gain", "snare_wires", "shell_boost"):
            val = getattr(self, field_name)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Expected finite nonnegative {field_name}, got {val!r}.")
        if len(self.attack_band_hz) != 2:
            raise ValueError(f"Expected (low_hz, high_hz) attack_band_hz, got {self.attack_band_hz!r}.")
        lo, hi = self.attack_band_hz
        nyquist = 0.5 * SAMPLE_RATE
        if not np.isfinite([lo, hi]).all() or not 0.0 < lo < hi < nyquist:
            raise ValueError(
                f"Expected attack_band_hz with 0 < low < high < {nyquist:.0f} Hz, got {self.attack_band_hz!r}."
            )

    @property
    def areal_density(self) -> float:
        """Surface mass density ``mu = rho * h`` in kg/m²."""
        return float(self.density * self.thickness)

    @property
    def plate_rigidity(self) -> float:
        """Small film bending stiffness ``D = E h^3 / (12 (1 - nu^2))`` in N·m."""
        return float(self.young_modulus * self.thickness**3 / (12.0 * (1.0 - self.poisson**2)))


MEMBRANE_MATERIALS: dict[str, MembraneMaterial] = {
    "mylar_coated": MembraneMaterial(
        name="mylar_coated",
        density=1390.0,
        thickness=0.00025,
        young_modulus=4.5e9,
        poisson=0.38,
        damping=0.012,
        pitch_drop=0.18,
        pitch_tau_s=0.036,
        hf_rolloff_hz=3600.0,
        attack_band_hz=(1400.0, 4600.0),
        attack_gain=0.38,
        snare_wires=0.0,
        shell_boost=0.28,
    ),
    "mylar_clear": MembraneMaterial(
        name="mylar_clear",
        density=1390.0,
        thickness=0.00025,
        young_modulus=4.8e9,
        poisson=0.38,
        damping=0.0095,
        pitch_drop=0.16,
        pitch_tau_s=0.032,
        hf_rolloff_hz=5200.0,
        attack_band_hz=(1800.0, 6200.0),
        attack_gain=0.48,
        snare_wires=0.0,
        shell_boost=0.24,
    ),
    "mylar_2ply": MembraneMaterial(
        name="mylar_2ply",
        density=1390.0,
        thickness=0.00035,
        young_modulus=4.5e9,
        poisson=0.38,
        damping=0.018,
        pitch_drop=0.24,
        pitch_tau_s=0.032,
        hf_rolloff_hz=2800.0,
        attack_band_hz=(1500.0, 4200.0),
        attack_gain=0.40,
        snare_wires=0.0,
        shell_boost=0.32,
    ),
    "calfskin": MembraneMaterial(
        name="calfskin",
        density=1150.0,
        thickness=0.00030,
        young_modulus=2.2e9,
        poisson=0.40,
        damping=0.015,
        pitch_drop=0.14,
        pitch_tau_s=0.045,
        hf_rolloff_hz=2400.0,
        attack_band_hz=(900.0, 3200.0),
        attack_gain=0.28,
        snare_wires=0.0,
        shell_boost=0.35,
    ),
}

_MEMBRANE_ALIASES: dict[str, str] = {
    "coated": "mylar_coated",
    "ambassador": "mylar_coated",
    "clear": "mylar_clear",
    "2ply": "mylar_2ply",
    "emperor": "mylar_2ply",
    "pinstripe": "mylar_2ply",
    "skin": "calfskin",
    "vintage": "calfskin",
}


def get_membrane_material(name: str | MembraneMaterial) -> MembraneMaterial:
    """Resolve a :class:`MembraneMaterial` by preset name or alias (case-insensitive)."""
    if isinstance(name, MembraneMaterial):
        return name
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"Expected a MembraneMaterial or preset name string, got {type(name).__name__}.")
    key = name.strip().lower()
    key = _MEMBRANE_ALIASES.get(key, key)
    if key not in MEMBRANE_MATERIALS:
        available = ", ".join(sorted(MEMBRANE_MATERIALS))
        aliases = ", ".join(sorted(_MEMBRANE_ALIASES))
        raise ValueError(
            f"Unknown membrane material {name!r}. Available presets: {available} (aliases: {aliases}), "
            f"or construct a custom drumhead with MembraneMaterial(...)."
        )
    return MEMBRANE_MATERIALS[key]
