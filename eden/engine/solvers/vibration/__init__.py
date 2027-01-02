"""High-rate string vibration, FEM surfaces/cavities, 3D vibrating patches, and audio rendering."""

from .body import Cavity, Modes, Response, modal_transition, render_body, solve_modes
from .bowed import (
    BOWED_INSTRUMENTS,
    BowContact,
    BowedInstrumentSpec,
    BowedStringSolver,
    BowedStringSpec,
    FingerContact,
    get_bowed_instrument,
)
from .bridge import render_bridge, write_wav
from .impact import Strike, strike
from .materials import (
    MEMBRANE_MATERIALS,
    SHEET_MATERIALS,
    MembraneMaterial,
    SheetMaterial,
    get_membrane_material,
    get_sheet_material,
)
from .percussion import (
    MALLET_MATERIALS,
    TUNED_PERCUSSION,
    BarDamper,
    MalletMaterial,
    PercussionStrike,
    TunedPercussionSolver,
    TunedPercussionSpec,
    get_mallet_material,
    get_tuned_percussion,
    timoshenko_bar_modes,
)
from .regions import Asset, Patch, Region
from .solver import SAMPLE_RATE, LinkTip, String, StringTrace, VibrationSolver
from .surfaces import Surface, drumhead, mesh_plate, soundboard
from .wind import WIND_INSTRUMENTS, AeroFlowState, WindInstrumentSolver, WindSpec, get_wind_spec

__all__ = [
    "BOWED_INSTRUMENTS",
    "MALLET_MATERIALS",
    "MEMBRANE_MATERIALS",
    "SAMPLE_RATE",
    "SHEET_MATERIALS",
    "TUNED_PERCUSSION",
    "WIND_INSTRUMENTS",
    "AeroFlowState",
    "Asset",
    "BarDamper",
    "BowContact",
    "BowedInstrumentSpec",
    "BowedStringSolver",
    "BowedStringSpec",
    "Cavity",
    "FingerContact",
    "LinkTip",
    "MalletMaterial",
    "MembraneMaterial",
    "Modes",
    "Patch",
    "PercussionStrike",
    "Region",
    "Response",
    "SheetMaterial",
    "Strike",
    "String",
    "StringTrace",
    "Surface",
    "TunedPercussionSolver",
    "TunedPercussionSpec",
    "VibrationSolver",
    "WindInstrumentSolver",
    "WindSpec",
    "drumhead",
    "get_bowed_instrument",
    "get_mallet_material",
    "get_membrane_material",
    "get_sheet_material",
    "get_tuned_percussion",
    "get_wind_spec",
    "mesh_plate",
    "modal_transition",
    "render_body",
    "render_bridge",
    "solve_modes",
    "soundboard",
    "strike",
    "timoshenko_bar_modes",
    "write_wav",
]
