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
from .regions import Asset, Patch, Region
from .solver import SAMPLE_RATE, LinkTip, String, StringTrace, VibrationSolver
from .surfaces import Surface, drumhead, mesh_plate, soundboard

__all__ = [
    "BOWED_INSTRUMENTS",
    "MEMBRANE_MATERIALS",
    "SAMPLE_RATE",
    "SHEET_MATERIALS",
    "Asset",
    "BowContact",
    "BowedInstrumentSpec",
    "BowedStringSolver",
    "BowedStringSpec",
    "Cavity",
    "FingerContact",
    "LinkTip",
    "MembraneMaterial",
    "Modes",
    "Patch",
    "Region",
    "Response",
    "SheetMaterial",
    "Strike",
    "String",
    "StringTrace",
    "Surface",
    "VibrationSolver",
    "drumhead",
    "get_bowed_instrument",
    "get_membrane_material",
    "get_sheet_material",
    "mesh_plate",
    "modal_transition",
    "render_body",
    "render_bridge",
    "solve_modes",
    "soundboard",
    "strike",
    "write_wav",
]
