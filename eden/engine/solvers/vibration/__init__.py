"""High-rate string vibration, FEM surfaces/cavities, 3D vibrating patches, and audio rendering."""

from .body import Cavity, Modes, Response, modal_transition, render_body, solve_modes
from .bridge import render_bridge, write_wav
from .impact import Strike, strike
from .regions import Asset, Patch, Region
from .solver import SAMPLE_RATE, LinkTip, String, StringTrace, VibrationSolver
from .surfaces import Surface, drumhead, mesh_plate, soundboard

__all__ = [
    "SAMPLE_RATE",
    "Asset",
    "Cavity",
    "LinkTip",
    "Modes",
    "Patch",
    "Region",
    "Response",
    "Strike",
    "String",
    "StringTrace",
    "Surface",
    "VibrationSolver",
    "drumhead",
    "mesh_plate",
    "modal_transition",
    "render_body",
    "render_bridge",
    "solve_modes",
    "soundboard",
    "strike",
    "write_wav",
]
