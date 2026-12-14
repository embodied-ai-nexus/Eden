"""Tests for ``eden/resources/examples_catalog.json``: it is current, ships in the wheel, and round-trips."""

from __future__ import annotations

import json
import tomllib
from fnmatch import fnmatch
from pathlib import Path

import eden
from eden.utils.examples_catalog import (
    CATALOG_RESOURCE,
    REPO_ROOT,
    ExampleCatalog,
    ExampleSpec,
    render_catalog_json,
)


def test_the_checked_in_examples_catalog_is_current():
    assert CATALOG_RESOURCE.exists(), (
        f"{CATALOG_RESOURCE} is missing — run: uv run python -m eden.utils.examples_catalog"
    )
    live = ExampleCatalog()
    assert live.source == "filesystem"
    expected = render_catalog_json(live.specs())
    assert CATALOG_RESOURCE.read_text(encoding="utf-8") == expected, (
        f"{CATALOG_RESOURCE.relative_to(REPO_ROOT)} is stale — run: uv run python -m eden.utils.examples_catalog"
    )


def test_the_examples_catalog_is_packaged_for_the_wheel():
    """Shipped in ``[tool.setuptools.package-data]``, so wheel installs carry the bundled index."""
    eden_pkg = Path(eden.__file__).resolve().parent
    resource = CATALOG_RESOURCE.resolve()
    assert resource.is_relative_to(eden_pkg), f"{resource} is outside the eden package"

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
    owning_pkg = ".".join(["eden", *resource.relative_to(eden_pkg).parent.parts])
    patterns = [*package_data.get("*", []), *package_data.get(owning_pkg, [])]
    assert any(fnmatch(resource.name, pat) for pat in patterns), (
        f"[tool.setuptools.package-data] ships no pattern for '{owning_pkg}' matching {resource.name}"
    )


def test_bundled_records_round_trip_to_live_specs():
    live = {s.key: s for s in ExampleCatalog().specs()}
    raw = json.loads(CATALOG_RESOURCE.read_text(encoding="utf-8"))
    loaded = {spec.key: spec for spec in (ExampleSpec.from_dict(r) for r in raw)}
    assert loaded == live
