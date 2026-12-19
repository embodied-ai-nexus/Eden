"""Bundle the workflow files selected by MANIFEST.in without maintaining a second copy."""

from pathlib import Path

from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Preserve checkout-relative references inside the wheel's read-only workflow bundle."""

    def run(self):
        super().run()
        if self.editable_mode:
            return
        root = Path(self.build_lib) / "eden/resources/workflows"
        for filename in self.get_finalized_command("egg_info").filelist.files:
            source = Path(filename)
            if source.parts[0] in {".agents", "docs", "examples"}:
                target = root / source
                self.mkpath(str(target.parent))
                self.copy_file(filename, str(target))
