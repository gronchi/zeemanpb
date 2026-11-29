"""Build the standalone manual (docs/manual.pdf) with pdfLaTeX.

The auxiliary files go to a temporary directory, removed afterwards; pass
``--keep DIR`` to keep them (e.g. to inspect the full LaTeX log).
"""

import argparse
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

DOCS = Path(__file__).resolve().parent


def package_version():
    """Version of the checkout: from the git tags (setuptools-scm), else the installed package."""
    try:
        from setuptools_scm import get_version
        return get_version(root=str(DOCS.parent), fallback_version="0.0.0")
    except Exception:
        try:
            from importlib.metadata import version
            return version("zeemanpb")
        except Exception:
            return "(development)"


def _compile(output: Path):
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise SystemExit("Required executable not found: pdflatex")
    environment = os.environ.copy()
    environment["MIKTEX_CORE_USERLOGDIRECTORY"] = str(output)
    version = subprocess.run(
        [pdflatex, "--version"], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace", env=environment,
    )
    command = [pdflatex]
    if "MiKTeX-pdfTeX" in version.stdout:
        # Keep this build independent of MiKTeX maintenance and diagnostics.
        command.extend(["--miktex-disable-maintenance", "--miktex-disable-diagnose"])
    command.extend([
        "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
        f"-output-directory={output}", "-jobname=manual",
        r"\def\zpbversion{%s}\input{manual.tex}" % re.sub(r"[^0-9A-Za-z.+-]", "", package_version()),
    ])
    for _ in range(3):
        result = subprocess.run(
            command, cwd=DOCS, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace", env=environment,
        )
        if result.returncode:
            print(result.stdout)
            raise SystemExit(result.returncode)

    log = (output / "manual.log").read_text(errors="replace")
    if "undefined references" in log or "Rerun to get" in log:
        raise SystemExit("Unresolved LaTeX references.")
    for line in log.splitlines():
        if "Warning:" in line or "Overfull" in line:
            print(line)

    shutil.copyfile(output / "manual.pdf", DOCS / "manual.pdf")
    print(f"Built {DOCS / 'manual.pdf'} (version {package_version()})")


def build(keep=None):
    if keep is not None:
        keep = Path(keep)
        keep.mkdir(parents=True, exist_ok=True)
        _compile(keep.resolve())
        return
    with tempfile.TemporaryDirectory(prefix="zeemanpb-manual-") as tmp:
        _compile(Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", metavar="DIR", help="keep the LaTeX auxiliary files in DIR")
    build(parser.parse_args().keep)
