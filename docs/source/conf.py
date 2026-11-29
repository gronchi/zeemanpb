import os
import sys

sys.path.insert(0, os.path.abspath("../.."))
import zeemanpb  # noqa: E402

# ── Project information ───────────────────────────────────────────────────────
project = "zeemanpb"
copyright = "2026, G. Ronchi"
author = "G. Ronchi"
release = zeemanpb.__version__
version = release

# ── Extensions ────────────────────────────────────────────────────────────────
extensions = [
    "sphinx.ext.autodoc",        # pull docstrings
    "sphinx.ext.napoleon",       # NumPy-style docstrings
    "sphinx.ext.viewcode",       # [source] links
    "sphinx.ext.mathjax",        # LaTeX math in RST
    "sphinx.ext.intersphinx",    # cross-links to Python / NumPy / SciPy
    "sphinx_rtd_theme",          # Read the Docs HTML theme
]

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_mock_imports = ["matplotlib", "numexpr", "pywigxjpf"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

# numpydoc type words in the docstrings that are not cross-reference targets
nitpick_ignore = [("py:class", name) for name in (
    "optional", "ndarray", "array_like", "path-like", "sequence", "iterable")]
nitpick_ignore_regex = [("py:class", r'\{?"[a-z]+"\}?')]       # literal choices: {"auto", "split"}


def _resolve_reexported(app, env, node, contnode):
    """Resolve ``zeemanpb.Name`` and bare ``Name`` to the module that defines ``Name``.

    The package re-exports its main names, but autodoc documents them in their modules.
    """
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    parts = target.removeprefix("zeemanpb.").split(".")
    obj = getattr(zeemanpb, parts[0], None)
    module = getattr(obj, "__module__", None)
    if not module or not module.startswith("zeemanpb.") or module.endswith("._engine"):
        return None
    new = ".".join([module] + parts)
    if new == target:
        return None
    return env.get_domain("py").resolve_xref(env, node["refdoc"], app.builder, node["reftype"],
                                             new, node, contnode)


def setup(app):
    app.connect("missing-reference", _resolve_reexported)

# ── HTML output ───────────────────────────────────────────────────────────────
html_theme = "sphinx_rtd_theme"
html_title = "zeemanpb"
html_static_path = ["_static"]
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 3,
    "sticky_navigation": True,
}

