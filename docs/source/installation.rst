Installation
============

Requirements
------------

- Python ≥ 3.9
- NumPy ≥ 1.24
- SciPy ≥ 1.10

Optional extras:

- ``plot``: Matplotlib, for the examples;
- ``fast``: numexpr, multithreaded exponentials for faster profiles;
- ``wigner``: pywigxjpf, exact Wigner symbols in C (no Windows wheels; see below);
- ``test``: pytest.

Install
-------

From the source folder:

.. code-block:: bash

    pip install .                    # needs numpy and scipy
    pip install -e ".[test]"         # editable, for development, with pytest
    pip install ".[plot,fast]"       # matplotlib (examples); numexpr (faster profiles)
    pip install ".[wigner]"          # exact Wigner symbols in C

The package is configured by ``pyproject.toml`` alone (setuptools build backend).

pywigxjpf on Windows
--------------------

pywigxjpf has no Windows wheels. It builds with the Microsoft C++ Build Tools once
one missing define is supplied:

.. code-block:: powershell

    $env:CL = "/DTRAIL_ARRAY_EMPTY"
    pip install --no-build-isolation pywigxjpf      # needs numpy, cffi and pycparser
    python -c "from zeemanpb import angular; print(angular.BACKEND)"   # prints pywigxjpf

Without it the package uses exact Racah sums in Python; both agree to rounding of the
final double, and the symbols are cached, so the gain shows only in the first
calculation of a line.

Documentation
-------------

.. code-block:: bash

    pip install -r docs/requirements.txt
    sphinx-build -M html docs/source docs/build     # or: make html / make.bat html in docs/
    python docs/build_manual.py                     # the PDF manual (needs pdflatex)

Tests
-----

.. code-block:: bash

    python -m pytest

See :doc:`testing`.
