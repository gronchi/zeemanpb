Angular momentum algebra
========================

Wigner symbols and Clebsch-Gordan coefficients. They use pywigxjpf (exact prime-factor
arithmetic in C) when it is installed and exact Racah sums in Python otherwise; both agree
to rounding of the final double, and the results are cached (see :doc:`../installation`
for building pywigxjpf on Windows).

.. code-block:: python

    from zeemanpb import angular
    angular.BACKEND                 # "pywigxjpf" or "exact"
    angular.set_backend("exact")    # force the Python code ("auto" restores the default)

.. automodule:: zeemanpb.angular
   :members:
   :show-inheritance:
