File Formats
============

* Placeholders '[...]' need to be replaced by the respective properties.
* Placeholders '<...>' can be replaced by the respective properties or they can be left out.

Element-Embracing Atom-Centered Symmetry Functions (eeACSFs)
------------------------------------------------------------

First line: cutoff radius

.. code-block::

   [R_c/a_0]

Following lines: radial eeACSF

.. code-block::

   1 [H_type_j] [eta(/a_0^-2)] <I_type_j>

or angular eeACSF

.. code-block::

   2 [H_type_jk] [eta(/a_0^-2)] [lambda] [zeta] [xi] <I_type_jk>

Atom-Centered Symmetry Functions (ACSFs)
----------------------------------------

First line: cutoff radius

.. code-block::

   [R_c/a_0]

Following lines: radial ACSF

.. code-block::

   1 [eta(/a_0^-2)]

or angular ACSF

.. code-block::

   2 [eta(/a_0^-2)] [lambda] [zeta] [xi]

Parameters
==========

H_type_j

* type: integer
* 0: h = 1
* 1: h = n
* 2: h = m
* 3: h = d
* 4: h = overline(n)
* 5: h = overline(m)
* 6: h = overline(d)

H_type_jk

* type: integer
* 0: h = 1, gamma = 1
* 1: h = n, gamma = 1
* 2: h = m, gamma = 1
* 3: h = d, gamma = 1
* 4: h = overline(n), gamma = 1
* 5: h = overline(m), gamma = 1
* 6: h = overline(d), gamma = 1
* 7: h = n, gamma = -1
* 8: h = m, gamma = -1
* 9: h = d, gamma = -1
* 10: h = overline(n), gamma = -1
* 11: h = overline(m), gamma = -1
* 12: h = overline(d), gamma = -1

eta

* type: float
* for descriptor radial type 'bump': eta > 0.0 (unit: unitless)
* for descriptor radial type 'gaussian_bump' and 'gaussian_cos': eta >= 0.0 a_0^-2 (unit: a_0^-2)

lambda

* type: integer
* for descriptor angular type 'bump': lambda = 0 or 1
* for descriptor angular type 'cos' and 'cos_int': lambda = -1 or 1

zeta

* type: integer
* for descriptor angular type 'bump': not applied
* for descriptor angular type 'cos' and 'cos_int': zeta >= 1

xi

* type: float
* for descriptor angular type 'bump': xi > 0
* for descriptor angular type 'cos': xi >= 1
* for descriptor angular type 'cos_int': not applied

I_type_j

* type: integer
* 0: I = t^Q
* 1: I = t^E

I_type_jk

* type: integer
* 0: I = t^Q * t^Q
* 1: I = t^Q * t^E + t^E * t^Q
* 2: I = t^E * t^E
