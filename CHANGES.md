# Changes

## Version 1.0, 18 December 2026

First public version: the paper and 46 test programs with the outputs of their reference run.

The programs were written during the work on the proofs. For this package they were grouped by part of the text and
given names by topic; each received a header with the public statement numbers it tests, what it checks and what it
does not, and a final `RESULT: PASS` line; statement, section and equation numbers in their comments and printed
lines are the public numbers of version 1.0. Two short tests that were functions of larger programs stand alone
(`jumps/small_jump.py`, `orbits/balancing.py`). In `orbits/angle_checks.py` the part on the rate at equality is left
out (`orbits/rate.py` tests it). In `copies/cost_identity.py` the tolerance of the endpoint comparison is 1e-5, above
the quadrature error (about 5.5e-7). No other logic was changed.
