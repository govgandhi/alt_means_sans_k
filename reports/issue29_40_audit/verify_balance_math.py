"""Check issue 29's algebra with SymPy 1.14.0; run with python3.

The README gives the dimension-independent proof and its assumptions. These
symbolic rectangular matrices check every entry without numerical substitution.
"""

import sympy as sp

u = sp.Matrix(2, 2, sp.symbols("u:4", real=True))
v = sp.Matrix(3, 2, sp.symbols("v:6", real=True))
g = sp.Matrix(2, 3, sp.symbols("g:6", real=True))
eta = sp.Symbol("eta", real=True)
du, dv = -g * v, -g.T * u
flow = u.T * du + du.T * u - v.T * dv - dv.T * v
assert flow.applyfunc(sp.expand) == sp.zeros(2)

next_u, next_v = u + eta * du, v + eta * dv
change = next_u.T * next_u - next_v.T * next_v - (u.T * u - v.T * v)
quadratic = eta**2 * (v.T * g.T * g * v - u.T * g * g.T * u)
assert (change - quadratic).applyfunc(sp.expand) == sp.zeros(2)
print("Gradient-flow conservation and simultaneous-step drift identities verified.")
