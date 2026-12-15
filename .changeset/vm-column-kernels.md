---
"@noiselang/core": patch
---

The CPU interpreter is 2–6× faster on most programs, with bit-identical results. The VM's elementwise instructions now dispatch once per 1024-lane column instead of once per lane, so arithmetic, comparisons, `sin`/`cos` and `select` vectorize (`poly_deep` 6.5×, `sin`/`cos` 7.4×, `pi` 2.3×); the Box–Muller fill is branch-free (`normal` draws 2.8×); and conditional queries (`P(A | C)`, `E(X | C)`) no longer branch per lane (up to 3.9×).
