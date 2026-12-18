---
"@noiselang/core": patch
---

Conditional queries, `rand::rotation` and `corr` of a vector are faster on the CPU: the moments reducers, the Gram–Schmidt dot products and the correlation matrix's cross-moments now use Rust 1.98's algebraic float operators, which let the compiler vectorize a sum (`P(A | C)` 1.15×, `rotation(64)` 2.3×, `corr` of 64 elements 4×). Estimates are unchanged to their reported precision. Building from source now needs Rust 1.98 or newer.
