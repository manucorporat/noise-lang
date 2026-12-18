---
"@noiselang/core": patch
---

`normal` and `exponential` draws are 1.3–1.5× faster in native builds (the CLI): their fills, and `rand::rotation`'s Gaussian seed, use Rust's algebraic float operators, so the polynomial steps fuse into FMAs. A native draw now matches the reference stream to within a few f32 ULPs rather than bit for bit; estimates are unchanged to their reported precision. The browser (wasm32) is unchanged and stays bit-identical to the emitted kernels.
