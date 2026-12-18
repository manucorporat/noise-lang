---
"@noiselang/core": patch
---

Programs run faster in the browser: the kernel the engine generates for each program is now written in WebAssembly SIMD, four samples per instruction. Across the 32 example programs the speedup is 1.44× on average and up to 5×, with none slower, and the results are bit-identical to before. Browsers without WebAssembly SIMD (before Chrome 91, Firefox 89 and Safari 16.4) no longer get a generated kernel: they run the same programs through the interpreter, with the same results, slower.
