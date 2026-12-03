All numbers here are from the run recorded in this file. Ratios are
"time / ours f64 MEASURE `execute`", unless stated otherwise.

### Where FFTW is faster

With a reusable plan on `AlignedBuffer`s (`FftPlan.execute`, FFTW_MEASURE),
FFTW is the fastest double precision option in every workload measured.

- `pocketfft` 0.2.0 is the closest competitor, and also native code. FFTW is
  1.3-3.2× faster. The gaps are smallest at the awkward sizes (prime 1009:
  1.5×, prime 4099 R2C: 1.3×), where both libraries fall back to similar
  algorithms for prime sizes. Most power-of-two and highly composite sizes, 2D,
  and batches show 2-3× (1.5× at 2^20 C2C). In the system build
  (`fftw-3.3.11-sse2-avx`), FFTW runs its generated codelets and size-adaptive
  plans on AVX. pocketfft is a fixed mixed-radix algorithm, and its prebuilt
  library does not contain any 256-bit (ymm) instructions.
- SciPy/NumPy also use pocketfft C++, called from CPython. Small transforms are
  dominated by ~4 µs of Python and allocation overhead per call (n=64: 36×;
  n≈1000: 4-7×). At the largest sizes the ratio is 1.7-2.2× (1024×1024, 2^20
  C2C and R2C), and only ~1.1× for DCT-II n=65536, which is the closest any
  competitor gets. In 2D, SciPy is faster than `pocketfft` from pub.dev (13.6 vs
  16.7 ms at 1024×1024), probably because its multi-dimensional driver
  vectorizes across columns.
- The pure Dart `fftea` is 6-25× slower. Its prime and odd composite paths are
  especially slow (4099 and 30030: ~25×), its `realFft` is a full complex FFT,
  and it has no 2D or batched API. `fft` 0.5.1 is roughly 800-1000× slower, as
  it is a recursive implementation over `List<Complex>` objects.
- Single precision (`FftPlanF32`, which no competitor offers) is 1.3-2× faster
  than our own f64 on large, 2D and batched transforms, due to half the memory
  traffic and twice the SIMD lanes. For small and prime sizes the speed is
  about the same.
- For batches, one `manyC2c` plan for 10,000 × n=64 (0.98 ms) is 1.4× faster
  than a raw FFI loop of 10,000 `fftw_execute_dft` calls on the same plan. It
  is 3.1× faster than the pocketfft loop and 2.7× faster than the batched
  `fft(axis=-1)` of SciPy.

### Wrapper overhead

`FftPlan.execute` is as fast as raw FFI, within noise, for n ≥ 1000. It has a
fixed cost of ~20-30 ns per call (n=64: 118 ns vs 91 ns raw), from argument
checks and `Finalizable` keep-alives. This only matters for tiny transforms,
and for those `manyC2c` batches are the better choice anyway.

### Where FFTW or our API is slower

- FFTW_ESTIMATE plans, especially in 2D. On this machine, ESTIMATE picks bad 2D
  plans. For 256×256 (0.98 ms) and 1024×1024 (34 ms), ours is *slower* than
  pocketfft (0.65 / 16.7 ms) and SciPy (0.56 / 13.6 ms). MEASURE is 3-4× faster
  (0.32 / 8.0 ms). In 1D, ESTIMATE is 1.25-1.6× slower than MEASURE for
  non-power-of-two sizes, 2^20 and the DCTs, and within ~15% for the smaller
  power-of-two sizes.
- Planning. MEASURE planning from empty wisdom takes ~10-150 ms for small
  sizes, 1.4-4 s for 2^16, 4099, 30030 and 2^20 C2C, and 16.5 s for 2^20 R2C.
  Depending on the size, it pays off after roughly 20 executions (1024×1024)
  up to more than a million (R2C 1024). So plan once at startup, or persist the
  wisdom. ESTIMATE planning costs 11 µs to 19 ms.
- The one-shot helpers (`fft1d`, `rfft1d`, `fftNd`, `dct1d`) create and destroy
  an ESTIMATE plan on every call. That costs ~8 µs at n=64, 28-75 µs around
  n=1000, and 3-10× the planned cost at large sizes. The pocketfft equivalent
  (`kiss_fft_alloc` + `kiss_fft` + `free` per call) keeps its twiddles cached
  in native code, and is 2-27× faster than our one-shot path for every C2C size
  (0.29 vs 8.1 µs at n=64; 5.8 vs 28 µs at n=1024; 20 vs 40 ms at 2^20). Our
  one-shot rows already profit from the FFTW wisdom recorded by the previous
  identical call - from truly empty wisdom, ESTIMATE planning is even slower
  (see the planning table).
- `executeList` copies the input into a newly allocated, zero-filled
  `AlignedBuffer`, and the output out of a second one, on every call. The fixed
  cost is ~1.5 µs at n=64 and 5-10 µs around n=1000. At n=1024 that is 11 µs vs
  1.8 µs with `execute`, which is slower than planned pocketfft at 5.7 µs. At
  large sizes it costs 1.8-2.7×, and 7.6× for the 10 MB batch, where page
  faults on the new allocations dominate. Reusing scratch buffers inside the
  plan would remove most of this, which might be a future library improvement.
  Until then, keep data in `AlignedBuffer`s on hot paths.

### Caveats

The FFTW build is the distribution package (SSE2/AVX codelets, no AVX2/AVX-512,
although the CPU supports them). A tuned or newer build would probably widen
the gap.

The machine is a shared 48-vCPU VM, which was under load from other jobs (load
average ~10-16). The spread across rounds is mostly below 5%, but reaches
±10-25% for memory-bound cases (1024×1024 ESTIMATE, 2^20 R2C, the 10 MB batch).
Ratios below ~1.2× should not be over-read.

FFTW_MEASURE plan selection is itself based on timing. With noise, it can pick
a plan which is barely faster than ESTIMATE, and the chosen plan can differ
between runs.
