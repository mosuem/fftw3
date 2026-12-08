All numbers here are from the run recorded in this file. Ratios are
"time / ours f64 MEASURE `execute`", unless stated otherwise.

The FFTW build is the one users get by default: the package's prebuilt x64
libraries (`buildMode: fetch`, configured with SSE2, AVX and AVX2), tree-shaken
by the link hook of `dart build cli`.

### Where FFTW is faster

With a reusable plan on `AlignedBuffer`s (`FftPlan.execute`, FFTW_MEASURE),
FFTW is the fastest double precision option in every workload measured.

- `pocketfft` 0.2.0 is the closest competitor, and also native code. FFTW is
  1.3-3.4× faster. The gaps are smallest at the awkward sizes (prime 1009:
  1.8×, prime 4099 R2C: 1.3×), where both libraries fall back to similar
  algorithms for prime sizes. Most power-of-two and highly composite sizes, 2D,
  and batches show 2-3.4× (1.4× at 2^20 C2C). FFTW runs its generated codelets
  and size-adaptive plans on AVX2 with FMA. pocketfft is a fixed mixed-radix
  algorithm, and its prebuilt library does not contain any 256-bit (ymm)
  instructions.
- SciPy/NumPy also use pocketfft C++, called from CPython. Small transforms are
  dominated by ~4 µs of Python and allocation overhead per call (n=64: 39×;
  n≈1000: 5-9× for C2C and R2C). At the largest sizes the ratio is 1.4-2.8×
  (1024×1024, 2^20 C2C and R2C), and only ~1.1× for DCT-II n=65536, which is
  the closest any competitor gets. In 2D, SciPy is faster than `pocketfft` from
  pub.dev (13.6 vs 19.4 ms at 1024×1024), probably because its
  multi-dimensional driver vectorizes across columns.
- The pure Dart `fftea` is 5.6-28× slower. Its prime and odd composite paths
  are especially slow (4099 and 30030: 27-28×), its `realFft` is a full complex
  FFT, and it has no 2D or batched API. `fft` 0.5.1 is roughly 1000× slower, as
  it is a recursive implementation over `List<Complex>` objects.
- Single precision (`FftPlanF32`, which no competitor offers) is 1.5-2.4×
  faster than our own f64 on large C2C and R2C, 2D and batched transforms, and
  2× at n=1024, due to half the memory traffic and twice the SIMD lanes. For the
  DCTs it is 1-1.25× faster, and for prime R2C about the same.
- For batches, one `manyC2c` plan for 10,000 × n=64 (0.90 ms) is 1.5× faster
  than a raw FFI loop of 10,000 `fftw_execute_dft` calls on the same plan. It
  is 3.3× faster than the pocketfft loop and 2.6× faster than the batched
  `fft(axis=-1)` of SciPy.

### Compared with the previous system build

The previous version of this file measured Debian's `fftw-3.3.11-sse2-avx`
(`buildMode: system`, no AVX2). With the prebuilt AVX2 build, most 1D f64 MEASURE
times are 5-20% lower (R2C 1024 and 2^20: about 20%, the primes 1009 and 4099:
11-13%), and 1D f32 profits more, mostly by 13-37% (R2C 1024: 1.12 µs to 710 ns, C2C
4099: 62 to 46 µs). The DCTs, prime R2C and 256×256 did not change much, and
2^20 C2C (13.3 to 14.4 ms) and 1024×1024 (8.0 to 9.4 ms) got slower. These
two are memory-bound, so this might be a different MEASURE plan or noise
rather than the build. The machine was also much less loaded in this run, so
not all of the difference is due to AVX2.

### Wrapper overhead

`FftPlan.execute` is as fast as raw FFI, within noise, for n ≥ 1000. It has a
fixed cost of ~20-30 ns per call (n=64: 109 ns vs 86 ns raw), from argument
checks and `Finalizable` keep-alives. This only matters for tiny transforms,
and for those `manyC2c` batches are the better choice anyway.

### Where FFTW or our API is slower

- FFTW_ESTIMATE plans, especially in 2D. On this machine, ESTIMATE picks bad 2D
  plans. For 256×256 (683 µs) and 1024×1024 (24.6 ms), ours is *slower* than
  pocketfft (641 µs / 19.4 ms) and SciPy (549 µs / 13.6 ms). MEASURE is 2-2.6×
  faster (330 µs / 9.4 ms). In 1D, ESTIMATE is 1.25-2.1× slower than MEASURE
  for every size. This gap is larger than with the system build, as MEASURE
  makes better use of the AVX2 codelets.
- Planning. f64 MEASURE planning from empty wisdom takes ~20-630 ms for the
  small sizes, the DCTs, 2D and the batch, 1.3-5.9 s for C2C 2^16, 4099, 30030
  and 2^20 and for R2C 2^16 and 4099, and 22 s for 2^20 R2C. Depending on the size, it pays off after roughly 40
  executions (1024×1024) up to ~450,000 (C2C n=64), and never for the batch. So
  plan once at startup, or persist the wisdom. ESTIMATE planning costs 10 µs to
  28 ms.
- The one-shot helpers (`fft1d`, `rfft1d`, `fftNd`, `dct1d`) create and destroy
  an ESTIMATE plan on every call. That costs ~8 µs at n=64, 27-69 µs around
  n=1000, and 2.8-11× the planned cost at large sizes. The pocketfft equivalent
  (`kiss_fft_alloc` + `kiss_fft` + `free` per call) keeps its twiddles cached
  in native code, and is 2-26× faster than our one-shot path for every C2C size
  (0.29 vs 7.7 µs at n=64; 5.9 vs 27 µs at n=1024; 20 vs 41 ms at 2^20). Our
  one-shot rows already profit from the FFTW wisdom recorded by the previous
  identical call - from truly empty wisdom, ESTIMATE planning is even slower
  (see the planning table).
- `executeList` copies the input into a newly allocated, zero-filled
  `AlignedBuffer`, and the output out of a second one, on every call. The fixed
  cost is ~1.6 µs at n=64 and 5-9 µs around n=1000. At n=1024 that is 11 µs vs
  1.7 µs with `execute`, which is slower than planned pocketfft at 5.8 µs. At
  large sizes it costs 1.5-3×, and 8× for the 10 MB batch, where page faults on
  the new allocations dominate. Reusing scratch buffers inside the plan would
  remove most of this, which might be a future library improvement. Until
  then, keep data in `AlignedBuffer`s on hot paths.

### Caveats

The prebuilt x64 libraries have no AVX-512 codelets (FFTW 3.3.11 supports them,
and the CPU has them), as they have to run on any x64 CPU with AVX2. A build
for this exact machine might be a bit faster still.

The machine is a shared 48-vCPU VM with other jobs running (load average ~2-3
at the start of this run). The spread across rounds is below 5% for about 90%
of the cases, but reaches ±10-18% for a few (C2C n=1024 MEASURE, 2^20 R2C
ESTIMATE, 1024×1024 pocketfft and ESTIMATE). Ratios below ~1.2× should not be
over-read.

FFTW_MEASURE plan selection is itself based on timing. With noise, it can pick
a plan which is barely faster than ESTIMATE, and the chosen plan can differ
between runs.
