Numbers quoted here come from the run recorded in this file. Ratios are
"time / ours f64 MEASURE `execute`" unless stated otherwise.

**Where we win.** With a reusable plan on `AlignedBuffer`s (`FftPlan.execute`,
FFTW_MEASURE), FFTW is the fastest double precision option in every workload
measured:

- **vs `pocketfft` 0.2.0** (the closest competitor and also native code): 1.3–3.2×
  faster. The smallest gaps are the awkward sizes (prime 1009: 1.5×, prime 4099
  R2C: 1.3×), where both libraries fall back to similar prime-size algorithms.
  Most power-of-two and highly composite sizes, 2D, and batches show 2–3×
  (1.5× at 2^20 C2C). FFTW's
  generated codelets and size-adaptive plans run on AVX in the system build
  (`fftw-3.3.11-sse2-avx`). pocketfft is a fixed mixed-radix algorithm, and its
  prebuilt library contains no 256-bit (ymm) instructions at all.
- **vs SciPy/NumPy** (also pocketfft C++, called from CPython): small
  transforms are dominated by about 4 µs of per-call Python and allocation
  overhead (n=64: 36×; n≈1000: 4–7×). At the largest sizes the ratio is
  1.7–2.2× (1024×1024, 2^20 C2C and R2C), and only about 1.1× for DCT-II
  n=65536, the closest any competitor gets. In 2D, SciPy beats pub.dev's
  `pocketfft` (13.6 vs 16.7 ms at 1024×1024), presumably because its
  multi-dimensional driver vectorizes across columns.
- **vs pure Dart**: `fftea` is 6–25× slower. Its prime and odd composite
  paths are especially slow (4099 and 30030: about 25×), its `realFft` is a
  full complex FFT, and it has no 2D or batched API. `fft` 0.5.1 is roughly
  800–1000× slower: a recursive implementation over `List<Complex>` objects.
- **Single precision** (`FftPlanF32`, no competitor offers it) is 1.3–2×
  faster than our own f64 on large, 2D and batched transforms: half the memory
  traffic and twice the SIMD lanes. For small and prime sizes it is about the
  same speed.
- **Batching**: one `manyC2c` plan for 10,000 × n=64 (0.98 ms) beats a raw FFI
  loop of 10,000 `fftw_execute_dft` calls on the same plan by 1.4×. It beats
  pocketfft's loop by 3.1× and SciPy's batched `fft(axis=-1)` by 2.7×.

**Wrapper overhead.** `FftPlan.execute` matches raw FFI within noise for
n ≥ 1000. Its fixed cost is about 20–30 ns per call (n=64: 118 ns vs 91 ns raw),
from argument checks and `Finalizable` keep-alives. This matters only for tiny
transforms; for those, batch with `manyC2c`.

**Where we lose, or where our API is the slow path.**

- **FFTW_ESTIMATE plans, especially in 2D.** ESTIMATE picks poor 2D plans on
  this machine. For 256×256 (0.98 ms) and 1024×1024 (34 ms), ours is *slower*
  than pocketfft (0.65 / 16.7 ms) and SciPy (0.56 / 13.6 ms). MEASURE is 3–4×
  faster (0.32 / 8.0 ms). In 1D, ESTIMATE is 1.25–1.6× slower than MEASURE
  for non-power-of-two sizes, 2^20 and the DCTs. For the smaller power-of-two
  sizes it is within about 15%.
- **Planning cost.** MEASURE planning from empty wisdom takes about 10–150 ms
  for small sizes, 1.4–4 s for 2^16, 4099, 30030 and 2^20 C2C, and 16.5 s for
  2^20 R2C. Depending on the size, it pays off after roughly 20 executions
  (1024×1024) up to more than a million (R2C 1024). Plan once at startup or
  persist wisdom. ESTIMATE planning costs 11 µs–19 ms.
- **One-shot helpers** (`fft1d`, `rfft1d`, `fftNd`, `dct1d`) create and destroy
  an ESTIMATE plan on every call: about 8 µs at n=64, 28–75 µs around n=1000,
  and 3–10× the planned cost at large sizes. pocketfft's equivalent
  (`kiss_fft_alloc` + `kiss_fft` + `free` per call) keeps its twiddles cached
  natively. It is 2–27× faster than our one-shot path for every C2C size
  (0.29 vs 8.1 µs at n=64; 5.8 vs 28 µs at n=1024; 20 vs 40 ms at 2^20). Our
  one-shot rows already benefit from FFTW wisdom recorded by the previous
  identical call. From truly empty wisdom, ESTIMATE planning is slower still
  (see the planning table).
- **`executeList`** copies the input into a freshly allocated, zero-filled
  `AlignedBuffer` and the output out of a second one, on every call. The fixed
  cost is about 1.5 µs at n=64 and 5–10 µs around n=1000. At n=1024 that is
  11 µs vs 1.8 µs with `execute`, which is slower than planned pocketfft at
  5.7 µs. At large sizes it costs 1.8–2.7×, and 7.6× for the 10 MB batch, where
  page faults on the fresh allocations dominate. Reusing scratch buffers inside
  the plan would remove most of this. That is a possible library improvement,
  not done here. Until then, keep data in `AlignedBuffer`s on hot paths.

**Caveats.** The FFTW build is the distribution package (SSE2/AVX codelets, no
AVX2/AVX-512, although the CPU supports them). A tuned or newer build would
likely widen the gap. The machine is a shared 48-vCPU VM that was under load
from other jobs (load average about 10–16). Across-round spread is mostly below
5%, but reaches ±10–25% for memory-bound cases (1024×1024 ESTIMATE, 2^20 R2C,
the 10 MB batch). Ratios under about 1.2× should not be over-read.
FFTW_MEASURE plan selection is itself timing-based. Under noise it can pick a
plan barely faster than ESTIMATE, and the chosen plan can differ between runs.
