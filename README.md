# fftw3

Idiomatic Dart FFT API and raw FFI bindings for **FFTW3** (`fftw3` double precision and `fftw3f` single precision), built on Dart Native Code Assets (GPLv2+).

## Features

- **Thread-safe planning** across Dart `Isolate` workers via `ensurePlannerThreadSafe()`.
- **SIMD-aligned native buffers**: `AlignedBuffer` (`f64`) and `AlignedBufferF32` (`f32`) allocated via `fftw_alloc_real` / `fftw_alloc_complex` with `NativeFinalizer` reclamation and idempotent `dispose()`.
- **Reusable plans**: `FftPlan` and `FftPlanF32` supporting `c2c1d/2d/3d/Nd`, `r2c1d/2d/3d/Nd`, `c2r1d/2d/3d/Nd` (including safe `preserveInput` across all dimensions), `r2r1d/2d/3d/Nd`, and strided batched transforms (`manyC2c`, `manyR2c`, `manyC2r`, `manyR2r`).
- **One-shot convenience transforms**: `fft1d`, `ifft1d`, `fftNd`, `ifftNd`, `rfft1d`, `irfft1d`, `rfftNd`, `irfftNd`, `dct1d`, `dst1d`, `r2rNd`, and single-precision `*F32` variants (unnormalized, matching FFTW3 semantics).
- **Raw FFI bindings**: `package:fftw3/ffi.dart` exposing `fftw_*` and `fftwf_*` directly.

## Native Assets & Build Hook Modes

Configured under `hooks.user_defines.fftw3`:

- `fetch` (default): Downloads SHA-256 verified prebuilt shared libraries from GitHub Releases (`mosuem/fftw3`).
- `system`: Dynamically loads system `fftw3_threads` / `fftw3f_threads` (`DynamicLoadingSystem`).
- `local`: Bundles local libraries via `localDoublePath` / `localFloatPath` or `localPath`.

## Example

```dart
import 'dart:typed_data';
import 'package:fftw3/fftw3.dart';

void main() {
  final signal = Float64List.fromList([1.0, 2.0, 3.0, 4.0]);
  final spectrum = rfft1d(signal);
  final scaledBack = irfft1d(spectrum, signal.length);
  print(scaledBack.map((v) => v / signal.length).toList()); // [1, 2, 3, 4]
}
```
