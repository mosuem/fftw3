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

### Using a system install

```yaml
# pubspec.yaml of the application (or workspace root)
hooks:
  user_defines:
    fftw3:
      buildMode: system
      # Optional overrides (library name or absolute path). The libraries must
      # export the threads API (`fftw_make_planner_thread_safe`); Homebrew
      # keeps it in the separate *_threads dylibs:
      # doubleLibrary: /opt/homebrew/opt/fftw/lib/libfftw3_threads.dylib
      # floatLibrary: /opt/homebrew/opt/fftw/lib/libfftw3f_threads.dylib
```

## Status

Pre-release. Prebuilt FFTW shared libraries (double and single precision, with
combined threads) for all 11 supported targets (22 binaries plus
`SHA256SUMS.txt`) are published as
[GitHub releases](https://github.com/mosuem/fftw3/releases) and pinned by tag
and SHA-256 in `lib/src/hook_helpers/hashes.dart`. The default `fetch` mode
downloads and verifies them automatically; `system` and `local` modes are also
supported.

## Automated updates

- `upstream-update.yml` checks fftw.org for a new stable FFTW release every
  week and opens a pull request that updates the pinned upstream tarball
  (version, SHA-256, and md5) and the changelog. `artifacts-build.yml` builds
  and smoke-tests all 11 targets on that pull request.
- Once merged, `artifacts-build.yml` publishes the libraries as an immutable
  `binaries-<fftw version>-<date>-<commit>` release and opens a pull request
  that pins their hashes in `lib/src/hook_helpers/hashes.dart`.
- On every pull request, `health.yaml` runs
  [dart_apitool](https://pub.dev/packages/dart_apitool) against the latest
  version on pub.dev to check that the version in `pubspec.yaml` is high
  enough for the API changes, and checks the changelog.
- `ci.yml` fails a release version whose pinned libraries were built from an
  older FFTW release than the one `artifacts-build.yml` pins.

Bot pull requests only trigger CI when the `PR_TOKEN` repository secret holds
a token with contents and pull-requests write access.

## Example

See [`example/fftw3_example.dart`](example/fftw3_example.dart) for a runnable
tour (`dart run example/fftw3_example.dart`).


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

## Benchmarks

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares this package (raw
FFI, `FftPlan.execute`/`executeList`, one-shot helpers, `FFTW_ESTIMATE` vs
`FFTW_MEASURE`, f64 and f32) with pub.dev's `pocketfft`, `fftea` and `fft`,
and with SciPy/NumPy, on 1D, 2D, real, DCT-II and batched workloads, all
single-threaded and AOT-compiled. Every implementation is checked for
numerical agreement before it is timed.

In short, with a reusable `FFTW_MEASURE` plan on `AlignedBuffer`s, the
wrapper adds no measurable overhead over raw FFI for n ≥ 1000 (about 25 ns per
call). In every workload measured it was 1.3–3.2× faster than `pocketfft`, 6–25×
faster than `fftea`, and 1.1–2.2× faster than SciPy at large sizes. The costs to
watch are planning, the copies made by `executeList`, and ESTIMATE plans for 2D
transforms, which were slower than `pocketfft` in this run. `FFTW_MEASURE`
planning can take seconds for large sizes, and `fft1d` and friends re-plan on
every call. Reproduce with `PYTHON=/path/to/python benchmark/run.sh`.

## Testing and conformance

`dart test` runs three layers:

- `test/hook_test.dart`: build-hook modes, download/caching, SHA-256 checks.
- `test/raw_ffi_smoke_test.dart`, `test/fftw3_api_test.dart`: binding ABI and
  API smoke tests.
- `test/conformance/`: a differential suite (tags `tier1`..`tier4`) that
  compares C2C, R2C, C2R, R2R, and batched strided transforms in both
  precisions against SciPy via `tool/oracle/oracle.py`, plus signal invariants
  (Parseval, round-trip scaling, linearity).

The conformance layer needs Python 3 with `numpy` and `scipy`. Point
`ORACLE_PYTHON` at the interpreter if it is not the `python3` on `PATH`:

```sh
python3 -m pip install numpy scipy
ORACLE_PYTHON="$(command -v python3)" dart test
dart test -t tier1          # a single tier
```
