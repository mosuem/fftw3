# fftw3

[![pub package](https://img.shields.io/pub/v/fftw3.svg)](https://pub.dev/packages/fftw3)
[![pub points](https://img.shields.io/pub/points/fftw3)](https://pub.dev/packages/fftw3/score)
[![CI](https://github.com/mosuem/fftw3/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mosuem/fftw3/actions/workflows/ci.yml)
[![Binaries](https://github.com/mosuem/fftw3/actions/workflows/artifacts-build.yml/badge.svg?branch=main)](https://github.com/mosuem/fftw3/actions/workflows/artifacts-build.yml)
[![Update FFTW](https://github.com/mosuem/fftw3/actions/workflows/upstream-update.yml/badge.svg)](https://github.com/mosuem/fftw3/actions/workflows/upstream-update.yml)
[![Publish](https://github.com/mosuem/fftw3/actions/workflows/publish.yaml/badge.svg)](https://github.com/mosuem/fftw3/actions/workflows/publish.yaml)

Dart bindings for [FFTW3](https://www.fftw.org/), both as raw FFI and as a
higher-level FFT API. It covers double precision (`fftw3`) and single precision
(`fftw3f`), and ships the native libraries through Dart native assets. Licensed
under GPLv2+, same as FFTW.

## Features

- Thread-safe planning across `Isolate`s, see `ensurePlannerThreadSafe()`.
- SIMD-aligned native buffers: `AlignedBuffer` (`f64`) and `AlignedBufferF32`
  (`f32`). They are allocated with `fftw_alloc_real` / `fftw_alloc_complex`,
  freed by a `NativeFinalizer`, and `dispose()` can safely be called more than
  once.
- Reusable plans with `FftPlan` and `FftPlanF32`: `c2c1d/2d/3d/Nd`,
  `r2c1d/2d/3d/Nd`, `c2r1d/2d/3d/Nd` (with `preserveInput` in all dimensions),
  `r2r1d/2d/3d/Nd`, and strided batched transforms (`manyC2c`, `manyR2c`,
  `manyC2r`, `manyR2r`).
- One-shot helpers: `fft1d`, `ifft1d`, `fftNd`, `ifftNd`, `rfft1d`, `irfft1d`,
  `rfftNd`, `irfftNd`, `dct1d`, `dst1d`, `r2rNd`, and `*F32` variants for single
  precision. Like FFTW itself, they do not normalize.
- Raw FFI bindings in `package:fftw3/ffi.dart`, exposing `fftw_*` and `fftwf_*`
  directly.

## Build hook modes

The build hook is configured under `hooks.user_defines.fftw3`:

- `fetch` (default) downloads prebuilt shared libraries from the GitHub
  releases of `mosuem/fftw3` and verifies their SHA-256.
- `system` loads the system `fftw3_threads` / `fftw3f_threads` libraries
  dynamically (`DynamicLoadingSystem`).
- `local` bundles libraries from `localDoublePath` / `localFloatPath` or
  `localPath`.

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

This is a pre-release. Prebuilt FFTW shared libraries (double and single
precision, with threads built in) exist for all 11 supported targets, so 22
binaries plus a `SHA256SUMS.txt`. They are published as
[GitHub releases](https://github.com/mosuem/fftw3/releases) and pinned by tag
and SHA-256 in `lib/src/hook_helpers/hashes.dart`. The default `fetch` mode
downloads and verifies them automatically, and the `system` and `local` modes
work as well.

## Automated updates

New FFTW releases are picked up by CI:

- Once a week, `upstream-update.yml` checks if fftw.org lists a new stable FFTW
  release. If so, it opens a PR which updates the pinned upstream tarball
  (version, SHA-256, and md5) and the changelog. `artifacts-build.yml` then
  builds and smoke-tests all 11 targets on that PR.
- After that PR is merged, `artifacts-build.yml` publishes the libraries as an
  immutable `binaries-<fftw version>-<date>-<commit>` release and opens a
  second PR which pins their hashes in `lib/src/hook_helpers/hashes.dart`.
- Both bot PRs merge themselves through GitHub auto-merge once the required
  checks pass.
- On every PR, `health.yaml` runs
  [dart_apitool](https://pub.dev/packages/dart_apitool) against the latest
  version on pub.dev, to check that the version in `pubspec.yaml` is bumped
  enough for the API changes. It also checks the changelog.
- `ci.yml` fails for a release version whose pinned binaries do not match the
  pinned FFTW version.

The `PR_TOKEN` repository secret has to hold a token with contents,
pull-requests, and workflows write access - otherwise the update PR cannot be
pushed (it edits a workflow file), and the bot PRs do not trigger CI and cannot
be auto-merged.

Releases happen the same way. Once a pin PR lands, `release.yml` opens a PR
which turns the `-wip` version into a release version, and it merges itself
like the others. The release version on main then gets a `v<version>` tag, and
`publish.yaml` publishes that tag to pub.dev through pub.dev's automated
publishing. To release other changes, run `release.yml` by hand.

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

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares this package (raw FFI,
`FftPlan.execute`/`executeList`, one-shot helpers, `FFTW_ESTIMATE` vs
`FFTW_MEASURE`, f64 and f32) with `pocketfft`, `fftea` and `fft` from pub.dev,
and with SciPy/NumPy. The workloads are 1D, 2D, real, DCT-II and batched
transforms, all single-threaded and AOT-compiled. Every implementation has to
agree numerically with a reference before it is timed.

With a reusable `FFTW_MEASURE` plan on `AlignedBuffer`s, the wrapper has no
measurable overhead over raw FFI for n ≥ 1000 (~25 ns per call). In every
workload measured, it was 1.3-3.2× faster than `pocketfft`, 6-25× faster than
`fftea`, and 1.1-2.2× faster than SciPy at large sizes.

Things to watch out for are planning, the copies made by `executeList`, and
ESTIMATE plans for 2D transforms, which were slower than `pocketfft` in this
run. `FFTW_MEASURE` planning can take seconds for large sizes, and `fft1d` and
the other one-shot helpers plan again on every call.

To reproduce, run `PYTHON=/path/to/python benchmark/run.sh`.

## Testing and conformance

`dart test` runs three layers of tests:

- `test/hook_test.dart` covers the build hook modes, downloading and caching,
  and the SHA-256 checks.
- `test/raw_ffi_smoke_test.dart` and `test/fftw3_api_test.dart` are smoke tests
  for the binding ABI and the API.
- `test/conformance/` is a differential suite (tags `tier1`..`tier4`). It
  compares C2C, R2C, C2R, R2R, and batched strided transforms in both
  precisions against SciPy via `tool/oracle/oracle.py`, and checks signal
  invariants (Parseval, round-trip scaling, linearity).

The conformance tests need Python 3 with `numpy` and `scipy`. If that is not
the `python3` on `PATH`, point `ORACLE_PYTHON` at the right interpreter:

```sh
python3 -m pip install numpy scipy
ORACLE_PYTHON="$(command -v python3)" dart test
dart test -t tier1          # a single tier
```
