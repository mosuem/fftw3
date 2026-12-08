# Contributing to fftw3

## Setup

The package's own `pubspec.yaml` uses `buildMode: system`, so the tests and
examples need FFTW installed on the machine, with the threads API:

```bash
sudo apt install libfftw3-dev   # Debian/Ubuntu
brew install fftw               # macOS, see the note on *_threads below
dart pub get
```

Homebrew keeps the threads API in separate `*_threads` libraries. Point the
build hook at them in `pubspec.yaml` (see `.github/workflows/ci.yml`, which
does the same on macOS):

```yaml
hooks:
  user_defines:
    fftw3:
      buildMode: system
      doubleLibrary: /opt/homebrew/opt/fftw/lib/libfftw3_threads.dylib
      floatLibrary: /opt/homebrew/opt/fftw/lib/libfftw3f_threads.dylib
```

## Tests

`dart test` runs three layers of tests:

- `test/hook_test.dart` covers the build hook modes, downloading and caching,
  and the SHA-256 checks. `test/link_hook_test.dart` covers the routing to the
  link hook, the symbol selection from recorded uses, and the link hook
  itself, with small static libraries built by the C compiler of the host.
- `test/raw_ffi_smoke_test.dart` and `test/fftw3_api_test.dart` are smoke tests
  for the binding ABI and the API.
- `test/conformance/` is a differential suite (tags `tier1`..`tier4`). It
  compares C2C, R2C, C2R, R2R, and batched strided transforms in both
  precisions against SciPy via `tool/oracle/oracle.py`, and checks signal
  invariants (Parseval, round-trip scaling, linearity).

The conformance tests need Python 3 with `numpy` and `scipy`. If that is not
the `python3` on `PATH`, point `ORACLE_PYTHON` at the right interpreter:

```bash
python3 -m pip install numpy scipy
ORACLE_PYTHON="$(command -v python3)" dart test
dart test -t tier1          # a single tier
```

## Bindings

The bindings in `lib/src/bindings/` are generated from `ffigen.yaml` and
`ffigen_float.yaml` with `dart run tool/ffigen.dart`. Do not run `dart run
ffigen` directly, as the tool also adds the `@RecordUse()` annotations and the
recorded address getters which the link hook relies on.

## Benchmarks

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares this package (raw FFI,
`FftPlan.execute`/`executeList`, the one-shot helpers, `FFTW_ESTIMATE` and
`FFTW_MEASURE`, f64 and f32) with `pocketfft`, `fftea`, and `fft` from
pub.dev, and with SciPy/NumPy. The workloads are 1D, 2D, real, DCT-II, and
batched transforms, all single-threaded and AOT-compiled. Every implementation
has to agree with a reference before it is timed. Unlike the tests, the
benchmark uses the default `buildMode: fetch`, so it measures the prebuilt
libraries as `dart build cli` tree-shakes them, which is what users get.

To reproduce, run `PYTHON=/path/to/python benchmark/run.sh`.

## Pull requests

- Add an entry to `CHANGELOG.md` for changes to published files, under a
  `-wip` version (`dart run tool/update_changelog.dart --entry '...'` opens
  one if needed).
- The `Health` workflow runs [dart_apitool](https://pub.dev/packages/dart_apitool)
  against the latest version on pub.dev and fails if the version in
  `pubspec.yaml` is too low for the API changes.
- `main` requires CI, the health checks, and the native builds to pass.
