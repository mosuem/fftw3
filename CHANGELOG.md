## 0.1.8-wip

- Use the prebuilt libraries of `binaries-3.3.11-20261208-cfdb5a759b65`.

## 0.1.7

- Add `plannerThreads` to `FftPlan` and `FftPlanF32`, to plan large transforms with several threads.
- Add `exportWisdom`, `importWisdom`, and `forgetWisdom` to `FftPlan` and `FftPlanF32`, to keep the results of `FFTW_MEASURE` planning across runs.
- Add the raw bindings of the wisdom functions, `fftw_planner_nthreads`, `fftw_set_timelimit`, `fftw_flops`, `fftw_cost`, and `fftw_estimate_cost`, and of their `fftwf_` versions.
- Run the benchmarks against the prebuilt libraries, which the package uses by default, rather than the system FFTW.
- Use the prebuilt libraries of `binaries-3.3.11-20261208-af22e261a0a3`.

## 0.1.6

- Remove the closing paragraph of the GPL's "How to Apply These Terms" appendix from LICENSE, so that pub.dev recognizes the license as GPL-2.0.
- Add topics to the pubspec.

## 0.1.5

- Tree-shake the native libraries when linking is enabled (`dart build`, and Flutter profile and release builds): a link hook links the FFTW functions an app uses from new static prebuilt libraries, and leaves out the library of an unused precision. The bindings are annotated with `@RecordUse()` for this, and `fftwAddresses` / `fftwfAddresses` provide recorded addresses for `NativeFinalizer`s.
- Use the prebuilt libraries of `binaries-3.3.11-20261204-32ef023e6d4e`.

## 0.1.4

- Restructure the README, and move the development and release docs to CONTRIBUTING.md and RELEASING.md.

## 0.1.3

- Use the prebuilt libraries of `binaries-3.3.11-20261203-d61bc62d799e`.

## 0.1.2

- Add status badges to the README.
- Use the prebuilt libraries of `binaries-3.3.11-20261203-7e659c819a55`.

## 0.1.1

- Automate picking up new FFTW releases, building and releasing the binaries,
  and pinning their hashes. PRs now check the package version with
  dart_apitool.
- Update the prebuilt libraries to FFTW 3.3.11.
- Publish new versions to pub.dev automatically after new prebuilt binaries land.

## 0.1.0

- Initial release.
- Raw FFI bindings for double (`fftw_*`) and single (`fftwf_*`) precision in
  `package:fftw3/ffi.dart`.
- High-level API in `package:fftw3/fftw3.dart`, with SIMD-aligned buffers,
  reusable `FftPlan`/`FftPlanF32` plans (C2C, R2C, C2R, R2R, and batched strided
  `many*`), and one-shot helpers (`fft1d`, `rfft1d`, `dct1d`, ...).
- Native assets build hook with `fetch`, `system`, and `local` modes.
- Differential conformance tests against SciPy in `test/conformance/`.
