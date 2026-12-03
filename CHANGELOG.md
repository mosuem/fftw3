## 0.1.1-wip

- Automate upstream FFTW updates, binary releases, and hash pinning, and check the package version with dart_apitool on pull requests.
- Update the prebuilt libraries to FFTW 3.3.11.

## 0.1.0

- Initial release.
- Raw FFI bindings for double (`fftw_*`) and single (`fftwf_*`) precision
  (`package:fftw3/ffi.dart`).
- High-level API (`package:fftw3/fftw3.dart`): SIMD-aligned buffers, reusable
  `FftPlan`/`FftPlanF32` (C2C, R2C, C2R, R2R, and batched strided `many*`
  plans), and one-shot helpers (`fft1d`, `rfft1d`, `dct1d`, ...).
- Native-assets build hook with `fetch`, `system`, and `local` modes.
- SciPy differential conformance suite in `test/conformance/`.
