// ignore_for_file: camel_case_types

import 'dart:ffi' as ffi;

/// Double-precision complex element matching C's `typedef double fftw_complex[2]`
/// (interleaved `[real, imag]`, 16 bytes, ABI-identical to `double[2]` when
/// `<complex.h>` is not included before `<fftw3.h>`).
final class fftw_complex extends ffi.Struct {
  @ffi.Double()
  external double real;

  @ffi.Double()
  external double imag;

  /// Array-style element access (`0` for real, `1` for imaginary), matching C's
  /// `fftw_complex` (`double[2]`) indexing.
  double operator [](int index) => switch (index) {
    0 => real,
    1 => imag,
    _ => throw RangeError.index(index, this, 'index', null, 2),
  };

  /// Array-style element assignment (`0` for real, `1` for imaginary).
  void operator []=(int index, double value) {
    switch (index) {
      case 0:
        real = value;
      case 1:
        imag = value;
      default:
        throw RangeError.index(index, this, 'index', null, 2);
    }
  }
}

/// Single-precision complex element matching C's `typedef float fftwf_complex[2]`
/// (interleaved `[real, imag]`, 8 bytes, ABI-identical to `float[2]` when
/// `<complex.h>` is not included before `<fftw3.h>`).
final class fftwf_complex extends ffi.Struct {
  @ffi.Float()
  external double real;

  @ffi.Float()
  external double imag;

  /// Array-style element access (`0` for real, `1` for imaginary), matching C's
  /// `fftwf_complex` (`float[2]`) indexing.
  double operator [](int index) => switch (index) {
    0 => real,
    1 => imag,
    _ => throw RangeError.index(index, this, 'index', null, 2),
  };

  /// Array-style element assignment (`0` for real, `1` for imaginary).
  void operator []=(int index, double value) {
    switch (index) {
      case 0:
        real = value;
      case 1:
        imag = value;
      default:
        throw RangeError.index(index, this, 'index', null, 2);
    }
  }
}

/// Native C enum storage type for `fftw_r2r_kind` (`enum fftw_r2r_kind_do_not_use_me`).
typedef fftw_r2r_kind = ffi.UnsignedInt;

/// Native C enum storage type for `fftwf_r2r_kind` (`enum fftw_r2r_kind_do_not_use_me`).
typedef fftwf_r2r_kind = ffi.UnsignedInt;
