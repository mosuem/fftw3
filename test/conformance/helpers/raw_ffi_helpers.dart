import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:fftw3/ffi.dart';
import 'package:fftw3/fftw3.dart';

/// Maps high-level [R2rKind] to the raw `package:fftw3/ffi.dart` constant.
int r2rKindToRawConstant(R2rKind kind) {
  switch (kind) {
    case R2rKind.r2hc:
      return FFTW_R2HC;
    case R2rKind.hc2r:
      return FFTW_HC2R;
    case R2rKind.dht:
      return FFTW_DHT;
    case R2rKind.dct1:
      return FFTW_REDFT00;
    case R2rKind.dct2:
      return FFTW_REDFT10;
    case R2rKind.dct3:
      return FFTW_REDFT01;
    case R2rKind.dct4:
      return FFTW_REDFT11;
    case R2rKind.dst1:
      return FFTW_RODFT00;
    case R2rKind.dst2:
      return FFTW_RODFT10;
    case R2rKind.dst3:
      return FFTW_RODFT01;
    case R2rKind.dst4:
      return FFTW_RODFT11;
  }
}

/// Allocates a SIMD-aligned `f64` buffer with `fftw_malloc` and guarantees
/// `fftw_free` in `finally`.
T withFftwBufferF64<T>(
  int doubleCount,
  T Function(ffi.Pointer<ffi.Void> raw, Float64List view) body,
) {
  final byteCount = doubleCount * ffi.sizeOf<ffi.Double>();
  final raw = fftw_malloc(byteCount);
  if (raw == ffi.nullptr) {
    throw StateError('fftw_malloc returned nullptr for $byteCount bytes');
  }
  if (raw.address % 16 != 0) {
    fftw_free(raw.cast());
    throw StateError(
      'fftw_malloc pointer 0x${raw.address.toRadixString(16)} is not 16-byte SIMD aligned',
    );
  }
  try {
    final view = raw.cast<ffi.Double>().asTypedList(doubleCount);
    return body(raw, view);
  } finally {
    fftw_free(raw.cast());
  }
}

/// Allocates a SIMD-aligned `f32` buffer with `fftwf_malloc` and guarantees
/// `fftwf_free` in `finally`.
T withFftwBufferF32<T>(
  int floatCount,
  T Function(ffi.Pointer<ffi.Void> raw, Float32List view) body,
) {
  final byteCount = floatCount * ffi.sizeOf<ffi.Float>();
  final raw = fftwf_malloc(byteCount);
  if (raw == ffi.nullptr) {
    throw StateError('fftwf_malloc returned nullptr for $byteCount bytes');
  }
  if (raw.address % 16 != 0) {
    fftwf_free(raw.cast());
    throw StateError(
      'fftwf_malloc pointer 0x${raw.address.toRadixString(16)} is not 16-byte SIMD aligned',
    );
  }
  try {
    final view = raw.cast<ffi.Float>().asTypedList(floatCount);
    return body(raw, view);
  } finally {
    fftwf_free(raw.cast());
  }
}

/// Allocates a native `int[]` via `calloc<ffi.Int>` with guaranteed cleanup.
T withNativeIntArray<T>(
  List<int> values,
  T Function(ffi.Pointer<ffi.Int> ptr) body,
) {
  final ptr = calloc<ffi.Int>(values.length);
  try {
    for (var i = 0; i < values.length; i++) {
      ptr[i] = values[i];
    }
    return body(ptr);
  } finally {
    calloc.free(ptr);
  }
}

/// Raw `fftw_plan_dft_1d` + `fftw_execute` + `fftw_destroy_plan` (`f64`).
///
/// Populates the input buffer AFTER planning so `FFTW_MEASURE` is safe.
Float64List rawC2c1dF64(
  Float64List inputComplex, {
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
  bool inPlace = false,
}) {
  ensurePlannerThreadSafe();
  final n = inputComplex.length ~/ 2;
  return withFftwBufferF64<Float64List>(2 * n, (inRaw, inView) {
    if (inPlace) {
      final plan = fftw_plan_dft_1d(n, inRaw.cast(), inRaw.cast(), sign, flags);
      if (plan == ffi.nullptr) {
        throw StateError('fftw_plan_dft_1d (in-place) returned nullptr');
      }
      try {
        inView.setAll(0, inputComplex);
        fftw_execute(plan);
        return Float64List.fromList(inView);
      } finally {
        fftw_destroy_plan(plan);
      }
    }
    return withFftwBufferF64<Float64List>(2 * n, (outRaw, outView) {
      final plan = fftw_plan_dft_1d(
        n,
        inRaw.cast(),
        outRaw.cast(),
        sign,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftw_plan_dft_1d returned nullptr');
      }
      try {
        inView.setAll(0, inputComplex);
        fftw_execute(plan);
        return Float64List.fromList(outView);
      } finally {
        fftw_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftwf_plan_dft_1d` + `fftwf_execute` + `fftwf_destroy_plan` (`f32`).
Float32List rawC2c1dF32(
  Float32List inputComplex, {
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
  bool inPlace = false,
}) {
  ensurePlannerThreadSafe();
  final n = inputComplex.length ~/ 2;
  return withFftwBufferF32<Float32List>(2 * n, (inRaw, inView) {
    if (inPlace) {
      final plan = fftwf_plan_dft_1d(
        n,
        inRaw.cast(),
        inRaw.cast(),
        sign,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftwf_plan_dft_1d (in-place) returned nullptr');
      }
      try {
        inView.setAll(0, inputComplex);
        fftwf_execute(plan);
        return Float32List.fromList(inView);
      } finally {
        fftwf_destroy_plan(plan);
      }
    }
    return withFftwBufferF32<Float32List>(2 * n, (outRaw, outView) {
      final plan = fftwf_plan_dft_1d(
        n,
        inRaw.cast(),
        outRaw.cast(),
        sign,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftwf_plan_dft_1d returned nullptr');
      }
      try {
        inView.setAll(0, inputComplex);
        fftwf_execute(plan);
        return Float32List.fromList(outView);
      } finally {
        fftwf_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftw_plan_dft_3d` (`f64`).
Float64List rawC2c3dF64(
  Float64List inputComplex,
  int n0,
  int n1,
  int n2, {
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final total = 2 * n0 * n1 * n2;
  return withFftwBufferF64<Float64List>(total, (inRaw, inView) {
    return withFftwBufferF64<Float64List>(total, (outRaw, outView) {
      final plan = fftw_plan_dft_3d(
        n0,
        n1,
        n2,
        inRaw.cast(),
        outRaw.cast(),
        sign,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftw_plan_dft_3d returned nullptr');
      }
      try {
        inView.setAll(0, inputComplex);
        fftw_execute(plan);
        return Float64List.fromList(outView);
      } finally {
        fftw_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftwf_plan_dft_3d` (`f32`).
Float32List rawC2c3dF32(
  Float32List inputComplex,
  int n0,
  int n1,
  int n2, {
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final total = 2 * n0 * n1 * n2;
  return withFftwBufferF32<Float32List>(total, (inRaw, inView) {
    return withFftwBufferF32<Float32List>(total, (outRaw, outView) {
      final plan = fftwf_plan_dft_3d(
        n0,
        n1,
        n2,
        inRaw.cast(),
        outRaw.cast(),
        sign,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftwf_plan_dft_3d returned nullptr');
      }
      try {
        inView.setAll(0, inputComplex);
        fftwf_execute(plan);
        return Float32List.fromList(outView);
      } finally {
        fftwf_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftw_plan_dft` ND (`f64`).
Float64List rawC2cNdF64(
  Float64List inputComplex,
  List<int> shape, {
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final total = inputComplex.length;
  return withNativeIntArray<Float64List>(shape, (dimsPtr) {
    return withFftwBufferF64<Float64List>(total, (inRaw, inView) {
      return withFftwBufferF64<Float64List>(total, (outRaw, outView) {
        final plan = fftw_plan_dft(
          shape.length,
          dimsPtr,
          inRaw.cast(),
          outRaw.cast(),
          sign,
          flags,
        );
        if (plan == ffi.nullptr) {
          throw StateError('fftw_plan_dft returned nullptr');
        }
        try {
          inView.setAll(0, inputComplex);
          fftw_execute(plan);
          return Float64List.fromList(outView);
        } finally {
          fftw_destroy_plan(plan);
        }
      });
    });
  });
}

/// Raw `fftwf_plan_dft` ND (`f32`).
Float32List rawC2cNdF32(
  Float32List inputComplex,
  List<int> shape, {
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final total = inputComplex.length;
  return withNativeIntArray<Float32List>(shape, (dimsPtr) {
    return withFftwBufferF32<Float32List>(total, (inRaw, inView) {
      return withFftwBufferF32<Float32List>(total, (outRaw, outView) {
        final plan = fftwf_plan_dft(
          shape.length,
          dimsPtr,
          inRaw.cast(),
          outRaw.cast(),
          sign,
          flags,
        );
        if (plan == ffi.nullptr) {
          throw StateError('fftwf_plan_dft returned nullptr');
        }
        try {
          inView.setAll(0, inputComplex);
          fftwf_execute(plan);
          return Float32List.fromList(outView);
        } finally {
          fftwf_destroy_plan(plan);
        }
      });
    });
  });
}

/// Raw `fftw_plan_dft_r2c_1d` (`f64`).
Float64List rawR2c1dF64(Float64List inputReal, {int flags = FFTW_ESTIMATE}) {
  ensurePlannerThreadSafe();
  final n = inputReal.length;
  final outDoubles = 2 * (n ~/ 2 + 1);
  return withFftwBufferF64<Float64List>(n, (inRaw, inView) {
    return withFftwBufferF64<Float64List>(outDoubles, (outRaw, outView) {
      final plan = fftw_plan_dft_r2c_1d(n, inRaw.cast(), outRaw.cast(), flags);
      if (plan == ffi.nullptr) {
        throw StateError('fftw_plan_dft_r2c_1d returned nullptr');
      }
      try {
        inView.setAll(0, inputReal);
        fftw_execute(plan);
        return Float64List.fromList(outView);
      } finally {
        fftw_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftwf_plan_dft_r2c_1d` (`f32`).
Float32List rawR2c1dF32(Float32List inputReal, {int flags = FFTW_ESTIMATE}) {
  ensurePlannerThreadSafe();
  final n = inputReal.length;
  final outFloats = 2 * (n ~/ 2 + 1);
  return withFftwBufferF32<Float32List>(n, (inRaw, inView) {
    return withFftwBufferF32<Float32List>(outFloats, (outRaw, outView) {
      final plan = fftwf_plan_dft_r2c_1d(n, inRaw.cast(), outRaw.cast(), flags);
      if (plan == ffi.nullptr) {
        throw StateError('fftwf_plan_dft_r2c_1d returned nullptr');
      }
      try {
        inView.setAll(0, inputReal);
        fftwf_execute(plan);
        return Float32List.fromList(outView);
      } finally {
        fftwf_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftw_plan_r2r_1d` (`f64`).
Float64List rawR2r1dF64(
  Float64List inputReal,
  int kind, {
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final n = inputReal.length;
  return withFftwBufferF64<Float64List>(n, (inRaw, inView) {
    return withFftwBufferF64<Float64List>(n, (outRaw, outView) {
      final plan = fftw_plan_r2r_1d(
        n,
        inRaw.cast(),
        outRaw.cast(),
        kind,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftw_plan_r2r_1d returned nullptr');
      }
      try {
        inView.setAll(0, inputReal);
        fftw_execute(plan);
        return Float64List.fromList(outView);
      } finally {
        fftw_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftwf_plan_r2r_1d` (`f32`).
Float32List rawR2r1dF32(
  Float32List inputReal,
  int kind, {
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final n = inputReal.length;
  return withFftwBufferF32<Float32List>(n, (inRaw, inView) {
    return withFftwBufferF32<Float32List>(n, (outRaw, outView) {
      final plan = fftwf_plan_r2r_1d(
        n,
        inRaw.cast(),
        outRaw.cast(),
        kind,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftwf_plan_r2r_1d returned nullptr');
      }
      try {
        inView.setAll(0, inputReal);
        fftwf_execute(plan);
        return Float32List.fromList(outView);
      } finally {
        fftwf_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftw_plan_r2r_2d` (`f64`).
Float64List rawR2r2dF64(
  Float64List inputReal,
  int n0,
  int n1,
  int kind0,
  int kind1, {
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final total = n0 * n1;
  return withFftwBufferF64<Float64List>(total, (inRaw, inView) {
    return withFftwBufferF64<Float64List>(total, (outRaw, outView) {
      final plan = fftw_plan_r2r_2d(
        n0,
        n1,
        inRaw.cast(),
        outRaw.cast(),
        kind0,
        kind1,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftw_plan_r2r_2d returned nullptr');
      }
      try {
        inView.setAll(0, inputReal);
        fftw_execute(plan);
        return Float64List.fromList(outView);
      } finally {
        fftw_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftwf_plan_r2r_2d` (`f32`).
Float32List rawR2r2dF32(
  Float32List inputReal,
  int n0,
  int n1,
  int kind0,
  int kind1, {
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  final total = n0 * n1;
  return withFftwBufferF32<Float32List>(total, (inRaw, inView) {
    return withFftwBufferF32<Float32List>(total, (outRaw, outView) {
      final plan = fftwf_plan_r2r_2d(
        n0,
        n1,
        inRaw.cast(),
        outRaw.cast(),
        kind0,
        kind1,
        flags,
      );
      if (plan == ffi.nullptr) {
        throw StateError('fftwf_plan_r2r_2d returned nullptr');
      }
      try {
        inView.setAll(0, inputReal);
        fftwf_execute(plan);
        return Float32List.fromList(outView);
      } finally {
        fftwf_destroy_plan(plan);
      }
    });
  });
}

/// Raw `fftw_plan_many_dft` (`f64`).
Float64List rawManyC2cF64(
  Float64List inputComplex,
  List<int> shape,
  int howmany, {
  List<int>? inembed,
  List<int>? onembed,
  int istride = 1,
  int ostride = 1,
  required int idist,
  required int odist,
  required int outputComplexLength,
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  return withNativeIntArray<Float64List>(shape, (dimsPtr) {
    final inembedPtr = inembed == null
        ? ffi.nullptr
        : calloc<ffi.Int>(inembed.length);
    final onembedPtr = onembed == null
        ? ffi.nullptr
        : calloc<ffi.Int>(onembed.length);
    try {
      if (inembed != null) {
        for (var i = 0; i < inembed.length; i++) {
          inembedPtr[i] = inembed[i];
        }
      }
      if (onembed != null) {
        for (var i = 0; i < onembed.length; i++) {
          onembedPtr[i] = onembed[i];
        }
      }
      return withFftwBufferF64<Float64List>(inputComplex.length, (
        inRaw,
        inView,
      ) {
        return withFftwBufferF64<Float64List>(2 * outputComplexLength, (
          outRaw,
          outView,
        ) {
          final plan = fftw_plan_many_dft(
            shape.length,
            dimsPtr,
            howmany,
            inRaw.cast(),
            inembedPtr.cast(),
            istride,
            idist,
            outRaw.cast(),
            onembedPtr.cast(),
            ostride,
            odist,
            sign,
            flags,
          );
          if (plan == ffi.nullptr) {
            throw StateError('fftw_plan_many_dft returned nullptr');
          }
          try {
            inView.setAll(0, inputComplex);
            fftw_execute(plan);
            return Float64List.fromList(outView);
          } finally {
            fftw_destroy_plan(plan);
          }
        });
      });
    } finally {
      if (inembedPtr != ffi.nullptr) calloc.free(inembedPtr);
      if (onembedPtr != ffi.nullptr) calloc.free(onembedPtr);
    }
  });
}

/// Raw `fftwf_plan_many_dft` (`f32`).
Float32List rawManyC2cF32(
  Float32List inputComplex,
  List<int> shape,
  int howmany, {
  List<int>? inembed,
  List<int>? onembed,
  int istride = 1,
  int ostride = 1,
  required int idist,
  required int odist,
  required int outputComplexLength,
  int sign = FFTW_FORWARD,
  int flags = FFTW_ESTIMATE,
}) {
  ensurePlannerThreadSafe();
  return withNativeIntArray<Float32List>(shape, (dimsPtr) {
    final inembedPtr = inembed == null
        ? ffi.nullptr
        : calloc<ffi.Int>(inembed.length);
    final onembedPtr = onembed == null
        ? ffi.nullptr
        : calloc<ffi.Int>(onembed.length);
    try {
      if (inembed != null) {
        for (var i = 0; i < inembed.length; i++) {
          inembedPtr[i] = inembed[i];
        }
      }
      if (onembed != null) {
        for (var i = 0; i < onembed.length; i++) {
          onembedPtr[i] = onembed[i];
        }
      }
      return withFftwBufferF32<Float32List>(inputComplex.length, (
        inRaw,
        inView,
      ) {
        return withFftwBufferF32<Float32List>(2 * outputComplexLength, (
          outRaw,
          outView,
        ) {
          final plan = fftwf_plan_many_dft(
            shape.length,
            dimsPtr,
            howmany,
            inRaw.cast(),
            inembedPtr.cast(),
            istride,
            idist,
            outRaw.cast(),
            onembedPtr.cast(),
            ostride,
            odist,
            sign,
            flags,
          );
          if (plan == ffi.nullptr) {
            throw StateError('fftwf_plan_many_dft returned nullptr');
          }
          try {
            inView.setAll(0, inputComplex);
            fftwf_execute(plan);
            return Float32List.fromList(outView);
          } finally {
            fftwf_destroy_plan(plan);
          }
        });
      });
    } finally {
      if (inembedPtr != ffi.nullptr) calloc.free(inembedPtr);
      if (onembedPtr != ffi.nullptr) calloc.free(onembedPtr);
    }
  });
}
