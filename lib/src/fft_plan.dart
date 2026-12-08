import 'dart:ffi' as ffi;
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'aligned_buffer.dart';
import 'bindings/fftw3_double_bindings.g.dart' as dfftw;
import 'bindings/fftw_types.dart' as fftw_types;
import 'bindings/fftw3_float_bindings.g.dart' as sfftw;
import 'planner_guard.dart';

/// Direction of a complex-to-complex (C2C) FFT transform.
enum FftDirection {
  /// Forward DFT (`FFTW_FORWARD = -1`).
  forward,

  /// Backward / unnormalized inverse DFT (`FFTW_BACKWARD = +1`).
  backward,
}

/// Real-to-real (R2R) transform kinds supported by FFTW3.
enum R2rKind {
  /// Halfcomplex real-to-halfcomplex DFT (`FFTW_R2HC`).
  r2hc,

  /// Inverse halfcomplex-to-real DFT (`FFTW_HC2R`).
  hc2r,

  /// Discrete Hartley transform (`FFTW_DHT`).
  dht,

  /// Even Type-I DCT (`FFTW_REDFT00`, requires `n >= 2`).
  dct1,

  /// Even Type-II DCT (`FFTW_REDFT10`).
  dct2,

  /// Even Type-III DCT (`FFTW_REDFT01`).
  dct3,

  /// Even Type-IV DCT (`FFTW_REDFT11`).
  dct4,

  /// Odd Type-I DST (`FFTW_RODFT00`).
  dst1,

  /// Odd Type-II DST (`FFTW_RODFT10`).
  dst2,

  /// Odd Type-III DST (`FFTW_RODFT01`).
  dst3,

  /// Odd Type-IV DST (`FFTW_RODFT11`).
  dst4,
}

/// Exception thrown when FFTW3 planner creation fails (e.g. returns `nullptr`).
@immutable
final class FftwException implements Exception {
  /// Creates an [FftwException] with a descriptive [message].
  const FftwException(this.message);

  /// Diagnostic message describing the failure.
  final String message;

  @override
  String toString() => 'FftwException: $message';
}

enum _TransformKind { c2c, r2c, c2r, r2r }

int _directionSign(FftDirection direction) => switch (direction) {
  FftDirection.forward => dfftw.FFTW_FORWARD,
  FftDirection.backward => dfftw.FFTW_BACKWARD,
};

int _r2rKindCode(R2rKind kind) => switch (kind) {
  R2rKind.r2hc => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_R2HC,
  R2rKind.hc2r => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_HC2R,
  R2rKind.dht => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_DHT,
  R2rKind.dct1 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_REDFT00,
  R2rKind.dct2 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_REDFT10,
  R2rKind.dct3 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_REDFT01,
  R2rKind.dct4 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_REDFT11,
  R2rKind.dst1 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_RODFT00,
  R2rKind.dst2 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_RODFT10,
  R2rKind.dst3 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_RODFT01,
  R2rKind.dst4 => dfftw.fftw_r2r_kind_do_not_use_me.FFTW_RODFT11,
};

void _validateShape(List<int> shape) {
  if (shape.isEmpty) {
    throw ArgumentError.value(shape, 'shape', 'Must not be empty.');
  }
  for (var i = 0; i < shape.length; i++) {
    if (shape[i] <= 0) {
      throw ArgumentError.value(
        shape[i],
        'shape[$i]',
        'All dimensions must be positive.',
      );
    }
  }
}

int _shapeProduct(List<int> shape) {
  var prod = 1;
  for (final d in shape) {
    prod *= d;
  }
  return prod;
}

int _r2cComplexElementCount(List<int> shape) {
  _validateShape(shape);
  var outer = 1;
  for (var i = 0; i < shape.length - 1; i++) {
    outer *= shape[i];
  }
  return outer * (shape.last ~/ 2 + 1);
}

int _r2cInPlaceRealLength(List<int> shape) =>
    2 * _r2cComplexElementCount(shape);

void _validateR2rKinds(List<int> shape, List<R2rKind> kinds) {
  if (kinds.length != shape.length) {
    throw ArgumentError(
      'R2R kinds length (${kinds.length}) must match rank (${shape.length}).',
    );
  }
  for (var i = 0; i < shape.length; i++) {
    if (kinds[i] == R2rKind.dct1 && shape[i] < 2) {
      throw ArgumentError.value(
        shape[i],
        'shape[$i]',
        'R2rKind.dct1 (FFTW_REDFT00) requires dimension >= 2.',
      );
    }
  }
}

void _validateFlagsForInPlaceC2r({
  required bool inPlace,
  required bool preserveInput,
}) {
  if (inPlace && preserveInput) {
    throw ArgumentError('inPlace and preserveInput cannot both be true.');
  }
}

({
  int minInScalars,
  int defaultInScalars,
  int minOutScalars,
  int defaultOutScalars,
  int scratchInScalars,
  int scratchOutScalars,
})
_computeManyBounds({
  required _TransformKind kind,
  required List<int> shape,
  required int howmany,
  required List<int>? inembed,
  required int istride,
  required int? idist,
  required List<int>? onembed,
  required int ostride,
  required int? odist,
  required bool inPlace,
}) {
  _validateShape(shape);
  if (howmany <= 0) {
    throw ArgumentError.value(howmany, 'howmany', 'Must be positive.');
  }
  if (istride <= 0) {
    throw ArgumentError.value(istride, 'istride', 'Must be positive.');
  }
  if (ostride <= 0) {
    throw ArgumentError.value(ostride, 'ostride', 'Must be positive.');
  }
  final rank = shape.length;
  final inComplex = kind == _TransformKind.c2c || kind == _TransformKind.c2r;
  final outComplex = kind == _TransformKind.c2c || kind == _TransformKind.r2c;
  final inScalarsPerElem = inComplex ? 2 : 1;
  final outScalarsPerElem = outComplex ? 2 : 1;

  final inLogical = <int>[
    for (var i = 0; i < rank; i++)
      (kind == _TransformKind.c2r && i == rank - 1)
          ? (shape[i] ~/ 2 + 1)
          : shape[i],
  ];
  final outLogical = <int>[
    for (var i = 0; i < rank; i++)
      (kind == _TransformKind.r2c && i == rank - 1)
          ? (shape[i] ~/ 2 + 1)
          : shape[i],
  ];

  void validateEmbed(String name, List<int>? embed, List<int> logical) {
    if (embed == null) {
      return;
    }
    if (embed.length != rank) {
      throw ArgumentError(
        '$name length (${embed.length}) must match rank ($rank).',
      );
    }
    for (var i = 0; i < rank; i++) {
      if (embed[i] < logical[i]) {
        throw ArgumentError.value(
          embed[i],
          '$name[$i]',
          'Must be >= logical dimension ${logical[i]}.',
        );
      }
    }
  }

  validateEmbed('inembed', inembed, inLogical);
  validateEmbed('onembed', onembed, outLogical);

  final effectiveInEmbed =
      inembed ??
      (inPlace && kind == _TransformKind.r2c
          ? <int>[...shape.sublist(0, rank - 1), 2 * (shape.last ~/ 2 + 1)]
          : List<int>.of(inLogical));
  final effectiveOutEmbed =
      onembed ??
      (inPlace && kind == _TransformKind.c2r
          ? <int>[...shape.sublist(0, rank - 1), 2 * (shape.last ~/ 2 + 1)]
          : List<int>.of(outLogical));

  final effectiveIdist = idist ?? (_shapeProduct(effectiveInEmbed) * istride);
  final effectiveOdist = odist ?? (_shapeProduct(effectiveOutEmbed) * ostride);
  if (effectiveIdist <= 0) {
    throw ArgumentError.value(effectiveIdist, 'idist', 'Must be positive.');
  }
  if (effectiveOdist <= 0) {
    throw ArgumentError.value(effectiveOdist, 'odist', 'Must be positive.');
  }

  int spanElems(List<int> logical, List<int> embed, int stride, int dist) {
    var subStride = stride;
    var maxIntra = 0;
    for (var i = rank - 1; i >= 0; i--) {
      maxIntra += (logical[i] - 1) * subStride;
      subStride *= embed[i];
    }
    return 1 + (howmany - 1) * dist + maxIntra;
  }

  final minInElems = spanElems(
    inLogical,
    effectiveInEmbed,
    istride,
    effectiveIdist,
  );
  final minOutElems = spanElems(
    outLogical,
    effectiveOutEmbed,
    ostride,
    effectiveOdist,
  );
  final defaultInElems = math.max(minInElems, howmany * effectiveIdist);
  final defaultOutElems = math.max(minOutElems, howmany * effectiveOdist);

  final minInScalars = minInElems * inScalarsPerElem;
  final defaultInScalars = defaultInElems * inScalarsPerElem;
  final minOutScalars = minOutElems * outScalarsPerElem;
  final defaultOutScalars = defaultOutElems * outScalarsPerElem;
  final scratchIn = inPlace
      ? math.max(defaultInScalars, defaultOutScalars)
      : defaultInScalars;
  final scratchOut = inPlace
      ? math.max(defaultInScalars, defaultOutScalars)
      : defaultOutScalars;
  return (
    minInScalars: minInScalars,
    defaultInScalars: defaultInScalars,
    minOutScalars: minOutScalars,
    defaultOutScalars: defaultOutScalars,
    scratchInScalars: scratchIn,
    scratchOutScalars: scratchOut,
  );
}

@pragma('vm:never-inline')
void _keepAlive(Object? object) {
  if (identical(object, const Object())) {
    throw StateError('Unreachable');
  }
}

/// Reusable double-precision (`f64`) FFTW3 transform plan backed by automatic
/// [ffi.NativeFinalizer] cleanup (`fftw_destroy_plan`) and explicit [dispose].
final class FftPlan implements ffi.Finalizable {
  FftPlan._(
    this._plan, {
    required _TransformKind kind,
    required List<int> shape,
    required this.inPlace,
    required bool preserveInput,
    required bool isMany,
    required int minInScalars,
    required int defaultInScalars,
    required int minOutScalars,
    required int defaultOutScalars,
  }) : _kind = kind,
       _shape = List<int>.unmodifiable(shape),
       _preserveInput = preserveInput,
       _isMany = isMany,
       _minInScalars = minInScalars,
       _defaultInScalars = defaultInScalars,
       _minOutScalars = minOutScalars,
       _defaultOutScalars = defaultOutScalars {
    _finalizer.attach(
      this,
      _plan.cast<ffi.Void>(),
      detach: this,
      externalSize: 4096,
    );
  }

  /// Returns the number of complex output elements for an R2C transform on
  /// real data of [shape]: `prod(shape[0..-2]) * (shape.last ~/ 2 + 1)`.
  static int r2cComplexElementCount(List<int> shape) =>
      _r2cComplexElementCount(shape);

  /// Returns the required padded real scalar length for an **in-place**
  /// R2C/C2R buffer of [shape]: `2 * r2cComplexElementCount(shape)`.
  static int r2cInPlaceRealLength(List<int> shape) =>
      _r2cInPlaceRealLength(shape);

  /// The number of threads which the double precision plans created afterwards
  /// use, 1 by default.
  ///
  /// Multithreading only pays off for large transforms, of around 2^16 elements
  /// and more, and makes small ones slower. It applies to the plans of all
  /// isolates, as FFTW keeps it in process-wide state, separately for each
  /// precision ([FftPlanF32.plannerThreads]). FFTW does not synchronize it with
  /// planning, so set it before other isolates create plans, for example at
  /// startup. Executing the plans is safe from any isolate.
  ///
  /// Use this rather than `fftw_plan_with_nthreads` from
  /// `package:fftw3/ffi.dart`, which invalidates the existing plans when it is
  /// called first.
  static int get plannerThreads => doublePlannerThreads();

  static set plannerThreads(int threads) => setDoublePlannerThreads(threads);

  /// Exports the double precision wisdom accumulated by the planner, such as
  /// the results of `FFTW_MEASURE` planning, as a string.
  ///
  /// Store it, and pass it to [importWisdom] in a later run, to skip the
  /// measuring when planning the same transforms again. Wisdom is specific to
  /// the machine and to the FFTW build, so import it only where it was
  /// exported.
  ///
  /// FFTW keeps one wisdom per precision for the whole process, which it does
  /// not synchronize with planning in other isolates. This applies to
  /// [importWisdom] and [forgetWisdom] as well.
  static String exportWisdom() => exportDoubleWisdom();

  /// Adds the double precision wisdom from [exportWisdom] to the wisdom of the
  /// planner.
  ///
  /// Returns `false` if [wisdom] could not be read, for example because it is
  /// from the other precision.
  static bool importWisdom(String wisdom) => importDoubleWisdom(wisdom);

  /// Forgets the double precision wisdom accumulated by the planner and
  /// imported with [importWisdom].
  ///
  /// Existing plans stay valid.
  static void forgetWisdom() => forgetDoubleWisdom();

  /// Creates a 1D complex-to-complex plan of size [n].
  factory FftPlan.c2c1d(
    int n, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.c2cNd(
    <int>[n],
    direction: direction,
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 2D complex-to-complex plan of size [n0] x [n1].
  factory FftPlan.c2c2d(
    int n0,
    int n1, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.c2cNd(
    <int>[n0, n1],
    direction: direction,
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 3D complex-to-complex plan of size [n0] x [n1] x [n2].
  factory FftPlan.c2c3d(
    int n0,
    int n1,
    int n2, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.c2cNd(
    <int>[n0, n1, n2],
    direction: direction,
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates an N-dimensional complex-to-complex plan of [shape].
  factory FftPlan.c2cNd(
    List<int> shape, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    ensureDoublePlannerThreadSafe();
    final elems = _shapeProduct(shape);
    final inBuf = AlignedBuffer.complex(elems);
    final outBuf = inPlace ? inBuf : AlignedBuffer.complex(elems);
    try {
      final sign = _directionSign(direction);
      final dfftw.fftw_plan plan;
      if (shape.length == 1) {
        plan = dfftw.fftw_plan_dft_1d(
          shape[0],
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          sign,
          flags,
        );
      } else if (shape.length == 2) {
        plan = dfftw.fftw_plan_dft_2d(
          shape[0],
          shape[1],
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          sign,
          flags,
        );
      } else if (shape.length == 3) {
        plan = dfftw.fftw_plan_dft_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          sign,
          flags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
          }
          return dfftw.fftw_plan_dft(
            shape.length,
            dimsPtr,
            inBuf.pointer.cast<fftw_types.fftw_complex>(),
            outBuf.pointer.cast<fftw_types.fftw_complex>(),
            sign,
            flags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create c2cNd plan for shape $shape.');
      }
      final scalarLen = elems * 2;
      return FftPlan._(
        plan,
        kind: _TransformKind.c2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: false,
        minInScalars: scalarLen,
        defaultInScalars: scalarLen,
        minOutScalars: scalarLen,
        defaultOutScalars: scalarLen,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a 1D real-to-complex plan of size [n].
  factory FftPlan.r2c1d(
    int n, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.r2cNd(<int>[n], inPlace: inPlace, flags: flags);

  /// Creates a 2D real-to-complex plan of size [n0] x [n1].
  factory FftPlan.r2c2d(
    int n0,
    int n1, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.r2cNd(<int>[n0, n1], inPlace: inPlace, flags: flags);

  /// Creates a 3D real-to-complex plan of size [n0] x [n1] x [n2].
  factory FftPlan.r2c3d(
    int n0,
    int n1,
    int n2, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.r2cNd(<int>[n0, n1, n2], inPlace: inPlace, flags: flags);

  /// Creates an N-dimensional real-to-complex plan of [shape].
  factory FftPlan.r2cNd(
    List<int> shape, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    ensureDoublePlannerThreadSafe();
    final cElems = _r2cComplexElementCount(shape);
    final paddedScalars = cElems * 2;
    final logicalRealScalars = _shapeProduct(shape);
    final inScalars = inPlace ? paddedScalars : logicalRealScalars;
    final inBuf = inPlace
        ? AlignedBuffer(paddedScalars)
        : AlignedBuffer(logicalRealScalars);
    final outBuf = inPlace ? inBuf : AlignedBuffer.complex(cElems);
    try {
      final dfftw.fftw_plan plan;
      if (shape.length == 1) {
        plan = dfftw.fftw_plan_dft_r2c_1d(
          shape[0],
          inBuf.pointer,
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          flags,
        );
      } else if (shape.length == 2) {
        plan = dfftw.fftw_plan_dft_r2c_2d(
          shape[0],
          shape[1],
          inBuf.pointer,
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          flags,
        );
      } else if (shape.length == 3) {
        plan = dfftw.fftw_plan_dft_r2c_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer,
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          flags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
          }
          return dfftw.fftw_plan_dft_r2c(
            shape.length,
            dimsPtr,
            inBuf.pointer,
            outBuf.pointer.cast<fftw_types.fftw_complex>(),
            flags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create r2cNd plan for shape $shape.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.r2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: false,
        minInScalars: inScalars,
        defaultInScalars: inScalars,
        minOutScalars: paddedScalars,
        defaultOutScalars: paddedScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a 1D complex-to-real plan of logical real size [n].
  factory FftPlan.c2r1d(
    int n, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.c2rNd(
    <int>[n],
    inPlace: inPlace,
    preserveInput: preserveInput,
    flags: flags,
  );

  /// Creates a 2D complex-to-real plan of logical real size [n0] x [n1].
  factory FftPlan.c2r2d(
    int n0,
    int n1, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.c2rNd(
    <int>[n0, n1],
    inPlace: inPlace,
    preserveInput: preserveInput,
    flags: flags,
  );

  /// Creates a 3D complex-to-real plan of logical real size [n0] x [n1] x [n2].
  factory FftPlan.c2r3d(
    int n0,
    int n1,
    int n2, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.c2rNd(
    <int>[n0, n1, n2],
    inPlace: inPlace,
    preserveInput: preserveInput,
    flags: flags,
  );

  /// Creates an N-dimensional complex-to-real plan of logical real [shape].
  ///
  /// When [preserveInput] is `true`, [execute] copies caller spectrum input to
  /// a scratch buffer before running native C2R execution (even for `rank >= 2`
  /// where FFTW rejects `FFTW_PRESERVE_INPUT`).
  factory FftPlan.c2rNd(
    List<int> shape, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    final effectivePreserve =
        preserveInput || ((flags & dfftw.FFTW_PRESERVE_INPUT) != 0);
    _validateFlagsForInPlaceC2r(
      inPlace: inPlace,
      preserveInput: effectivePreserve,
    );
    ensureDoublePlannerThreadSafe();
    final cElems = _r2cComplexElementCount(shape);
    final cScalars = cElems * 2;
    final logicalRealScalars = _shapeProduct(shape);
    final outScalars = inPlace ? cScalars : logicalRealScalars;
    final inBuf = AlignedBuffer.complex(cElems);
    final outBuf = inPlace ? inBuf : AlignedBuffer(logicalRealScalars);
    // Strip FFTW_PRESERVE_INPUT on rank >= 2 since FFTW returns nullptr there.
    final nativeFlags = flags & ~dfftw.FFTW_PRESERVE_INPUT;
    try {
      final dfftw.fftw_plan plan;
      if (shape.length == 1) {
        plan = dfftw.fftw_plan_dft_c2r_1d(
          shape[0],
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          outBuf.pointer,
          nativeFlags,
        );
      } else if (shape.length == 2) {
        plan = dfftw.fftw_plan_dft_c2r_2d(
          shape[0],
          shape[1],
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          outBuf.pointer,
          nativeFlags,
        );
      } else if (shape.length == 3) {
        plan = dfftw.fftw_plan_dft_c2r_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          outBuf.pointer,
          nativeFlags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
          }
          return dfftw.fftw_plan_dft_c2r(
            shape.length,
            dimsPtr,
            inBuf.pointer.cast<fftw_types.fftw_complex>(),
            outBuf.pointer,
            nativeFlags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create c2rNd plan for shape $shape.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.c2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: effectivePreserve,
        isMany: false,
        minInScalars: cScalars,
        defaultInScalars: cScalars,
        minOutScalars: outScalars,
        defaultOutScalars: outScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a 1D real-to-real plan of length [n] and [kind].
  factory FftPlan.r2r1d(
    int n,
    R2rKind kind, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) =>
      FftPlan.r2rNd(<int>[n], <R2rKind>[kind], inPlace: inPlace, flags: flags);

  /// Creates a 2D real-to-real plan of size [n0] x [n1].
  factory FftPlan.r2r2d(
    int n0,
    int n1,
    R2rKind kind0,
    R2rKind kind1, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.r2rNd(
    <int>[n0, n1],
    <R2rKind>[kind0, kind1],
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 3D real-to-real plan of size [n0] x [n1] x [n2].
  factory FftPlan.r2r3d(
    int n0,
    int n1,
    int n2,
    R2rKind kind0,
    R2rKind kind1,
    R2rKind kind2, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlan.r2rNd(
    <int>[n0, n1, n2],
    <R2rKind>[kind0, kind1, kind2],
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates an N-dimensional real-to-real plan of [shape] and per-axis [kinds].
  factory FftPlan.r2rNd(
    List<int> shape,
    List<R2rKind> kinds, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    _validateR2rKinds(shape, kinds);
    ensureDoublePlannerThreadSafe();
    final elems = _shapeProduct(shape);
    final inBuf = AlignedBuffer(elems);
    final outBuf = inPlace ? inBuf : AlignedBuffer(elems);
    try {
      final dfftw.fftw_plan plan;
      if (shape.length == 1) {
        plan = dfftw.fftw_plan_r2r_1d(
          shape[0],
          inBuf.pointer,
          outBuf.pointer,
          _r2rKindCode(kinds[0]),
          flags,
        );
      } else if (shape.length == 2) {
        plan = dfftw.fftw_plan_r2r_2d(
          shape[0],
          shape[1],
          inBuf.pointer,
          outBuf.pointer,
          _r2rKindCode(kinds[0]),
          _r2rKindCode(kinds[1]),
          flags,
        );
      } else if (shape.length == 3) {
        plan = dfftw.fftw_plan_r2r_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer,
          outBuf.pointer,
          _r2rKindCode(kinds[0]),
          _r2rKindCode(kinds[1]),
          _r2rKindCode(kinds[2]),
          flags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          final kindsPtr = arena<ffi.UnsignedInt>(kinds.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
            kindsPtr[i] = _r2rKindCode(kinds[i]);
          }
          return dfftw.fftw_plan_r2r(
            shape.length,
            dimsPtr,
            inBuf.pointer,
            outBuf.pointer,
            kindsPtr,
            flags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create r2rNd plan for shape $shape.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.r2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: false,
        minInScalars: elems,
        defaultInScalars: elems,
        minOutScalars: elems,
        defaultOutScalars: elems,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided complex-to-complex plan (`fftw_plan_many_dft`).
  factory FftPlan.manyC2c(
    List<int> shape,
    int howmany, {
    FftDirection direction = FftDirection.forward,
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    final bounds = _computeManyBounds(
      kind: _TransformKind.c2c,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureDoublePlannerThreadSafe();
    final effIdist = idist ?? (_shapeProduct(inembed ?? shape) * istride);
    final effOdist = odist ?? (_shapeProduct(onembed ?? shape) * ostride);
    final inBuf = AlignedBuffer(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBuffer(bounds.scratchOutScalars);
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(shape.length);
        for (var i = 0; i < shape.length; i++) {
          nPtr[i] = shape[i];
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(inembed.length);
          for (var i = 0; i < inembed.length; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(onembed.length);
          for (var i = 0; i < onembed.length; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return dfftw.fftw_plan_many_dft(
          shape.length,
          nPtr,
          howmany,
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          inPtr,
          istride,
          effIdist,
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          onPtr,
          ostride,
          effOdist,
          _directionSign(direction),
          flags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create manyC2c plan.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.c2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided real-to-complex plan
  /// (`fftw_plan_many_dft_r2c`).
  factory FftPlan.manyR2c(
    List<int> shape,
    int howmany, {
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    final bounds = _computeManyBounds(
      kind: _TransformKind.r2c,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureDoublePlannerThreadSafe();
    final rank = shape.length;
    final defaultInShape = inPlace
        ? <int>[...shape.sublist(0, rank - 1), 2 * (shape.last ~/ 2 + 1)]
        : shape;
    final outLogical = <int>[
      ...shape.sublist(0, rank - 1),
      shape.last ~/ 2 + 1,
    ];
    final effIdist =
        idist ?? (_shapeProduct(inembed ?? defaultInShape) * istride);
    final effOdist = odist ?? (_shapeProduct(onembed ?? outLogical) * ostride);
    final inBuf = AlignedBuffer(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBuffer(bounds.scratchOutScalars);
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(rank);
        for (var i = 0; i < rank; i++) {
          nPtr[i] = shape[i];
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return dfftw.fftw_plan_many_dft_r2c(
          rank,
          nPtr,
          howmany,
          inBuf.pointer,
          inPtr,
          istride,
          effIdist,
          outBuf.pointer.cast<fftw_types.fftw_complex>(),
          onPtr,
          ostride,
          effOdist,
          flags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create manyR2c plan.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.r2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided complex-to-real plan
  /// (`fftw_plan_many_dft_c2r`).
  factory FftPlan.manyC2r(
    List<int> shape,
    int howmany, {
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    final effectivePreserve =
        preserveInput || ((flags & dfftw.FFTW_PRESERVE_INPUT) != 0);
    _validateFlagsForInPlaceC2r(
      inPlace: inPlace,
      preserveInput: effectivePreserve,
    );
    final bounds = _computeManyBounds(
      kind: _TransformKind.c2r,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureDoublePlannerThreadSafe();
    final rank = shape.length;
    final inLogical = <int>[...shape.sublist(0, rank - 1), shape.last ~/ 2 + 1];
    final defaultOutShape = inPlace
        ? <int>[...shape.sublist(0, rank - 1), 2 * (shape.last ~/ 2 + 1)]
        : shape;
    final effIdist = idist ?? (_shapeProduct(inembed ?? inLogical) * istride);
    final effOdist =
        odist ?? (_shapeProduct(onembed ?? defaultOutShape) * ostride);
    final inBuf = AlignedBuffer(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBuffer(bounds.scratchOutScalars);
    final nativeFlags = flags & ~dfftw.FFTW_PRESERVE_INPUT;
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(rank);
        for (var i = 0; i < rank; i++) {
          nPtr[i] = shape[i];
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return dfftw.fftw_plan_many_dft_c2r(
          rank,
          nPtr,
          howmany,
          inBuf.pointer.cast<fftw_types.fftw_complex>(),
          inPtr,
          istride,
          effIdist,
          outBuf.pointer,
          onPtr,
          ostride,
          effOdist,
          nativeFlags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create manyC2r plan.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.c2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: effectivePreserve,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided real-to-real plan (`fftw_plan_many_r2r`).
  factory FftPlan.manyR2r(
    List<int> shape,
    int howmany,
    List<R2rKind> kinds, {
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    _validateR2rKinds(shape, kinds);
    final bounds = _computeManyBounds(
      kind: _TransformKind.r2r,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureDoublePlannerThreadSafe();
    final rank = shape.length;
    final effIdist = idist ?? (_shapeProduct(inembed ?? shape) * istride);
    final effOdist = odist ?? (_shapeProduct(onembed ?? shape) * ostride);
    final inBuf = AlignedBuffer(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBuffer(bounds.scratchOutScalars);
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(rank);
        final kindsPtr = arena<ffi.UnsignedInt>(rank);
        for (var i = 0; i < rank; i++) {
          nPtr[i] = shape[i];
          kindsPtr[i] = _r2rKindCode(kinds[i]);
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return dfftw.fftw_plan_many_r2r(
          rank,
          nPtr,
          howmany,
          inBuf.pointer,
          inPtr,
          istride,
          effIdist,
          outBuf.pointer,
          onPtr,
          ostride,
          effOdist,
          kindsPtr,
          flags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create manyR2r plan.');
      }
      return FftPlan._(
        plan,
        kind: _TransformKind.r2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  static final ffi.NativeFinalizer _finalizer = ffi.NativeFinalizer(
    dfftw.fftwAddresses.fftw_destroy_plan.cast<ffi.NativeFinalizerFunction>(),
  );

  final dfftw.fftw_plan _plan;
  final _TransformKind _kind;
  final List<int> _shape;
  final bool _preserveInput;
  final bool _isMany;
  final int _minInScalars;
  final int _defaultInScalars;
  final int _minOutScalars;
  final int _defaultOutScalars;
  bool _disposed = false;

  /// Whether this plan was configured for in-place execution.
  final bool inPlace;

  /// Unmodifiable logical transform dimensions.
  List<int> get shape => _shape;

  /// Number of dimensions in [shape].
  int get rank => _shape.length;

  /// Expected input scalar length (`double`s).
  int get inputLength => _defaultInScalars;

  /// Expected output scalar length (`double`s).
  int get outputLength => _defaultOutScalars;

  /// Whether [dispose] has been called on this plan.
  bool get isDisposed => _disposed;

  /// Executes this plan using SIMD-aligned [AlignedBuffer] instances.
  ///
  /// For [inPlace] plans, [output] must be omitted or identical to [input].
  /// For out-of-place plans, [output] must be non-null and distinct from [input].
  void execute(AlignedBuffer input, [AlignedBuffer? output]) {
    _ensureNotDisposed();
    if (input.isDisposed) {
      throw StateError('Input AlignedBuffer has already been disposed.');
    }
    if (inPlace) {
      if (output != null && !identical(input, output)) {
        throw ArgumentError(
          'In-place plan cannot execute with distinct input and output buffers.',
        );
      }
      final required = math.max(_minInScalars, _minOutScalars);
      if (input.length < required) {
        throw ArgumentError.value(
          input.length,
          'input.length',
          'Expected at least $required scalars for in-place execution.',
        );
      }
      _executePointers(input.pointer, input.pointer);
      _keepAlive(this);
      _keepAlive(input);
      return;
    }

    if (output == null) {
      throw ArgumentError(
        'Out-of-place plan requires a non-null output AlignedBuffer.',
      );
    }
    if (output.isDisposed) {
      throw StateError('Output AlignedBuffer has already been disposed.');
    }
    if (identical(input, output)) {
      throw ArgumentError(
        'Out-of-place plan cannot execute with identical input/output buffers.',
      );
    }
    if (input.length < _minInScalars) {
      throw ArgumentError.value(
        input.length,
        'input.length',
        'Expected at least $_minInScalars scalars, got ${input.length}.',
      );
    }
    if (output.length < _minOutScalars) {
      throw ArgumentError.value(
        output.length,
        'output.length',
        'Expected at least $_minOutScalars scalars, got ${output.length}.',
      );
    }

    if (_preserveInput && _kind == _TransformKind.c2r) {
      final scratch = AlignedBuffer(input.length);
      try {
        scratch.asTypedList().setRange(0, input.length, input.asTypedList());
        _executePointers(scratch.pointer, output.pointer);
      } finally {
        scratch.dispose();
      }
    } else {
      _executePointers(input.pointer, output.pointer);
    }
    _keepAlive(this);
    _keepAlive(input);
    _keepAlive(output);
  }

  /// Executes this plan on Dart [Float64List] buffers (including views with
  /// non-zero `offsetInBytes`).
  Float64List executeList(Float64List input, [Float64List? output]) {
    _ensureNotDisposed();
    if (_isMany) {
      if (input.length < _minInScalars) {
        throw ArgumentError.value(
          input.length,
          'input.length',
          'Expected at least $_minInScalars scalars, got ${input.length}.',
        );
      }
      if (output != null && output.length < _minOutScalars) {
        throw ArgumentError.value(
          output.length,
          'output.length',
          'Expected at least $_minOutScalars scalars, got ${output.length}.',
        );
      }
    } else {
      if (input.length != _defaultInScalars) {
        throw ArgumentError.value(
          input.length,
          'input.length',
          'Expected $_defaultInScalars scalars, got ${input.length}.',
        );
      }
      if (output != null && output.length != _defaultOutScalars) {
        throw ArgumentError.value(
          output.length,
          'output.length',
          'Expected $_defaultOutScalars scalars, got ${output.length}.',
        );
      }
    }

    final outTarget = output ?? Float64List(_defaultOutScalars);
    final inBufLen = inPlace
        ? math.max(input.length, math.max(_defaultOutScalars, _minOutScalars))
        : math.max(input.length, _minInScalars);
    final inBuf = AlignedBuffer(inBufLen);
    inBuf.asTypedList().setRange(0, input.length, input);
    if (inPlace) {
      try {
        _executePointers(inBuf.pointer, inBuf.pointer);
        final outCount = math.min(outTarget.length, inBufLen);
        outTarget.setRange(0, outCount, inBuf.asTypedList());
      } finally {
        inBuf.dispose();
      }
      _keepAlive(this);
      return outTarget;
    }

    final outBufLen = math.max(outTarget.length, _minOutScalars);
    final outBuf = AlignedBuffer(outBufLen);
    try {
      // inBuf is fresh scratch; C2R cannot corrupt caller `input`.
      _executePointers(inBuf.pointer, outBuf.pointer);
      outTarget.setRange(0, outTarget.length, outBuf.asTypedList());
    } finally {
      inBuf.dispose();
      outBuf.dispose();
    }
    _keepAlive(this);
    return outTarget;
  }

  /// Releases the underlying FFTW3 plan immediately (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _finalizer.detach(this);
    dfftw.fftw_destroy_plan(_plan);
  }

  void _executePointers(
    ffi.Pointer<ffi.Double> inPtr,
    ffi.Pointer<ffi.Double> outPtr,
  ) {
    switch (_kind) {
      case _TransformKind.c2c:
        dfftw.fftw_execute_dft(
          _plan,
          inPtr.cast<fftw_types.fftw_complex>(),
          outPtr.cast<fftw_types.fftw_complex>(),
        );
      case _TransformKind.r2c:
        dfftw.fftw_execute_dft_r2c(
          _plan,
          inPtr,
          outPtr.cast<fftw_types.fftw_complex>(),
        );
      case _TransformKind.c2r:
        dfftw.fftw_execute_dft_c2r(
          _plan,
          inPtr.cast<fftw_types.fftw_complex>(),
          outPtr,
        );
      case _TransformKind.r2r:
        dfftw.fftw_execute_r2r(_plan, inPtr, outPtr);
    }
  }

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('FftPlan has already been disposed.');
    }
  }
}

/// Reusable single-precision (`f32`) FFTW3 transform plan backed by automatic
/// [ffi.NativeFinalizer] cleanup (`fftwf_destroy_plan`) and explicit [dispose].
final class FftPlanF32 implements ffi.Finalizable {
  FftPlanF32._(
    this._plan, {
    required _TransformKind kind,
    required List<int> shape,
    required this.inPlace,
    required bool preserveInput,
    required bool isMany,
    required int minInScalars,
    required int defaultInScalars,
    required int minOutScalars,
    required int defaultOutScalars,
  }) : _kind = kind,
       _shape = List<int>.unmodifiable(shape),
       _preserveInput = preserveInput,
       _isMany = isMany,
       _minInScalars = minInScalars,
       _defaultInScalars = defaultInScalars,
       _minOutScalars = minOutScalars,
       _defaultOutScalars = defaultOutScalars {
    _finalizer.attach(
      this,
      _plan.cast<ffi.Void>(),
      detach: this,
      externalSize: 4096,
    );
  }

  /// Returns the number of complex output elements for an R2C transform on
  /// real data of [shape].
  static int r2cComplexElementCount(List<int> shape) =>
      _r2cComplexElementCount(shape);

  /// Returns the required padded real scalar length for an **in-place**
  /// R2C/C2R buffer of [shape].
  static int r2cInPlaceRealLength(List<int> shape) =>
      _r2cInPlaceRealLength(shape);

  /// The number of threads which the single precision plans created afterwards
  /// use, 1 by default.
  ///
  /// Multithreading only pays off for large transforms, of around 2^16 elements
  /// and more, and makes small ones slower. It applies to the plans of all
  /// isolates, as FFTW keeps it in process-wide state, separately for each
  /// precision ([FftPlan.plannerThreads]). FFTW does not synchronize it with
  /// planning, so set it before other isolates create plans, for example at
  /// startup. Executing the plans is safe from any isolate.
  ///
  /// Use this rather than `fftw_plan_with_nthreads` from
  /// `package:fftw3/ffi.dart`, which invalidates the existing plans when it is
  /// called first.
  static int get plannerThreads => floatPlannerThreads();

  static set plannerThreads(int threads) => setFloatPlannerThreads(threads);

  /// Exports the single precision wisdom accumulated by the planner, such as
  /// the results of `FFTW_MEASURE` planning, as a string.
  ///
  /// Store it, and pass it to [importWisdom] in a later run, to skip the
  /// measuring when planning the same transforms again. Wisdom is specific to
  /// the machine and to the FFTW build, so import it only where it was
  /// exported.
  ///
  /// FFTW keeps one wisdom per precision for the whole process, which it does
  /// not synchronize with planning in other isolates. This applies to
  /// [importWisdom] and [forgetWisdom] as well.
  static String exportWisdom() => exportFloatWisdom();

  /// Adds the single precision wisdom from [exportWisdom] to the wisdom of the
  /// planner.
  ///
  /// Returns `false` if [wisdom] could not be read, for example because it is
  /// from the other precision.
  static bool importWisdom(String wisdom) => importFloatWisdom(wisdom);

  /// Forgets the single precision wisdom accumulated by the planner and
  /// imported with [importWisdom].
  ///
  /// Existing plans stay valid.
  static void forgetWisdom() => forgetFloatWisdom();

  /// Creates a 1D complex-to-complex `f32` plan of size [n].
  factory FftPlanF32.c2c1d(
    int n, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.c2cNd(
    <int>[n],
    direction: direction,
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 2D complex-to-complex `f32` plan of size [n0] x [n1].
  factory FftPlanF32.c2c2d(
    int n0,
    int n1, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.c2cNd(
    <int>[n0, n1],
    direction: direction,
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 3D complex-to-complex `f32` plan of size [n0] x [n1] x [n2].
  factory FftPlanF32.c2c3d(
    int n0,
    int n1,
    int n2, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.c2cNd(
    <int>[n0, n1, n2],
    direction: direction,
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates an N-dimensional complex-to-complex `f32` plan of [shape].
  factory FftPlanF32.c2cNd(
    List<int> shape, {
    FftDirection direction = FftDirection.forward,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    ensureFloatPlannerThreadSafe();
    final elems = _shapeProduct(shape);
    final inBuf = AlignedBufferF32.complex(elems);
    final outBuf = inPlace ? inBuf : AlignedBufferF32.complex(elems);
    try {
      final sign = _directionSign(direction);
      final sfftw.fftwf_plan plan;
      if (shape.length == 1) {
        plan = sfftw.fftwf_plan_dft_1d(
          shape[0],
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          sign,
          flags,
        );
      } else if (shape.length == 2) {
        plan = sfftw.fftwf_plan_dft_2d(
          shape[0],
          shape[1],
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          sign,
          flags,
        );
      } else if (shape.length == 3) {
        plan = sfftw.fftwf_plan_dft_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          sign,
          flags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
          }
          return sfftw.fftwf_plan_dft(
            shape.length,
            dimsPtr,
            inBuf.pointer.cast<fftw_types.fftwf_complex>(),
            outBuf.pointer.cast<fftw_types.fftwf_complex>(),
            sign,
            flags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException(
          'Failed to create f32 c2cNd plan for shape $shape.',
        );
      }
      final scalarLen = elems * 2;
      return FftPlanF32._(
        plan,
        kind: _TransformKind.c2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: false,
        minInScalars: scalarLen,
        defaultInScalars: scalarLen,
        minOutScalars: scalarLen,
        defaultOutScalars: scalarLen,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a 1D real-to-complex `f32` plan of size [n].
  factory FftPlanF32.r2c1d(
    int n, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.r2cNd(<int>[n], inPlace: inPlace, flags: flags);

  /// Creates a 2D real-to-complex `f32` plan of size [n0] x [n1].
  factory FftPlanF32.r2c2d(
    int n0,
    int n1, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.r2cNd(<int>[n0, n1], inPlace: inPlace, flags: flags);

  /// Creates a 3D real-to-complex `f32` plan of size [n0] x [n1] x [n2].
  factory FftPlanF32.r2c3d(
    int n0,
    int n1,
    int n2, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.r2cNd(<int>[n0, n1, n2], inPlace: inPlace, flags: flags);

  /// Creates an N-dimensional real-to-complex `f32` plan of [shape].
  factory FftPlanF32.r2cNd(
    List<int> shape, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    ensureFloatPlannerThreadSafe();
    final cElems = _r2cComplexElementCount(shape);
    final paddedScalars = cElems * 2;
    final logicalRealScalars = _shapeProduct(shape);
    final inScalars = inPlace ? paddedScalars : logicalRealScalars;
    final inBuf = inPlace
        ? AlignedBufferF32(paddedScalars)
        : AlignedBufferF32(logicalRealScalars);
    final outBuf = inPlace ? inBuf : AlignedBufferF32.complex(cElems);
    try {
      final sfftw.fftwf_plan plan;
      if (shape.length == 1) {
        plan = sfftw.fftwf_plan_dft_r2c_1d(
          shape[0],
          inBuf.pointer,
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          flags,
        );
      } else if (shape.length == 2) {
        plan = sfftw.fftwf_plan_dft_r2c_2d(
          shape[0],
          shape[1],
          inBuf.pointer,
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          flags,
        );
      } else if (shape.length == 3) {
        plan = sfftw.fftwf_plan_dft_r2c_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer,
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          flags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
          }
          return sfftw.fftwf_plan_dft_r2c(
            shape.length,
            dimsPtr,
            inBuf.pointer,
            outBuf.pointer.cast<fftw_types.fftwf_complex>(),
            flags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException(
          'Failed to create f32 r2cNd plan for shape $shape.',
        );
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.r2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: false,
        minInScalars: inScalars,
        defaultInScalars: inScalars,
        minOutScalars: paddedScalars,
        defaultOutScalars: paddedScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a 1D complex-to-real `f32` plan of logical real size [n].
  factory FftPlanF32.c2r1d(
    int n, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.c2rNd(
    <int>[n],
    inPlace: inPlace,
    preserveInput: preserveInput,
    flags: flags,
  );

  /// Creates a 2D complex-to-real `f32` plan of logical real size [n0] x [n1].
  factory FftPlanF32.c2r2d(
    int n0,
    int n1, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.c2rNd(
    <int>[n0, n1],
    inPlace: inPlace,
    preserveInput: preserveInput,
    flags: flags,
  );

  /// Creates a 3D complex-to-real `f32` plan of logical real size
  /// [n0] x [n1] x [n2].
  factory FftPlanF32.c2r3d(
    int n0,
    int n1,
    int n2, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.c2rNd(
    <int>[n0, n1, n2],
    inPlace: inPlace,
    preserveInput: preserveInput,
    flags: flags,
  );

  /// Creates an N-dimensional complex-to-real `f32` plan of logical real
  /// [shape].
  factory FftPlanF32.c2rNd(
    List<int> shape, {
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    final effectivePreserve =
        preserveInput || ((flags & dfftw.FFTW_PRESERVE_INPUT) != 0);
    _validateFlagsForInPlaceC2r(
      inPlace: inPlace,
      preserveInput: effectivePreserve,
    );
    ensureFloatPlannerThreadSafe();
    final cElems = _r2cComplexElementCount(shape);
    final cScalars = cElems * 2;
    final logicalRealScalars = _shapeProduct(shape);
    final outScalars = inPlace ? cScalars : logicalRealScalars;
    final inBuf = AlignedBufferF32.complex(cElems);
    final outBuf = inPlace ? inBuf : AlignedBufferF32(logicalRealScalars);
    final nativeFlags = flags & ~dfftw.FFTW_PRESERVE_INPUT;
    try {
      final sfftw.fftwf_plan plan;
      if (shape.length == 1) {
        plan = sfftw.fftwf_plan_dft_c2r_1d(
          shape[0],
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          outBuf.pointer,
          nativeFlags,
        );
      } else if (shape.length == 2) {
        plan = sfftw.fftwf_plan_dft_c2r_2d(
          shape[0],
          shape[1],
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          outBuf.pointer,
          nativeFlags,
        );
      } else if (shape.length == 3) {
        plan = sfftw.fftwf_plan_dft_c2r_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          outBuf.pointer,
          nativeFlags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
          }
          return sfftw.fftwf_plan_dft_c2r(
            shape.length,
            dimsPtr,
            inBuf.pointer.cast<fftw_types.fftwf_complex>(),
            outBuf.pointer,
            nativeFlags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException(
          'Failed to create f32 c2rNd plan for shape $shape.',
        );
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.c2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: effectivePreserve,
        isMany: false,
        minInScalars: cScalars,
        defaultInScalars: cScalars,
        minOutScalars: outScalars,
        defaultOutScalars: outScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a 1D real-to-real `f32` plan of size [n] and [kind].
  factory FftPlanF32.r2r1d(
    int n,
    R2rKind kind, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.r2rNd(
    <int>[n],
    <R2rKind>[kind],
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 2D real-to-real `f32` plan of size [n0] x [n1].
  factory FftPlanF32.r2r2d(
    int n0,
    int n1,
    R2rKind kind0,
    R2rKind kind1, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.r2rNd(
    <int>[n0, n1],
    <R2rKind>[kind0, kind1],
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates a 3D real-to-real `f32` plan of size [n0] x [n1] x [n2].
  factory FftPlanF32.r2r3d(
    int n0,
    int n1,
    int n2,
    R2rKind kind0,
    R2rKind kind1,
    R2rKind kind2, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) => FftPlanF32.r2rNd(
    <int>[n0, n1, n2],
    <R2rKind>[kind0, kind1, kind2],
    inPlace: inPlace,
    flags: flags,
  );

  /// Creates an N-dimensional real-to-real `f32` plan of [shape] and [kinds].
  factory FftPlanF32.r2rNd(
    List<int> shape,
    List<R2rKind> kinds, {
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    _validateR2rKinds(shape, kinds);
    ensureFloatPlannerThreadSafe();
    final elems = _shapeProduct(shape);
    final inBuf = AlignedBufferF32(elems);
    final outBuf = inPlace ? inBuf : AlignedBufferF32(elems);
    try {
      final sfftw.fftwf_plan plan;
      if (shape.length == 1) {
        plan = sfftw.fftwf_plan_r2r_1d(
          shape[0],
          inBuf.pointer,
          outBuf.pointer,
          _r2rKindCode(kinds[0]),
          flags,
        );
      } else if (shape.length == 2) {
        plan = sfftw.fftwf_plan_r2r_2d(
          shape[0],
          shape[1],
          inBuf.pointer,
          outBuf.pointer,
          _r2rKindCode(kinds[0]),
          _r2rKindCode(kinds[1]),
          flags,
        );
      } else if (shape.length == 3) {
        plan = sfftw.fftwf_plan_r2r_3d(
          shape[0],
          shape[1],
          shape[2],
          inBuf.pointer,
          outBuf.pointer,
          _r2rKindCode(kinds[0]),
          _r2rKindCode(kinds[1]),
          _r2rKindCode(kinds[2]),
          flags,
        );
      } else {
        plan = using((arena) {
          final dimsPtr = arena<ffi.Int>(shape.length);
          final kindsPtr = arena<ffi.UnsignedInt>(kinds.length);
          for (var i = 0; i < shape.length; i++) {
            dimsPtr[i] = shape[i];
            kindsPtr[i] = _r2rKindCode(kinds[i]);
          }
          return sfftw.fftwf_plan_r2r(
            shape.length,
            dimsPtr,
            inBuf.pointer,
            outBuf.pointer,
            kindsPtr,
            flags,
          );
        });
      }
      if (plan == ffi.nullptr) {
        throw FftwException(
          'Failed to create f32 r2rNd plan for shape $shape.',
        );
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.r2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: false,
        minInScalars: elems,
        defaultInScalars: elems,
        minOutScalars: elems,
        defaultOutScalars: elems,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided complex-to-complex `f32` plan.
  factory FftPlanF32.manyC2c(
    List<int> shape,
    int howmany, {
    FftDirection direction = FftDirection.forward,
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    final bounds = _computeManyBounds(
      kind: _TransformKind.c2c,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureFloatPlannerThreadSafe();
    final effIdist = idist ?? (_shapeProduct(inembed ?? shape) * istride);
    final effOdist = odist ?? (_shapeProduct(onembed ?? shape) * ostride);
    final inBuf = AlignedBufferF32(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBufferF32(bounds.scratchOutScalars);
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(shape.length);
        for (var i = 0; i < shape.length; i++) {
          nPtr[i] = shape[i];
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(inembed.length);
          for (var i = 0; i < inembed.length; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(onembed.length);
          for (var i = 0; i < onembed.length; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return sfftw.fftwf_plan_many_dft(
          shape.length,
          nPtr,
          howmany,
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          inPtr,
          istride,
          effIdist,
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          onPtr,
          ostride,
          effOdist,
          _directionSign(direction),
          flags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create f32 manyC2c plan.');
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.c2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided real-to-complex `f32` plan.
  factory FftPlanF32.manyR2c(
    List<int> shape,
    int howmany, {
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    final bounds = _computeManyBounds(
      kind: _TransformKind.r2c,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureFloatPlannerThreadSafe();
    final rank = shape.length;
    final defaultInShape = inPlace
        ? <int>[...shape.sublist(0, rank - 1), 2 * (shape.last ~/ 2 + 1)]
        : shape;
    final outLogical = <int>[
      ...shape.sublist(0, rank - 1),
      shape.last ~/ 2 + 1,
    ];
    final effIdist =
        idist ?? (_shapeProduct(inembed ?? defaultInShape) * istride);
    final effOdist = odist ?? (_shapeProduct(onembed ?? outLogical) * ostride);
    final inBuf = AlignedBufferF32(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBufferF32(bounds.scratchOutScalars);
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(rank);
        for (var i = 0; i < rank; i++) {
          nPtr[i] = shape[i];
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return sfftw.fftwf_plan_many_dft_r2c(
          rank,
          nPtr,
          howmany,
          inBuf.pointer,
          inPtr,
          istride,
          effIdist,
          outBuf.pointer.cast<fftw_types.fftwf_complex>(),
          onPtr,
          ostride,
          effOdist,
          flags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create f32 manyR2c plan.');
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.r2c,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided complex-to-real `f32` plan.
  factory FftPlanF32.manyC2r(
    List<int> shape,
    int howmany, {
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    bool preserveInput = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    final effectivePreserve =
        preserveInput || ((flags & dfftw.FFTW_PRESERVE_INPUT) != 0);
    _validateFlagsForInPlaceC2r(
      inPlace: inPlace,
      preserveInput: effectivePreserve,
    );
    final bounds = _computeManyBounds(
      kind: _TransformKind.c2r,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureFloatPlannerThreadSafe();
    final rank = shape.length;
    final inLogical = <int>[...shape.sublist(0, rank - 1), shape.last ~/ 2 + 1];
    final defaultOutShape = inPlace
        ? <int>[...shape.sublist(0, rank - 1), 2 * (shape.last ~/ 2 + 1)]
        : shape;
    final effIdist = idist ?? (_shapeProduct(inembed ?? inLogical) * istride);
    final effOdist =
        odist ?? (_shapeProduct(onembed ?? defaultOutShape) * ostride);
    final inBuf = AlignedBufferF32(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBufferF32(bounds.scratchOutScalars);
    final nativeFlags = flags & ~dfftw.FFTW_PRESERVE_INPUT;
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(rank);
        for (var i = 0; i < rank; i++) {
          nPtr[i] = shape[i];
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return sfftw.fftwf_plan_many_dft_c2r(
          rank,
          nPtr,
          howmany,
          inBuf.pointer.cast<fftw_types.fftwf_complex>(),
          inPtr,
          istride,
          effIdist,
          outBuf.pointer,
          onPtr,
          ostride,
          effOdist,
          nativeFlags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create f32 manyC2r plan.');
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.c2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: effectivePreserve,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  /// Creates a batched strided real-to-real `f32` plan.
  factory FftPlanF32.manyR2r(
    List<int> shape,
    int howmany,
    List<R2rKind> kinds, {
    List<int>? inembed,
    int istride = 1,
    int? idist,
    List<int>? onembed,
    int ostride = 1,
    int? odist,
    bool inPlace = false,
    int flags = dfftw.FFTW_ESTIMATE,
  }) {
    _validateShape(shape);
    _validateR2rKinds(shape, kinds);
    final bounds = _computeManyBounds(
      kind: _TransformKind.r2r,
      shape: shape,
      howmany: howmany,
      inembed: inembed,
      istride: istride,
      idist: idist,
      onembed: onembed,
      ostride: ostride,
      odist: odist,
      inPlace: inPlace,
    );
    ensureFloatPlannerThreadSafe();
    final rank = shape.length;
    final effIdist = idist ?? (_shapeProduct(inembed ?? shape) * istride);
    final effOdist = odist ?? (_shapeProduct(onembed ?? shape) * ostride);
    final inBuf = AlignedBufferF32(bounds.scratchInScalars);
    final outBuf = inPlace ? inBuf : AlignedBufferF32(bounds.scratchOutScalars);
    try {
      final plan = using((arena) {
        final nPtr = arena<ffi.Int>(rank);
        final kindsPtr = arena<ffi.UnsignedInt>(rank);
        for (var i = 0; i < rank; i++) {
          nPtr[i] = shape[i];
          kindsPtr[i] = _r2rKindCode(kinds[i]);
        }
        var inPtr = ffi.nullptr.cast<ffi.Int>();
        if (inembed != null) {
          inPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            inPtr[i] = inembed[i];
          }
        }
        var onPtr = ffi.nullptr.cast<ffi.Int>();
        if (onembed != null) {
          onPtr = arena<ffi.Int>(rank);
          for (var i = 0; i < rank; i++) {
            onPtr[i] = onembed[i];
          }
        }
        return sfftw.fftwf_plan_many_r2r(
          rank,
          nPtr,
          howmany,
          inBuf.pointer,
          inPtr,
          istride,
          effIdist,
          outBuf.pointer,
          onPtr,
          ostride,
          effOdist,
          kindsPtr,
          flags,
        );
      });
      if (plan == ffi.nullptr) {
        throw FftwException('Failed to create f32 manyR2r plan.');
      }
      return FftPlanF32._(
        plan,
        kind: _TransformKind.r2r,
        shape: shape,
        inPlace: inPlace,
        preserveInput: false,
        isMany: true,
        minInScalars: bounds.minInScalars,
        defaultInScalars: bounds.defaultInScalars,
        minOutScalars: bounds.minOutScalars,
        defaultOutScalars: bounds.defaultOutScalars,
      );
    } finally {
      inBuf.dispose();
      if (!identical(outBuf, inBuf)) {
        outBuf.dispose();
      }
    }
  }

  static final ffi.NativeFinalizer _finalizer = ffi.NativeFinalizer(
    sfftw.fftwfAddresses.fftwf_destroy_plan.cast<ffi.NativeFinalizerFunction>(),
  );

  final sfftw.fftwf_plan _plan;
  final _TransformKind _kind;
  final List<int> _shape;
  final bool _preserveInput;
  final bool _isMany;
  final int _minInScalars;
  final int _defaultInScalars;
  final int _minOutScalars;
  final int _defaultOutScalars;
  bool _disposed = false;

  /// Whether this plan was configured for in-place execution.
  final bool inPlace;

  /// Unmodifiable logical transform dimensions.
  List<int> get shape => _shape;

  /// Number of dimensions in [shape].
  int get rank => _shape.length;

  /// Expected input scalar length (`float`s).
  int get inputLength => _defaultInScalars;

  /// Expected output scalar length (`float`s).
  int get outputLength => _defaultOutScalars;

  /// Whether [dispose] has been called on this plan.
  bool get isDisposed => _disposed;

  /// Executes this plan using SIMD-aligned [AlignedBufferF32] instances.
  void execute(AlignedBufferF32 input, [AlignedBufferF32? output]) {
    _ensureNotDisposed();
    if (input.isDisposed) {
      throw StateError('Input AlignedBufferF32 has already been disposed.');
    }
    if (inPlace) {
      if (output != null && !identical(input, output)) {
        throw ArgumentError(
          'In-place plan cannot execute with distinct input and output buffers.',
        );
      }
      final required = math.max(_minInScalars, _minOutScalars);
      if (input.length < required) {
        throw ArgumentError.value(
          input.length,
          'input.length',
          'Expected at least $required scalars for in-place execution.',
        );
      }
      _executePointers(input.pointer, input.pointer);
      _keepAlive(this);
      _keepAlive(input);
      return;
    }

    if (output == null) {
      throw ArgumentError(
        'Out-of-place plan requires a non-null output AlignedBufferF32.',
      );
    }
    if (output.isDisposed) {
      throw StateError('Output AlignedBufferF32 has already been disposed.');
    }
    if (identical(input, output)) {
      throw ArgumentError(
        'Out-of-place plan cannot execute with identical input/output buffers.',
      );
    }
    if (input.length < _minInScalars) {
      throw ArgumentError.value(
        input.length,
        'input.length',
        'Expected at least $_minInScalars scalars, got ${input.length}.',
      );
    }
    if (output.length < _minOutScalars) {
      throw ArgumentError.value(
        output.length,
        'output.length',
        'Expected at least $_minOutScalars scalars, got ${output.length}.',
      );
    }

    if (_preserveInput && _kind == _TransformKind.c2r) {
      final scratch = AlignedBufferF32(input.length);
      try {
        scratch.asTypedList().setRange(0, input.length, input.asTypedList());
        _executePointers(scratch.pointer, output.pointer);
      } finally {
        scratch.dispose();
      }
    } else {
      _executePointers(input.pointer, output.pointer);
    }
    _keepAlive(this);
    _keepAlive(input);
    _keepAlive(output);
  }

  /// Executes this plan on Dart [Float32List] buffers (including views with
  /// non-zero `offsetInBytes`).
  Float32List executeList(Float32List input, [Float32List? output]) {
    _ensureNotDisposed();
    if (_isMany) {
      if (input.length < _minInScalars) {
        throw ArgumentError.value(
          input.length,
          'input.length',
          'Expected at least $_minInScalars scalars, got ${input.length}.',
        );
      }
      if (output != null && output.length < _minOutScalars) {
        throw ArgumentError.value(
          output.length,
          'output.length',
          'Expected at least $_minOutScalars scalars, got ${output.length}.',
        );
      }
    } else {
      if (input.length != _defaultInScalars) {
        throw ArgumentError.value(
          input.length,
          'input.length',
          'Expected $_defaultInScalars scalars, got ${input.length}.',
        );
      }
      if (output != null && output.length != _defaultOutScalars) {
        throw ArgumentError.value(
          output.length,
          'output.length',
          'Expected $_defaultOutScalars scalars, got ${output.length}.',
        );
      }
    }

    final outTarget = output ?? Float32List(_defaultOutScalars);
    final inBufLen = inPlace
        ? math.max(input.length, math.max(_defaultOutScalars, _minOutScalars))
        : math.max(input.length, _minInScalars);
    final inBuf = AlignedBufferF32(inBufLen);
    inBuf.asTypedList().setRange(0, input.length, input);
    if (inPlace) {
      try {
        _executePointers(inBuf.pointer, inBuf.pointer);
        final outCount = math.min(outTarget.length, inBufLen);
        outTarget.setRange(0, outCount, inBuf.asTypedList());
      } finally {
        inBuf.dispose();
      }
      _keepAlive(this);
      return outTarget;
    }

    final outBufLen = math.max(outTarget.length, _minOutScalars);
    final outBuf = AlignedBufferF32(outBufLen);
    try {
      _executePointers(inBuf.pointer, outBuf.pointer);
      outTarget.setRange(0, outTarget.length, outBuf.asTypedList());
    } finally {
      inBuf.dispose();
      outBuf.dispose();
    }
    _keepAlive(this);
    return outTarget;
  }

  /// Releases the underlying FFTW3 `f32` plan immediately (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _finalizer.detach(this);
    sfftw.fftwf_destroy_plan(_plan);
  }

  void _executePointers(
    ffi.Pointer<ffi.Float> inPtr,
    ffi.Pointer<ffi.Float> outPtr,
  ) {
    switch (_kind) {
      case _TransformKind.c2c:
        sfftw.fftwf_execute_dft(
          _plan,
          inPtr.cast<fftw_types.fftwf_complex>(),
          outPtr.cast<fftw_types.fftwf_complex>(),
        );
      case _TransformKind.r2c:
        sfftw.fftwf_execute_dft_r2c(
          _plan,
          inPtr,
          outPtr.cast<fftw_types.fftwf_complex>(),
        );
      case _TransformKind.c2r:
        sfftw.fftwf_execute_dft_c2r(
          _plan,
          inPtr.cast<fftw_types.fftwf_complex>(),
          outPtr,
        );
      case _TransformKind.r2r:
        sfftw.fftwf_execute_r2r(_plan, inPtr, outPtr);
    }
  }

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('FftPlanF32 has already been disposed.');
    }
  }
}
