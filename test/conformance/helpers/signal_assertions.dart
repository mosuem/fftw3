import 'dart:math' as math;
import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

/// Differential precision tolerances from `ORIGINAL_REQUEST.md` & `TEST_INFRA.md`.
const double kTolF64 = 1e-10;
const double kTolF32 = 1e-4;

/// Tighter internal parity tolerances when comparing raw vs high-level paths
/// backed by the same native library.
const double kParityTolF64 = 1e-13;
const double kParityTolF32 = 1e-6;

/// Sentinel values for verifying in-place padding and untouched strided slots.
const double kPadSentinel = 999.0;
const double kStrideSentinelRe = 777.0;
const double kStrideSentinelIm = 888.0;

/// All 8 discrete cosine and sine transforms (DCT-I..IV, DST-I..IV).
const List<R2rKind> kAllDctDstKinds = <R2rKind>[
  R2rKind.dct1,
  R2rKind.dct2,
  R2rKind.dct3,
  R2rKind.dct4,
  R2rKind.dst1,
  R2rKind.dst2,
  R2rKind.dst3,
  R2rKind.dst4,
];

const List<R2rKind> kAllDctKinds = <R2rKind>[
  R2rKind.dct1,
  R2rKind.dct2,
  R2rKind.dct3,
  R2rKind.dct4,
];

const List<R2rKind> kAllDstKinds = <R2rKind>[
  R2rKind.dst1,
  R2rKind.dst2,
  R2rKind.dst3,
  R2rKind.dst4,
];

/// All 7 DCT/DST kinds valid at `N == 1` (everything except `dct1` / `REDFT00`).
const List<R2rKind> kValidN1R2rKinds = <R2rKind>[
  R2rKind.dct2,
  R2rKind.dct3,
  R2rKind.dct4,
  R2rKind.dst1,
  R2rKind.dst2,
  R2rKind.dst3,
  R2rKind.dst4,
];

/// Converts [R2rKind] to the canonical `oracle.py` string name.
String r2rKindToOracleName(R2rKind kind) {
  switch (kind) {
    case R2rKind.r2hc:
      return 'r2hc';
    case R2rKind.hc2r:
      return 'hc2r';
    case R2rKind.dht:
      return 'dht';
    case R2rKind.dct1:
      return 'dct1';
    case R2rKind.dct2:
      return 'dct2';
    case R2rKind.dct3:
      return 'dct3';
    case R2rKind.dct4:
      return 'dct4';
    case R2rKind.dst1:
      return 'dst1';
    case R2rKind.dst2:
      return 'dst2';
    case R2rKind.dst3:
      return 'dst3';
    case R2rKind.dst4:
      return 'dst4';
  }
}

/// Returns the mathematical inverse [R2rKind] for unnormalized round-trip tests.
R2rKind inverseR2rKind(R2rKind kind) {
  switch (kind) {
    case R2rKind.r2hc:
      return R2rKind.hc2r;
    case R2rKind.hc2r:
      return R2rKind.r2hc;
    case R2rKind.dht:
      return R2rKind.dht;
    case R2rKind.dct1:
      return R2rKind.dct1;
    case R2rKind.dct2:
      return R2rKind.dct3;
    case R2rKind.dct3:
      return R2rKind.dct2;
    case R2rKind.dct4:
      return R2rKind.dct4;
    case R2rKind.dst1:
      return R2rKind.dst1;
    case R2rKind.dst2:
      return R2rKind.dst3;
    case R2rKind.dst3:
      return R2rKind.dst2;
    case R2rKind.dst4:
      return R2rKind.dst4;
  }
}

/// Unnormalized 1D R2R round-trip scaling factor for [kind] at length [n].
int r2rRoundTripScale1d(int n, R2rKind kind) {
  switch (kind) {
    case R2rKind.dct1:
      return 2 * (n - 1);
    case R2rKind.dst1:
      return 2 * (n + 1);
    case R2rKind.dct2:
    case R2rKind.dct3:
    case R2rKind.dct4:
    case R2rKind.dst2:
    case R2rKind.dst3:
    case R2rKind.dst4:
      return 2 * n;
    case R2rKind.r2hc:
    case R2rKind.hc2r:
    case R2rKind.dht:
      return n;
  }
}

/// Product of per-axis unnormalized R2R round-trip scales across [shape].
int r2rRoundTripScale(List<int> shape, List<R2rKind> kinds) {
  if (shape.length != kinds.length) {
    throw ArgumentError('shape.length != kinds.length');
  }
  var scale = 1;
  for (var i = 0; i < shape.length; i++) {
    scale *= r2rRoundTripScale1d(shape[i], kinds[i]);
  }
  return scale;
}

/// Exact `N == 1` scale factor for all valid DCT/DST kinds (`y = factor * x`).
double r2rN1ScaleFactor(R2rKind kind) {
  switch (kind) {
    case R2rKind.dct2:
    case R2rKind.dst1:
    case R2rKind.dst2:
      return 2.0;
    case R2rKind.dct3:
    case R2rKind.dst3:
    case R2rKind.r2hc:
    case R2rKind.hc2r:
    case R2rKind.dht:
      return 1.0;
    case R2rKind.dct4:
    case R2rKind.dst4:
      return math.sqrt2;
    case R2rKind.dct1:
      throw ArgumentError('REDFT00 (dct1) is undefined at N=1');
  }
}

// ---------------------------------------------------------------------------
// Deterministic seeded signal generators (values in [-scale, +scale])
// ---------------------------------------------------------------------------

Float64List realSignalF64(int length, {int seed = 1001, double scale = 1.0}) {
  final rng = math.Random(seed);
  final out = Float64List(length);
  for (var i = 0; i < length; i++) {
    out[i] = (rng.nextDouble() * 2.0 - 1.0) * scale;
  }
  return out;
}

Float32List realSignalF32(int length, {int seed = 1001, double scale = 1.0}) {
  final rng = math.Random(seed);
  final out = Float32List(length);
  for (var i = 0; i < length; i++) {
    out[i] = (rng.nextDouble() * 2.0 - 1.0) * scale;
  }
  return out;
}

Float64List complexSignalF64(
  int complexLength, {
  int seed = 2001,
  double scale = 1.0,
}) => realSignalF64(2 * complexLength, seed: seed, scale: scale);

Float32List complexSignalF32(
  int complexLength, {
  int seed = 2001,
  double scale = 1.0,
}) => realSignalF32(2 * complexLength, seed: seed, scale: scale);

Float64List constantSignalF64(int length, double value) {
  final out = Float64List(length);
  out.fillRange(0, length, value);
  return out;
}

Float32List constantSignalF32(int length, double value) {
  final out = Float32List(length);
  out.fillRange(0, length, value);
  return out;
}

Float64List impulseRealF64(
  int length, {
  int index = 0,
  double amplitude = 1.0,
}) {
  final out = Float64List(length);
  out[index] = amplitude;
  return out;
}

Float32List impulseRealF32(
  int length, {
  int index = 0,
  double amplitude = 1.0,
}) {
  final out = Float32List(length);
  out[index] = amplitude;
  return out;
}

Float64List impulseComplexF64(
  int complexLength, {
  int index = 0,
  double re = 1.0,
  double im = 0.0,
}) {
  final out = Float64List(2 * complexLength);
  out[2 * index] = re;
  out[2 * index + 1] = im;
  return out;
}

Float32List impulseComplexF32(
  int complexLength, {
  int index = 0,
  double re = 1.0,
  double im = 0.0,
}) {
  final out = Float32List(2 * complexLength);
  out[2 * index] = re;
  out[2 * index + 1] = im;
  return out;
}

Float64List nyquistRealF64(int length) {
  final out = Float64List(length);
  for (var i = 0; i < length; i++) {
    out[i] = i.isEven ? 1.0 : -1.0;
  }
  return out;
}

Float32List nyquistRealF32(int length) {
  final out = Float32List(length);
  for (var i = 0; i < length; i++) {
    out[i] = i.isEven ? 1.0 : -1.0;
  }
  return out;
}

Float64List realToInterleavedComplexF64(List<double> real) {
  final out = Float64List(2 * real.length);
  for (var i = 0; i < real.length; i++) {
    out[2 * i] = real[i];
  }
  return out;
}

Float32List realToInterleavedComplexF32(List<double> real) {
  final out = Float32List(2 * real.length);
  for (var i = 0; i < real.length; i++) {
    out[2 * i] = real[i];
  }
  return out;
}

/// Converts any [List<double>] (such as `Float32List` or `Float64List`) into
/// a plain JSON-safe `List<double>`.
List<double> toDoubleList(List<double> values) =>
    List<double>.generate(values.length, (i) => values[i], growable: false);

// ---------------------------------------------------------------------------
// Shape, R2C/C2R in-place padding, and `plan_many_*` indexing utilities
// ---------------------------------------------------------------------------

int shapeProduct(List<int> shape) {
  var prod = 1;
  for (final d in shape) {
    prod *= d;
  }
  return prod;
}

List<int> r2cComplexShape(List<int> realShape) => <int>[
  ...realShape.sublist(0, realShape.length - 1),
  realShape.last ~/ 2 + 1,
];

int r2cComplexCount(List<int> realShape) =>
    shapeProduct(r2cComplexShape(realShape));

int r2cInPlaceRealLength(List<int> realShape) {
  final outer = shapeProduct(realShape) ~/ realShape.last;
  return outer * 2 * (realShape.last ~/ 2 + 1);
}

/// Packs a logical row-major real tensor [logical] of [shape] into an FFTW3
/// in-place padded R2C buffer of length `outer * 2 * (n_last ~/ 2 + 1)`,
/// filling unused trailing columns of every row with [padSentinel].
Float64List packInPlaceR2cF64(
  Float64List logical,
  List<int> shape, {
  double padSentinel = kPadSentinel,
}) {
  final nLast = shape.last;
  final outer = shapeProduct(shape) ~/ nLast;
  final rowStride = 2 * (nLast ~/ 2 + 1);
  final out = Float64List(outer * rowStride);
  out.fillRange(0, out.length, padSentinel);
  for (var r = 0; r < outer; r++) {
    for (var c = 0; c < nLast; c++) {
      out[r * rowStride + c] = logical[r * nLast + c];
    }
  }
  return out;
}

Float32List packInPlaceR2cF32(
  Float32List logical,
  List<int> shape, {
  double padSentinel = kPadSentinel,
}) {
  final nLast = shape.last;
  final outer = shapeProduct(shape) ~/ nLast;
  final rowStride = 2 * (nLast ~/ 2 + 1);
  final out = Float32List(outer * rowStride);
  out.fillRange(0, out.length, padSentinel);
  for (var r = 0; r < outer; r++) {
    for (var c = 0; c < nLast; c++) {
      out[r * rowStride + c] = logical[r * nLast + c];
    }
  }
  return out;
}

/// Extracts the logical real slice of [shape] from a padded in-place C2R output.
Float64List unpackInPlaceC2rF64(List<double> padded, List<int> shape) {
  final nLast = shape.last;
  final outer = shapeProduct(shape) ~/ nLast;
  final rowStride = 2 * (nLast ~/ 2 + 1);
  final out = Float64List(outer * nLast);
  for (var r = 0; r < outer; r++) {
    for (var c = 0; c < nLast; c++) {
      out[r * nLast + c] = padded[r * rowStride + c];
    }
  }
  return out;
}

Float32List unpackInPlaceC2rF32(List<double> padded, List<int> shape) {
  final nLast = shape.last;
  final outer = shapeProduct(shape) ~/ nLast;
  final rowStride = 2 * (nLast ~/ 2 + 1);
  final out = Float32List(outer * nLast);
  for (var r = 0; r < outer; r++) {
    for (var c = 0; c < nLast; c++) {
      out[r * nLast + c] = padded[r * rowStride + c];
    }
  }
  return out;
}

/// Exact FFTW3 `mktensor_rowmajor` strides: ignores `embed[0]`.
List<int> rowMajorStrides(List<int> embed, int stride) {
  final rank = embed.length;
  final strides = List<int>.filled(rank, 0);
  strides[rank - 1] = stride;
  for (var i = rank - 1; i > 0; i--) {
    strides[i - 1] = strides[i] * embed[i];
  }
  return strides;
}

/// Returns every active logical element index (in element units: real for real
/// arrays, complex for complex arrays) accessed by an FFTW3 `plan_many_*` plan.
List<int> manyActiveIndices(
  List<int> logicalShape,
  int howmany, {
  int stride = 1,
  required int dist,
  List<int>? embed,
}) {
  final effEmbed = embed ?? logicalShape;
  final axisStrides = rowMajorStrides(effEmbed, stride);
  final perBatch = shapeProduct(logicalShape);
  final indices = <int>[];
  final coords = List<int>.filled(logicalShape.length, 0);

  for (var b = 0; b < howmany; b++) {
    final base = b * dist;
    for (var linear = 0; linear < perBatch; linear++) {
      var rem = linear;
      for (var ax = logicalShape.length - 1; ax >= 0; ax--) {
        coords[ax] = rem % logicalShape[ax];
        rem ~/= logicalShape[ax];
      }
      var idx = base;
      for (var ax = 0; ax < logicalShape.length; ax++) {
        idx += coords[ax] * axisStrides[ax];
      }
      indices.add(idx);
    }
  }
  return indices;
}

/// Minimum safe buffer length in element units for a `plan_many_*` operand.
int manyMinBufferLength(
  List<int> logicalShape,
  int howmany, {
  int stride = 1,
  required int dist,
  List<int>? embed,
}) {
  if (howmany == 0) return 0;
  final effEmbed = embed ?? logicalShape;
  final axisStrides = rowMajorStrides(effEmbed, stride);
  var maxIdx = (howmany - 1) * dist;
  for (var ax = 0; ax < logicalShape.length; ax++) {
    maxIdx += (logicalShape[ax] - 1) * axisStrides[ax];
  }
  final distSpan = howmany * dist;
  return math.max(maxIdx + 1, distSpan);
}

/// Packs flat logical batch data into a real `many` buffer, filling inactive
/// slots with [sentinel].
Float64List packManyRealF64(
  List<double> logicalBatchData,
  List<int> logicalShape,
  int howmany, {
  int stride = 1,
  required int dist,
  List<int>? embed,
  int? bufferLength,
  double sentinel = kPadSentinel,
}) {
  final indices = manyActiveIndices(
    logicalShape,
    howmany,
    stride: stride,
    dist: dist,
    embed: embed,
  );
  final len =
      bufferLength ??
      manyMinBufferLength(
        logicalShape,
        howmany,
        stride: stride,
        dist: dist,
        embed: embed,
      );
  final out = Float64List(len);
  out.fillRange(0, len, sentinel);
  for (var i = 0; i < indices.length; i++) {
    out[indices[i]] = logicalBatchData[i];
  }
  return out;
}

Float32List packManyRealF32(
  List<double> logicalBatchData,
  List<int> logicalShape,
  int howmany, {
  int stride = 1,
  required int dist,
  List<int>? embed,
  int? bufferLength,
  double sentinel = kPadSentinel,
}) {
  final indices = manyActiveIndices(
    logicalShape,
    howmany,
    stride: stride,
    dist: dist,
    embed: embed,
  );
  final len =
      bufferLength ??
      manyMinBufferLength(
        logicalShape,
        howmany,
        stride: stride,
        dist: dist,
        embed: embed,
      );
  final out = Float32List(len);
  out.fillRange(0, len, sentinel);
  for (var i = 0; i < indices.length; i++) {
    out[indices[i]] = logicalBatchData[i];
  }
  return out;
}

/// Packs flat interleaved complex batch data into a complex `many` buffer,
/// filling inactive complex slots with `(sentinelRe, sentinelIm)`.
Float64List packManyComplexF64(
  List<double> logicalComplexBatchData,
  List<int> logicalShape,
  int howmany, {
  int stride = 1,
  required int dist,
  List<int>? embed,
  int? bufferComplexLength,
  double sentinelRe = kStrideSentinelRe,
  double sentinelIm = kStrideSentinelIm,
}) {
  final indices = manyActiveIndices(
    logicalShape,
    howmany,
    stride: stride,
    dist: dist,
    embed: embed,
  );
  final complexLen =
      bufferComplexLength ??
      manyMinBufferLength(
        logicalShape,
        howmany,
        stride: stride,
        dist: dist,
        embed: embed,
      );
  final out = Float64List(2 * complexLen);
  for (var k = 0; k < complexLen; k++) {
    out[2 * k] = sentinelRe;
    out[2 * k + 1] = sentinelIm;
  }
  for (var i = 0; i < indices.length; i++) {
    final cIdx = indices[i];
    out[2 * cIdx] = logicalComplexBatchData[2 * i];
    out[2 * cIdx + 1] = logicalComplexBatchData[2 * i + 1];
  }
  return out;
}

Float32List packManyComplexF32(
  List<double> logicalComplexBatchData,
  List<int> logicalShape,
  int howmany, {
  int stride = 1,
  required int dist,
  List<int>? embed,
  int? bufferComplexLength,
  double sentinelRe = kStrideSentinelRe,
  double sentinelIm = kStrideSentinelIm,
}) {
  final indices = manyActiveIndices(
    logicalShape,
    howmany,
    stride: stride,
    dist: dist,
    embed: embed,
  );
  final complexLen =
      bufferComplexLength ??
      manyMinBufferLength(
        logicalShape,
        howmany,
        stride: stride,
        dist: dist,
        embed: embed,
      );
  final out = Float32List(2 * complexLen);
  for (var k = 0; k < complexLen; k++) {
    out[2 * k] = sentinelRe;
    out[2 * k + 1] = sentinelIm;
  }
  for (var i = 0; i < indices.length; i++) {
    final cIdx = indices[i];
    out[2 * cIdx] = logicalComplexBatchData[2 * i];
    out[2 * cIdx + 1] = logicalComplexBatchData[2 * i + 1];
  }
  return out;
}

Float64List extractManyReal(List<double> buf, List<int> activeIndices) {
  final out = Float64List(activeIndices.length);
  for (var i = 0; i < activeIndices.length; i++) {
    out[i] = buf[activeIndices[i]];
  }
  return out;
}

Float64List extractManyComplex(
  List<double> buf,
  List<int> activeComplexIndices,
) {
  final out = Float64List(2 * activeComplexIndices.length);
  for (var i = 0; i < activeComplexIndices.length; i++) {
    final cIdx = activeComplexIndices[i];
    out[2 * i] = buf[2 * cIdx];
    out[2 * i + 1] = buf[2 * cIdx + 1];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Precision & Bitwise Assertions
// ---------------------------------------------------------------------------

/// Verifies [actual] matches [expected] within [tol] on BOTH relative L2 and
/// scale-normalized L-infinity error, plus exact length and finiteness.
void expectCloseList(
  List<double> actual,
  List<double> expected, {
  required double tol,
  String? reason,
}) {
  expect(
    actual.length,
    equals(expected.length),
    reason:
        '${reason ?? 'Length mismatch'}: '
        'actual=${actual.length}, expected=${expected.length}',
  );

  var maxAbsDiff = 0.0;
  var maxAbsIdx = 0;
  var maxAbsExpected = 0.0;
  var sumSqDiff = 0.0;
  var sumSqExpected = 0.0;

  for (var i = 0; i < actual.length; i++) {
    final a = actual[i];
    final e = expected[i];
    if (!a.isFinite) {
      fail('${reason ?? 'Non-finite actual value'} at index $i: actual=$a');
    }
    if (!e.isFinite) {
      fail('${reason ?? 'Non-finite expected value'} at index $i: expected=$e');
    }
    final diff = (a - e).abs();
    if (diff > maxAbsDiff) {
      maxAbsDiff = diff;
      maxAbsIdx = i;
    }
    final absE = e.abs();
    if (absE > maxAbsExpected) {
      maxAbsExpected = absE;
    }
    sumSqDiff += diff * diff;
    sumSqExpected += e * e;
  }

  final l2Diff = math.sqrt(sumSqDiff);
  final l2Expected = math.sqrt(sumSqExpected);
  final relL2 = l2Diff / math.max(1.0, l2Expected);
  final relMax = maxAbsDiff / math.max(1.0, maxAbsExpected);

  if (!relL2.isFinite || !relMax.isFinite || relL2 > tol || relMax > tol) {
    fail(
      '${reason ?? 'Numeric mismatch'}: '
      'relL2=$relL2, relMax=$relMax, tol=$tol, '
      'maxAbsDiff=$maxAbsDiff at index $maxAbsIdx '
      '(actual=${actual[maxAbsIdx]}, expected=${expected[maxAbsIdx]}), '
      'maxAbsExpected=$maxAbsExpected, l2Expected=$l2Expected',
    );
  }
}

/// Strict absolute elementwise comparison `|actual[i] - expected[i]| <= tol`.
void expectAbsCloseList(
  List<double> actual,
  List<double> expected, {
  required double tol,
  String? reason,
}) {
  expect(
    actual.length,
    equals(expected.length),
    reason:
        '${reason ?? 'Length mismatch'}: '
        'actual=${actual.length}, expected=${expected.length}',
  );

  var maxAbsDiff = 0.0;
  var maxAbsIdx = 0;
  for (var i = 0; i < actual.length; i++) {
    final a = actual[i];
    final e = expected[i];
    if (!a.isFinite) {
      fail('${reason ?? 'Non-finite actual value'} at index $i: actual=$a');
    }
    if (!e.isFinite) {
      fail('${reason ?? 'Non-finite expected value'} at index $i: expected=$e');
    }
    final diff = (a - e).abs();
    if (diff > maxAbsDiff) {
      maxAbsDiff = diff;
      maxAbsIdx = i;
    }
  }
  if (!maxAbsDiff.isFinite || maxAbsDiff > tol) {
    fail(
      '${reason ?? 'Absolute tolerance exceeded'}: '
      'maxAbsDiff=$maxAbsDiff > tol=$tol at index $maxAbsIdx '
      '(actual=${actual[maxAbsIdx]}, expected=${expected[maxAbsIdx]})',
    );
  }
}

/// Compares active elements of a `plan_many_*` output buffer against oracle.
void expectManyActiveClose(
  List<double> actualBuffer,
  List<double> oracleBuffer,
  List<int> activeIndices, {
  required bool isComplex,
  required double tol,
  String? reason,
}) {
  final maxIdx = activeIndices.fold<int>(0, math.max);
  final minRequired = isComplex ? 2 * (maxIdx + 1) : (maxIdx + 1);
  expect(
    actualBuffer.length,
    greaterThanOrEqualTo(minRequired),
    reason:
        '${reason ?? 'many output'}: actual buffer shorter than active span',
  );
  expect(
    oracleBuffer.length,
    greaterThanOrEqualTo(minRequired),
    reason:
        '${reason ?? 'many output'}: oracle buffer shorter than active span',
  );
  final actualActive = isComplex
      ? extractManyComplex(actualBuffer, activeIndices)
      : extractManyReal(actualBuffer, activeIndices);
  final oracleActive = isComplex
      ? extractManyComplex(oracleBuffer, activeIndices)
      : extractManyReal(oracleBuffer, activeIndices);
  expectCloseList(actualActive, oracleActive, tol: tol, reason: reason);
}

void _expectAllFinite(List<double> values, String label, String? reason) {
  for (var i = 0; i < values.length; i++) {
    final v = values[i];
    if (!v.isFinite) {
      fail('${reason ?? 'Non-finite $label value'} at index $i: value=$v');
    }
  }
}

/// Verifies untouched real buffer slots retained exact [sentinel].
void expectUntouchedRealSentinels(
  List<double> buf,
  Set<int> activeIndices,
  double sentinel, {
  String? reason,
}) {
  if (!sentinel.isFinite) {
    fail('${reason ?? 'Non-finite real sentinel'}: sentinel=$sentinel');
  }
  for (var i = 0; i < buf.length; i++) {
    if (!activeIndices.contains(i)) {
      if (!buf[i].isFinite) {
        fail(
          '${reason ?? 'Non-finite untouched real slot'} at index $i: '
          'value=${buf[i]}',
        );
      }
      expect(
        buf[i],
        equals(sentinel),
        reason: '${reason ?? 'Untouched real slot'} modified at index $i',
      );
    }
  }
}

/// Verifies untouched complex buffer slots retained `(sentinelRe, sentinelIm)`.
void expectUntouchedComplexSentinels(
  List<double> buf,
  Set<int> activeComplexIndices, {
  double sentinelRe = kStrideSentinelRe,
  double sentinelIm = kStrideSentinelIm,
  String? reason,
}) {
  if (!sentinelRe.isFinite || !sentinelIm.isFinite) {
    fail(
      '${reason ?? 'Non-finite complex sentinel'}: '
      'sentinelRe=$sentinelRe, sentinelIm=$sentinelIm',
    );
  }
  final complexLen = buf.length ~/ 2;
  for (var k = 0; k < complexLen; k++) {
    if (!activeComplexIndices.contains(k)) {
      if (!buf[2 * k].isFinite || !buf[2 * k + 1].isFinite) {
        fail(
          '${reason ?? 'Non-finite untouched complex slot'} at index $k: '
          're=${buf[2 * k]}, im=${buf[2 * k + 1]}',
        );
      }
      expect(
        buf[2 * k],
        equals(sentinelRe),
        reason: '${reason ?? 'Untouched complex Re'} modified at index $k',
      );
      expect(
        buf[2 * k + 1],
        equals(sentinelIm),
        reason: '${reason ?? 'Untouched complex Im'} modified at index $k',
      );
    }
  }
}

/// Verifies two `Float64List` buffers are bit-for-bit identical.
void expectBitwiseEqualF64(
  Float64List actual,
  Float64List expected, {
  String? reason,
}) {
  expect(actual.length, equals(expected.length), reason: reason);
  final aBytes = actual.buffer.asUint8List(
    actual.offsetInBytes,
    actual.lengthInBytes,
  );
  final eBytes = expected.buffer.asUint8List(
    expected.offsetInBytes,
    expected.lengthInBytes,
  );
  for (var i = 0; i < aBytes.length; i++) {
    if (aBytes[i] != eBytes[i]) {
      fail(
        '${reason ?? 'Float64List mutated'}: byte $i differs '
        '(actual=${aBytes[i]}, expected=${eBytes[i]})',
      );
    }
  }
}

/// Verifies two `Float32List` buffers are bit-for-bit identical.
void expectBitwiseEqualF32(
  Float32List actual,
  Float32List expected, {
  String? reason,
}) {
  expect(actual.length, equals(expected.length), reason: reason);
  final aBytes = actual.buffer.asUint8List(
    actual.offsetInBytes,
    actual.lengthInBytes,
  );
  final eBytes = expected.buffer.asUint8List(
    expected.offsetInBytes,
    expected.lengthInBytes,
  );
  for (var i = 0; i < aBytes.length; i++) {
    if (aBytes[i] != eBytes[i]) {
      fail(
        '${reason ?? 'Float32List mutated'}: byte $i differs '
        '(actual=${aBytes[i]}, expected=${eBytes[i]})',
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Signal Invariants: Parseval, Linearity, Circular Shift, Convolution
// ---------------------------------------------------------------------------

double realEnergy(List<double> x) {
  var sum = 0.0;
  for (final v in x) {
    sum += v * v;
  }
  return sum;
}

double complexEnergy(List<double> interleaved) {
  var sum = 0.0;
  for (var i = 0; i < interleaved.length; i += 2) {
    final re = interleaved[i];
    final im = interleaved[i + 1];
    sum += re * re + im * im;
  }
  return sum;
}

/// Parseval's theorem for unnormalized 1D or ND C2C DFT.
void expectParsevalC2c(
  List<double> timeComplex,
  List<double> freqComplex, {
  required double tol,
  String? reason,
}) {
  expect(timeComplex.length, equals(freqComplex.length), reason: reason);
  _expectAllFinite(timeComplex, 'timeComplex', reason);
  _expectAllFinite(freqComplex, 'freqComplex', reason);
  final n = timeComplex.length ~/ 2;
  final eTime = complexEnergy(timeComplex);
  final eFreq = complexEnergy(freqComplex) / n;
  final relErr = (eTime - eFreq).abs() / math.max(1.0, eTime);
  if (!eTime.isFinite || !eFreq.isFinite || !relErr.isFinite) {
    fail(
      '${reason ?? 'C2C Parseval non-finite energy'}: '
      'eTime=$eTime, eFreq=$eFreq, relErr=$relErr',
    );
  }
  expect(
    relErr,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? 'C2C Parseval failed'}: '
        'eTime=$eTime, eFreq=$eFreq, relErr=$relErr, tol=$tol',
  );
}

/// Parseval's theorem for unnormalized 1D or ND R2C half-spectrum DFT with exact
/// DC (`w=1`), even-Nyquist (`w=1`), and interior (`w=2`) bin weights.
void expectParsevalR2c(
  List<double> timeReal,
  List<double> freqHalfComplex,
  List<int> realShape, {
  required double tol,
  String? reason,
}) {
  final nTotal = shapeProduct(realShape);
  final nLast = realShape.last;
  final outer = nTotal ~/ nLast;
  final cLast = nLast ~/ 2 + 1;
  expect(timeReal.length, equals(nTotal), reason: reason);
  expect(freqHalfComplex.length, equals(2 * outer * cLast), reason: reason);
  _expectAllFinite(timeReal, 'timeReal', reason);
  _expectAllFinite(freqHalfComplex, 'freqHalfComplex', reason);

  final eTime = realEnergy(timeReal);
  var weightedFreqSum = 0.0;
  for (var r = 0; r < outer; r++) {
    for (var k = 0; k < cLast; k++) {
      final idx = 2 * (r * cLast + k);
      final re = freqHalfComplex[idx];
      final im = freqHalfComplex[idx + 1];
      final isEndpoint = k == 0 || (nLast.isEven && k == nLast ~/ 2);
      final weight = isEndpoint ? 1.0 : 2.0;
      weightedFreqSum += weight * (re * re + im * im);
    }
  }
  final eFreq = weightedFreqSum / nTotal;
  final relErr = (eTime - eFreq).abs() / math.max(1.0, eTime);
  if (!eTime.isFinite || !eFreq.isFinite || !relErr.isFinite) {
    fail(
      '${reason ?? 'R2C Parseval non-finite energy'} (shape=$realShape): '
      'eTime=$eTime, eFreq=$eFreq, relErr=$relErr',
    );
  }
  expect(
    relErr,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? 'R2C Parseval failed'} (shape=$realShape): '
        'eTime=$eTime, eFreq=$eFreq, relErr=$relErr, tol=$tol',
  );
}

/// Orthonormal 1D DCT-II (`REDFT10`) Parseval energy conservation.
void expectParsevalDct2_1d(
  List<double> timeReal,
  List<double> dct2Out, {
  required double tol,
  String? reason,
}) {
  final n = timeReal.length;
  expect(dct2Out.length, equals(n), reason: reason);
  _expectAllFinite(timeReal, 'timeReal', reason);
  _expectAllFinite(dct2Out, 'dct2Out', reason);
  final eTime = realEnergy(timeReal);
  final s0 = 1.0 / (2.0 * math.sqrt(n));
  final sk = 1.0 / math.sqrt(2.0 * n);
  var eFreq = 0.0;
  for (var k = 0; k < n; k++) {
    final v = dct2Out[k] * (k == 0 ? s0 : sk);
    eFreq += v * v;
  }
  final relErr = (eTime - eFreq).abs() / math.max(1.0, eTime);
  if (!eTime.isFinite || !eFreq.isFinite || !relErr.isFinite) {
    fail(
      '${reason ?? '1D DCT-II Parseval non-finite energy'}: '
      'eTime=$eTime, eFreq=$eFreq, relErr=$relErr',
    );
  }
  expect(
    relErr,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? '1D DCT-II Parseval failed'}: '
        'eTime=$eTime, eFreq=$eFreq, relErr=$relErr',
  );
}

/// Orthonormal 2D DCT-II (`REDFT10 x REDFT10`) Parseval energy conservation.
void expectParsevalDct2_2d(
  List<double> timeReal,
  List<double> dct2Out,
  int rows,
  int cols, {
  required double tol,
  String? reason,
}) {
  expect(timeReal.length, equals(rows * cols), reason: reason);
  expect(dct2Out.length, equals(rows * cols), reason: reason);
  _expectAllFinite(timeReal, 'timeReal', reason);
  _expectAllFinite(dct2Out, 'dct2Out', reason);
  final eTime = realEnergy(timeReal);
  final sR0 = 1.0 / (2.0 * math.sqrt(rows));
  final sRk = 1.0 / math.sqrt(2.0 * rows);
  final sC0 = 1.0 / (2.0 * math.sqrt(cols));
  final sCk = 1.0 / math.sqrt(2.0 * cols);
  var eFreq = 0.0;
  for (var u = 0; u < rows; u++) {
    final su = u == 0 ? sR0 : sRk;
    for (var v = 0; v < cols; v++) {
      final sv = v == 0 ? sC0 : sCk;
      final c = dct2Out[u * cols + v] * su * sv;
      eFreq += c * c;
    }
  }
  final relErr = (eTime - eFreq).abs() / math.max(1.0, eTime);
  if (!eTime.isFinite || !eFreq.isFinite || !relErr.isFinite) {
    fail(
      '${reason ?? '2D DCT-II Parseval non-finite energy'}: '
      'eTime=$eTime, eFreq=$eFreq, relErr=$relErr',
    );
  }
  expect(
    relErr,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? '2D DCT-II Parseval failed'}: '
        'eTime=$eTime, eFreq=$eFreq, relErr=$relErr',
  );
}

Float64List scaleListF64(List<double> x, double factor) {
  final out = Float64List(x.length);
  for (var i = 0; i < x.length; i++) {
    out[i] = x[i] * factor;
  }
  return out;
}

Float32List scaleListF32(List<double> x, double factor) {
  final out = Float32List(x.length);
  for (var i = 0; i < x.length; i++) {
    out[i] = x[i] * factor;
  }
  return out;
}

Float64List linearCombineF64(
  List<double> x,
  double a,
  List<double> y,
  double b,
) {
  final out = Float64List(x.length);
  for (var i = 0; i < x.length; i++) {
    out[i] = a * x[i] + b * y[i];
  }
  return out;
}

Float32List linearCombineF32(
  List<double> x,
  double a,
  List<double> y,
  double b,
) {
  final out = Float32List(x.length);
  for (var i = 0; i < x.length; i++) {
    out[i] = a * x[i] + b * y[i];
  }
  return out;
}

/// 1D circular right shift: `y[j] = x[(j - shift) mod N]`.
Float64List circularShiftReal1dF64(List<double> x, int shift) {
  final n = x.length;
  final out = Float64List(n);
  for (var j = 0; j < n; j++) {
    final src = ((j - shift) % n + n) % n;
    out[j] = x[src];
  }
  return out;
}

/// 1D complex circular right shift: `y[j] = x[(j - shift) mod N]`.
Float64List circularShiftComplex1dF64(List<double> x, int shift) {
  final n = x.length ~/ 2;
  final out = Float64List(2 * n);
  for (var j = 0; j < n; j++) {
    final src = ((j - shift) % n + n) % n;
    out[2 * j] = x[2 * src];
    out[2 * j + 1] = x[2 * src + 1];
  }
  return out;
}

Float32List circularShiftComplex1dF32(List<double> x, int shift) {
  final n = x.length ~/ 2;
  final out = Float32List(2 * n);
  for (var j = 0; j < n; j++) {
    final src = ((j - shift) % n + n) % n;
    out[2 * j] = x[2 * src];
    out[2 * j + 1] = x[2 * src + 1];
  }
  return out;
}

/// 2D complex circular right shift:
/// `y[r, c] = x[(r - shiftR) mod rows, (c - shiftC) mod cols]`.
Float64List circularShiftComplex2dF64(
  List<double> x,
  int rows,
  int cols,
  int shiftR,
  int shiftC,
) {
  final out = Float64List(2 * rows * cols);
  for (var r = 0; r < rows; r++) {
    final sr = ((r - shiftR) % rows + rows) % rows;
    for (var c = 0; c < cols; c++) {
      final sc = ((c - shiftC) % cols + cols) % cols;
      final dstIdx = 2 * (r * cols + c);
      final srcIdx = 2 * (sr * cols + sc);
      out[dstIdx] = x[srcIdx];
      out[dstIdx + 1] = x[srcIdx + 1];
    }
  }
  return out;
}

Float32List circularShiftComplex2dF32(
  List<double> x,
  int rows,
  int cols,
  int shiftR,
  int shiftC,
) {
  final out = Float32List(2 * rows * cols);
  for (var r = 0; r < rows; r++) {
    final sr = ((r - shiftR) % rows + rows) % rows;
    for (var c = 0; c < cols; c++) {
      final sc = ((c - shiftC) % cols + cols) % cols;
      final dstIdx = 2 * (r * cols + c);
      final srcIdx = 2 * (sr * cols + sc);
      out[dstIdx] = x[srcIdx];
      out[dstIdx + 1] = x[srcIdx + 1];
    }
  }
  return out;
}

/// Multiplies 1D forward DFT bins by `exp(-2 * pi * i * m * shift / n)`.
Float64List applyCircularShiftPhase1d(
  List<double> freqComplex,
  int n,
  int shift,
) {
  final bins = freqComplex.length ~/ 2;
  final out = Float64List(2 * bins);
  for (var m = 0; m < bins; m++) {
    final theta = -2.0 * math.pi * m * shift / n;
    final cosT = math.cos(theta);
    final sinT = math.sin(theta);
    final re = freqComplex[2 * m];
    final im = freqComplex[2 * m + 1];
    out[2 * m] = cosT * re - sinT * im;
    out[2 * m + 1] = sinT * re + cosT * im;
  }
  return out;
}

/// Multiplies 2D forward DFT bins by
/// `exp(-2 * pi * i * (m0 * shiftR / rows + m1 * shiftC / cols))`.
Float64List applyCircularShiftPhase2d(
  List<double> freqComplex,
  int rows,
  int cols,
  int shiftR,
  int shiftC,
) {
  final out = Float64List(2 * rows * cols);
  for (var m0 = 0; m0 < rows; m0++) {
    for (var m1 = 0; m1 < cols; m1++) {
      final theta = -2.0 * math.pi * (m0 * shiftR / rows + m1 * shiftC / cols);
      final cosT = math.cos(theta);
      final sinT = math.sin(theta);
      final idx = 2 * (m0 * cols + m1);
      final re = freqComplex[idx];
      final im = freqComplex[idx + 1];
      out[idx] = cosT * re - sinT * im;
      out[idx + 1] = sinT * re + cosT * im;
    }
  }
  return out;
}

/// Pointwise complex magnitude `|X[k]| = sqrt(re^2 + im^2)`.
Float64List complexMagnitudes(List<double> interleaved) {
  final n = interleaved.length ~/ 2;
  final out = Float64List(n);
  for (var k = 0; k < n; k++) {
    final re = interleaved[2 * k];
    final im = interleaved[2 * k + 1];
    out[k] = math.sqrt(re * re + im * im);
  }
  return out;
}

/// Pointwise complex product `a * b` on flat interleaved arrays.
Float64List complexMultiplyPointwiseF64(List<double> a, List<double> b) {
  final out = Float64List(a.length);
  for (var i = 0; i < a.length; i += 2) {
    final ar = a[i];
    final ai = a[i + 1];
    final br = b[i];
    final bi = b[i + 1];
    out[i] = ar * br - ai * bi;
    out[i + 1] = ar * bi + ai * br;
  }
  return out;
}

Float32List complexMultiplyPointwiseF32(List<double> a, List<double> b) {
  final out = Float32List(a.length);
  for (var i = 0; i < a.length; i += 2) {
    final ar = a[i];
    final ai = a[i + 1];
    final br = b[i];
    final bi = b[i + 1];
    out[i] = ar * br - ai * bi;
    out[i + 1] = ar * bi + ai * br;
  }
  return out;
}

/// Direct `O(N^2)` 1D real circular convolution `(a * b)[n]`.
Float64List directCircularConv1d(List<double> a, List<double> b) {
  final n = a.length;
  final out = Float64List(n);
  for (var i = 0; i < n; i++) {
    var acc = 0.0;
    for (var j = 0; j < n; j++) {
      final idx = ((i - j) % n + n) % n;
      acc += a[idx] * b[j];
    }
    out[i] = acc;
  }
  return out;
}

/// Direct 2D real circular convolution `(img * kernel)[r, c]`.
Float64List directCircularConv2d(
  List<double> img,
  List<double> kernel,
  int rows,
  int cols,
) {
  final out = Float64List(rows * cols);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      var acc = 0.0;
      for (var u = 0; u < rows; u++) {
        final rr = ((r - u) % rows + rows) % rows;
        for (var v = 0; v < cols; v++) {
          final cc = ((c - v) % cols + cols) % cols;
          acc += img[rr * cols + cc] * kernel[u * cols + v];
        }
      }
      out[r * cols + c] = acc;
    }
  }
  return out;
}
