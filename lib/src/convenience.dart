import 'dart:typed_data';

import 'fft_plan.dart';

int _validatedComplexLength1d(int scalarLen) {
  if (scalarLen <= 0 || scalarLen.isOdd) {
    throw ArgumentError.value(
      scalarLen,
      'input.length',
      'Complex 1D input must be non-empty with an even scalar count.',
    );
  }
  return scalarLen ~/ 2;
}

int _validatedShapeProduct(List<int> shape) {
  if (shape.isEmpty) {
    throw ArgumentError.value(shape, 'shape', 'Must not be empty.');
  }
  var prod = 1;
  for (var i = 0; i < shape.length; i++) {
    if (shape[i] <= 0) {
      throw ArgumentError.value(
        shape[i],
        'shape[$i]',
        'All dimensions must be positive.',
      );
    }
    prod *= shape[i];
  }
  return prod;
}

// ===========================================================================
// Double Precision (f64) Convenience Transforms
// ===========================================================================

/// Computes the unnormalized 1D forward complex-to-complex DFT (`f64`).
Float64List fft1d(Float64List input) {
  final n = _validatedComplexLength1d(input.length);
  final plan = FftPlan.c2c1d(n, direction: FftDirection.forward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized 1D backward complex-to-complex DFT (`f64`).
Float64List ifft1d(Float64List input) {
  final n = _validatedComplexLength1d(input.length);
  final plan = FftPlan.c2c1d(n, direction: FftDirection.backward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized N-dimensional forward C2C DFT for [shape] (`f64`).
Float64List fftNd(Float64List input, List<int> shape) {
  final expectedScalars = _validatedShapeProduct(shape) * 2;
  if (input.length != expectedScalars) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expectedScalars scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlan.c2cNd(shape, direction: FftDirection.forward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized N-dimensional backward C2C DFT for [shape] (`f64`).
Float64List ifftNd(Float64List input, List<int> shape) {
  final expectedScalars = _validatedShapeProduct(shape) * 2;
  if (input.length != expectedScalars) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expectedScalars scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlan.c2cNd(shape, direction: FftDirection.backward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the 1D real-to-complex half-spectrum DFT (`f64`).
Float64List rfft1d(Float64List input) {
  if (input.isEmpty) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Must be non-empty.',
    );
  }
  final plan = FftPlan.r2c1d(input.length);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized 1D complex-to-real inverse DFT to length [n] (`f64`).
Float64List irfft1d(Float64List spectrum, int n) {
  if (n <= 0) {
    throw ArgumentError.value(n, 'n', 'Must be positive.');
  }
  final expected = (n ~/ 2 + 1) * 2;
  if (spectrum.length != expected) {
    throw ArgumentError.value(
      spectrum.length,
      'spectrum.length',
      'Expected $expected scalars for target length $n, got ${spectrum.length}.',
    );
  }
  final plan = FftPlan.c2r1d(n, preserveInput: true);
  try {
    return plan.executeList(spectrum);
  } finally {
    plan.dispose();
  }
}

/// Computes the N-dimensional real-to-complex half-spectrum DFT (`f64`).
Float64List rfftNd(Float64List input, List<int> shape) {
  final expected = _validatedShapeProduct(shape);
  if (input.length != expected) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expected scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlan.r2cNd(shape);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized N-dimensional complex-to-real inverse DFT for
/// logical real [shape] (`f64`).
Float64List irfftNd(Float64List spectrum, List<int> shape) {
  final expected = FftPlan.r2cComplexElementCount(shape) * 2;
  if (spectrum.length != expected) {
    throw ArgumentError.value(
      spectrum.length,
      'spectrum.length',
      'Expected $expected scalars for shape $shape, got ${spectrum.length}.',
    );
  }
  final plan = FftPlan.c2rNd(shape, preserveInput: true);
  try {
    return plan.executeList(spectrum);
  } finally {
    plan.dispose();
  }
}

/// Computes a 1D Discrete Cosine Transform ([kind] defaults to [R2rKind.dct2])
/// (`f64`).
Float64List dct1d(Float64List input, {R2rKind kind = R2rKind.dct2}) {
  if (input.isEmpty) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Must be non-empty.',
    );
  }
  final plan = FftPlan.r2r1d(input.length, kind);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes a 1D Discrete Sine Transform ([kind] defaults to [R2rKind.dst1])
/// (`f64`).
Float64List dst1d(Float64List input, {R2rKind kind = R2rKind.dst1}) {
  if (input.isEmpty) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Must be non-empty.',
    );
  }
  final plan = FftPlan.r2r1d(input.length, kind);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes an N-dimensional real-to-real transform of [shape] with [kinds]
/// (`f64`).
Float64List r2rNd(Float64List input, List<int> shape, List<R2rKind> kinds) {
  final expected = _validatedShapeProduct(shape);
  if (input.length != expected) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expected scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlan.r2rNd(shape, kinds);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

// ===========================================================================
// Single Precision (f32) Convenience Transforms
// ===========================================================================

/// Computes the unnormalized 1D forward complex-to-complex DFT (`f32`).
Float32List fft1dF32(Float32List input) {
  final n = _validatedComplexLength1d(input.length);
  final plan = FftPlanF32.c2c1d(n, direction: FftDirection.forward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized 1D backward complex-to-complex DFT (`f32`).
Float32List ifft1dF32(Float32List input) {
  final n = _validatedComplexLength1d(input.length);
  final plan = FftPlanF32.c2c1d(n, direction: FftDirection.backward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized N-dimensional forward C2C DFT for [shape] (`f32`).
Float32List fftNdF32(Float32List input, List<int> shape) {
  final expectedScalars = _validatedShapeProduct(shape) * 2;
  if (input.length != expectedScalars) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expectedScalars scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlanF32.c2cNd(shape, direction: FftDirection.forward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized N-dimensional backward C2C DFT for [shape] (`f32`).
Float32List ifftNdF32(Float32List input, List<int> shape) {
  final expectedScalars = _validatedShapeProduct(shape) * 2;
  if (input.length != expectedScalars) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expectedScalars scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlanF32.c2cNd(shape, direction: FftDirection.backward);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the 1D real-to-complex half-spectrum DFT (`f32`).
Float32List rfft1dF32(Float32List input) {
  if (input.isEmpty) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Must be non-empty.',
    );
  }
  final plan = FftPlanF32.r2c1d(input.length);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized 1D complex-to-real inverse DFT to length [n] (`f32`).
Float32List irfft1dF32(Float32List spectrum, int n) {
  if (n <= 0) {
    throw ArgumentError.value(n, 'n', 'Must be positive.');
  }
  final expected = (n ~/ 2 + 1) * 2;
  if (spectrum.length != expected) {
    throw ArgumentError.value(
      spectrum.length,
      'spectrum.length',
      'Expected $expected scalars for target length $n, got ${spectrum.length}.',
    );
  }
  final plan = FftPlanF32.c2r1d(n, preserveInput: true);
  try {
    return plan.executeList(spectrum);
  } finally {
    plan.dispose();
  }
}

/// Computes the N-dimensional real-to-complex half-spectrum DFT (`f32`).
Float32List rfftNdF32(Float32List input, List<int> shape) {
  final expected = _validatedShapeProduct(shape);
  if (input.length != expected) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expected scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlanF32.r2cNd(shape);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes the unnormalized N-dimensional complex-to-real inverse DFT for
/// logical real [shape] (`f32`).
Float32List irfftNdF32(Float32List spectrum, List<int> shape) {
  final expected = FftPlanF32.r2cComplexElementCount(shape) * 2;
  if (spectrum.length != expected) {
    throw ArgumentError.value(
      spectrum.length,
      'spectrum.length',
      'Expected $expected scalars for shape $shape, got ${spectrum.length}.',
    );
  }
  final plan = FftPlanF32.c2rNd(shape, preserveInput: true);
  try {
    return plan.executeList(spectrum);
  } finally {
    plan.dispose();
  }
}

/// Computes a 1D Discrete Cosine Transform ([kind] defaults to [R2rKind.dct2])
/// (`f32`).
Float32List dct1dF32(Float32List input, {R2rKind kind = R2rKind.dct2}) {
  if (input.isEmpty) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Must be non-empty.',
    );
  }
  final plan = FftPlanF32.r2r1d(input.length, kind);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes a 1D Discrete Sine Transform ([kind] defaults to [R2rKind.dst1])
/// (`f32`).
Float32List dst1dF32(Float32List input, {R2rKind kind = R2rKind.dst1}) {
  if (input.isEmpty) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Must be non-empty.',
    );
  }
  final plan = FftPlanF32.r2r1d(input.length, kind);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}

/// Computes an N-dimensional real-to-real transform of [shape] with [kinds]
/// (`f32`).
Float32List r2rNdF32(Float32List input, List<int> shape, List<R2rKind> kinds) {
  final expected = _validatedShapeProduct(shape);
  if (input.length != expected) {
    throw ArgumentError.value(
      input.length,
      'input.length',
      'Expected $expected scalars for shape $shape, got ${input.length}.',
    );
  }
  final plan = FftPlanF32.r2rNd(shape, kinds);
  try {
    return plan.executeList(input);
  } finally {
    plan.dispose();
  }
}
