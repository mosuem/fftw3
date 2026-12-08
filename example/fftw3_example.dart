// Run from the package root with:
//
//     dart run example/fftw3_example.dart
//
// The package's own pubspec selects `buildMode: system`, so the FFTW3 double
// and single precision libraries must be installed on the machine (for example
// `libfftw3-dev` on Debian/Ubuntu, `fftw` in Homebrew).

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';

void main() {
  // A 64-sample signal: a tone in frequency bin 5 plus a weaker tone in bin 12.
  const n = 64;
  final signal = Float64List(n);
  for (var i = 0; i < n; i++) {
    signal[i] =
        math.sin(2 * math.pi * 5 * i / n) +
        0.25 * math.sin(2 * math.pi * 12 * i / n);
  }

  // One-shot real-to-complex transform. The spectrum is interleaved
  // (re, im) pairs with n ~/ 2 + 1 bins.
  final spectrum = rfft1d(signal);
  var peakBin = 0;
  var peakMagnitude = 0.0;
  for (var k = 0; k < spectrum.length ~/ 2; k++) {
    final re = spectrum[2 * k];
    final im = spectrum[2 * k + 1];
    final magnitude = math.sqrt(re * re + im * im);
    if (magnitude > peakMagnitude) {
      peakMagnitude = magnitude;
      peakBin = k;
    }
  }
  print('strongest bin    = $peakBin'); // 5

  // Transforms are unnormalized, exactly like FFTW: a forward transform
  // followed by a backward transform scales the signal by n.
  final roundTrip = irfft1d(spectrum, n);
  var maxError = 0.0;
  for (var i = 0; i < n; i++) {
    maxError = math.max(maxError, (roundTrip[i] / n - signal[i]).abs());
  }
  print('round-trip error = ${maxError.toStringAsExponential(1)}');

  // Reusable plan with SIMD-aligned buffers: plan once, execute many times.
  final plan = FftPlan.c2c1d(8);
  final input = AlignedBuffer.complex(8);
  final output = AlignedBuffer.complex(8);
  try {
    for (final frequency in [1, 2, 3]) {
      final samples = input.asTypedList();
      for (var i = 0; i < 8; i++) {
        samples[2 * i] = math.cos(2 * math.pi * frequency * i / 8);
        samples[2 * i + 1] = math.sin(2 * math.pi * frequency * i / 8);
      }
      plan.execute(input, output);
      final bins = output.asTypedList();
      final energyBin = [
        for (var k = 0; k < 8; k++) bins[2 * k].abs() + bins[2 * k + 1].abs(),
      ].indexWhere((e) => e > 1);
      print('complex tone $frequency   -> bin $energyBin');
    }
  } finally {
    // Plans and buffers are reclaimed by finalizers, or eagerly via dispose().
    plan.dispose();
    input.dispose();
    output.dispose();
  }

  // Real-to-real transforms: a DCT-II of a constant puts everything in bin 0.
  final dct = dct1d(Float64List.fromList([1, 1, 1, 1]));
  print('dct2([1,1,1,1])  = $dct'); // [8, 0, 0, 0]

  // Single precision mirrors the double precision API with an F32 suffix.
  final spectrum32 = rfft1dF32(Float32List.fromList([1, 0, -1, 0]));
  print('rfft f32         = $spectrum32'); // [0, 0, 2, 0, 0, 0]

  // FFTW_MEASURE planning times several algorithms, and remembers the fastest
  // one as wisdom. Export it, store it somewhere, and import it in the next
  // run to plan the same transforms without measuring again.
  FftPlan.r2c1d(4096, flags: FFTW_MEASURE).dispose();
  final wisdom = FftPlan.exportWisdom();
  FftPlan.forgetWisdom();
  print('wisdom imported  = ${FftPlan.importWisdom(wisdom)}'); // true
  FftPlan.r2c1d(4096, flags: FFTW_MEASURE | FFTW_WISDOM_ONLY).dispose();

  // Large transforms can use several threads. This applies to the plans
  // created afterwards.
  FftPlan.plannerThreads = 4;
  final large = FftPlan.c2c1d(1 << 18);
  print('large plan       = ${large.shape}, 4 threads');
  large.dispose();
  FftPlan.plannerThreads = 1;
}
