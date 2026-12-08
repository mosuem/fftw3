// Tests of the process-wide planner state (wisdom and threads), run by
// test/wisdom_threads_test.dart in a process of their own: FFTW does not
// synchronize this state with planning, and `dart test` runs the other test
// files in isolates of the same process at the same time.

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

Float64List _signal(int length) => Float64List.fromList([
  for (var j = 0; j < length; j++)
    math.sin(0.37 * j + 0.1) + 0.5 * math.cos(1.31 * j),
]);

void main() {
  group('plannerThreads', () {
    tearDown(() {
      FftPlan.plannerThreads = 1;
      FftPlanF32.plannerThreads = 1;
    });

    test('is 1 by default', () {
      expect(FftPlan.plannerThreads, 1);
      expect(FftPlanF32.plannerThreads, 1);
    });

    test('keeps the existing plans valid', () {
      final signal = _signal(64);
      final before = FftPlan.r2c1d(64);
      final expected = before.executeList(signal);
      FftPlan.plannerThreads = 2;
      expect(before.executeList(signal), expected);
      before.dispose();
    });

    test('plans with several threads give the same results', () {
      const n = 1 << 16;
      final signal = _signal(2 * n);
      final single = FftPlan.c2c1d(n, flags: FFTW_MEASURE);
      final expected = single.executeList(signal);
      single.dispose();

      FftPlan.plannerThreads = 4;
      expect(FftPlan.plannerThreads, 4);
      expect(FftPlanF32.plannerThreads, 1);
      final threaded = FftPlan.c2c1d(n, flags: FFTW_MEASURE);
      final actual = threaded.executeList(signal);
      threaded.dispose();
      for (var i = 0; i < actual.length; i++) {
        expect(actual[i], closeTo(expected[i], 1e-9 * n));
      }
    });

    test('works in single precision', () {
      const n = 1 << 16;
      final signal = Float32List.fromList(_signal(n));
      final expected = FftPlanF32.r2c1d(n).executeList(signal);
      FftPlanF32.plannerThreads = 3;
      expect(FftPlanF32.plannerThreads, 3);
      final actual = FftPlanF32.r2c1d(n).executeList(signal);
      for (var i = 0; i < actual.length; i++) {
        expect(actual[i], closeTo(expected[i], 1e-2));
      }
    });

    test('must be at least 1', () {
      expect(() => FftPlan.plannerThreads = 0, throwsArgumentError);
      expect(() => FftPlanF32.plannerThreads = -1, throwsArgumentError);
      expect(FftPlan.plannerThreads, 1);
    });
  });

  group('wisdom', () {
    setUp(() {
      FftPlan.forgetWisdom();
      FftPlanF32.forgetWisdom();
    });

    test('is empty after forgetWisdom', () {
      final wisdom = FftPlan.exportWisdom();
      expect(wisdom, startsWith('(fftw-3.3'));
      expect(wisdom, contains('fftw_wisdom'));
      expect(wisdom.trim(), endsWith(')'));
      expect(
        wisdom.split('\n').where((line) => line.contains('(fftw_')),
        isEmpty,
      );
    });

    test('round-trips through export and import', () {
      const n = 4096;
      final signal = _signal(n);
      final measured = FftPlan.r2c1d(n, flags: FFTW_MEASURE);
      final expected = measured.executeList(signal);
      measured.dispose();
      final wisdom = FftPlan.exportWisdom();
      expect(wisdom.length, greaterThan(100));

      FftPlan.forgetWisdom();
      expect(
        () => FftPlan.r2c1d(n, flags: FFTW_MEASURE | FFTW_WISDOM_ONLY),
        throwsA(isA<FftwException>()),
      );

      expect(FftPlan.importWisdom(wisdom), isTrue);
      final fromWisdom = FftPlan.r2c1d(
        n,
        flags: FFTW_MEASURE | FFTW_WISDOM_ONLY,
      );
      final actual = fromWisdom.executeList(signal);
      fromWisdom.dispose();
      for (var i = 0; i < actual.length; i++) {
        expect(actual[i], closeTo(expected[i], 1e-9));
      }
      expect(FftPlan.exportWisdom(), wisdom);
    });

    test('is separate for each precision', () {
      FftPlanF32.c2c1d(256, flags: FFTW_MEASURE).dispose();
      final single = FftPlanF32.exportWisdom();
      expect(single, contains('fftwf_wisdom'));
      expect(
        single.split('\n').where((line) => line.contains('(fftwf_')),
        isNotEmpty,
      );
      expect(
        FftPlan.exportWisdom()
            .split('\n')
            .where((line) => line.contains('(fftw_')),
        isEmpty,
      );
      expect(FftPlan.importWisdom(single), isFalse);
      expect(FftPlanF32.importWisdom(single), isTrue);
    });

    test('rejects invalid wisdom', () {
      expect(FftPlan.importWisdom(''), isFalse);
      expect(FftPlan.importWisdom('not wisdom'), isFalse);
      expect(FftPlanF32.importWisdom('(fftw-3.3.11 fftwf_wisdom'), isFalse);
    });
  });
}
