@Tags(['tier2'])
library;

import 'dart:ffi' as ffi;
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:fftw3/ffi.dart';
import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/raw_ffi_helpers.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 2 — F17 Concurrency, FFTW_MEASURE & Alignment Corner Cases', () {
    test(
      '[F17] planning with FFTW_MEASURE does not corrupt caller populated input buffers (f64 and f32)',
      () {
        final x64 = complexSignalF64(32, seed: 5101);
        final snap64 = Float64List.fromList(x64);
        final buf64 = AlignedBuffer.fromList(x64);
        final out64 = AlignedBuffer.complex(32);

        final x32 = complexSignalF32(32, seed: 5102);
        final snap32 = Float32List.fromList(x32);
        final buf32 = AlignedBufferF32.fromList(x32);
        final out32 = AlignedBufferF32.complex(32);

        // Creating an FftPlan with FFTW_MEASURE uses internal planning
        // scratch buffers, leaving caller buffers completely untouched.
        final p64 = FftPlan.c2c1d(32, flags: FFTW_MEASURE);
        final p32 = FftPlanF32.c2c1d(32, flags: FFTW_MEASURE);
        try {
          expectBitwiseEqualF64(buf64.toList(), snap64);
          expectBitwiseEqualF32(buf32.toList(), snap32);
          p64.execute(buf64, out64);
          p32.execute(buf32, out32);
          expectBitwiseEqualF64(buf64.toList(), snap64);
          expectBitwiseEqualF32(buf32.toList(), snap32);
          expectParsevalC2c(snap64, out64.toList(), tol: kTolF64);
          expectParsevalC2c(snap32, out32.toList(), tol: kTolF32);
        } finally {
          p64.dispose();
          p32.dispose();
          buf64.dispose();
          out64.dispose();
          buf32.dispose();
          out32.dispose();
        }
      },
    );

    test(
      '[F17] high-contention concurrent planning of identical and distinct prime/ND shapes across 8 Isolate.run workers',
      () async {
        final results = await Future.wait<bool>(
          List<Future<bool>>.generate(8, (workerId) {
            return Isolate.run<bool>(() {
              final shapes = <List<int>>[
                const <int>[17],
                const <int>[3, 5],
                const <int>[13],
                const <int>[2, 3, 5],
              ];
              for (var iter = 0; iter < 15; iter++) {
                final shape = shapes[(workerId + iter) % shapes.length];
                final n = shapeProduct(shape);
                final x = complexSignalF64(
                  n,
                  seed: 5110 + workerId * 50 + iter,
                );
                final fwd = FftPlan.c2cNd(shape);
                final bwd = FftPlan.c2cNd(
                  shape,
                  direction: FftDirection.backward,
                );
                try {
                  final spec = fwd.executeList(x);
                  final back = bwd.executeList(spec);
                  for (var k = 0; k < x.length; k++) {
                    if ((back[k] / n - x[k]).abs() > 1e-10) {
                      return false;
                    }
                  }
                } finally {
                  fwd.dispose();
                  bwd.dispose();
                }
              }
              return true;
            });
          }),
        );
        expect(results, everyElement(isTrue));
      },
    );

    test(
      '[F17] concurrent Isolate.run workers with interleaved explicit dispose and GC-dropped plans',
      () async {
        final results = await Future.wait<bool>(
          List<Future<bool>>.generate(4, (workerId) {
            return Isolate.run<bool>(() {
              for (var i = 0; i < 40; i++) {
                final n = 8 + (i % 9);
                final x = realSignalF64(n, seed: 5120 + workerId * 100 + i);
                final r2c = FftPlan.r2c1d(n);
                final c2r = FftPlan.c2r1d(n);
                final spec = r2c.executeList(x);
                final back = c2r.executeList(spec);
                for (var j = 0; j < n; j++) {
                  if ((back[j] / n - x[j]).abs() > 1e-10) {
                    return false;
                  }
                }
                if (i.isEven) {
                  r2c.dispose();
                  c2r.dispose();
                }
                // Odd iterations intentionally rely on NativeFinalizer cleanup.
              }
              return true;
            });
          }),
        );
        expect(results, everyElement(isTrue));
      },
    );

    test(
      '[F17] raw ffi.dart concurrent multi-isolate fftw_plan_dft_1d and fftw_destroy_plan after ensurePlannerThreadSafe',
      () async {
        ensurePlannerThreadSafe();
        final results = await Future.wait<bool>(
          List<Future<bool>>.generate(4, (workerId) {
            return Isolate.run<bool>(() {
              ensurePlannerThreadSafe();
              for (var i = 0; i < 20; i++) {
                const n = 17;
                final x = complexSignalF64(n, seed: 5130 + workerId * 40 + i);
                final fwd = rawC2c1dF64(x, sign: FFTW_FORWARD);
                final bwd = rawC2c1dF64(fwd, sign: FFTW_BACKWARD);
                for (var k = 0; k < x.length; k++) {
                  if ((bwd[k] / n - x[k]).abs() > 1e-10) {
                    return false;
                  }
                }
              }
              return true;
            });
          }),
        );
        expect(results, everyElement(isTrue));
      },
    );

    test(
      '[F17] FFTW_UNALIGNED flag permits safe execution on offset unaligned pointers via raw ffi.dart',
      () async {
        ensurePlannerThreadSafe();
        const n = 16;
        final x64 = complexSignalF64(n, seed: 5140);

        // Allocate extra doubles via calloc and offset by +1 double (8 bytes)
        // to force a non-16-byte-aligned address when calloc is 16-byte aligned.
        final baseIn = calloc<ffi.Double>(2 * n + 2);
        final baseOut = calloc<ffi.Double>(2 * n + 2);
        final Float64List actual;
        try {
          final offsetIn = baseIn.address % 16 == 0 ? 1 : 0;
          final offsetOut = baseOut.address % 16 == 0 ? 1 : 0;
          final unalignedIn = baseIn + offsetIn;
          final unalignedOut = baseOut + offsetOut;
          expect(unalignedIn.address % 16, isNot(equals(0)));
          expect(unalignedOut.address % 16, isNot(equals(0)));

          final plan = fftw_plan_dft_1d(
            n,
            unalignedIn.cast(),
            unalignedOut.cast(),
            FFTW_FORWARD,
            FFTW_ESTIMATE | FFTW_UNALIGNED,
          );
          expect(plan, isNot(equals(ffi.nullptr)));
          try {
            unalignedIn.asTypedList(2 * n).setAll(0, x64);
            fftw_execute_dft(plan, unalignedIn.cast(), unalignedOut.cast());
            actual = Float64List.fromList(unalignedOut.asTypedList(2 * n));
          } finally {
            fftw_destroy_plan(plan);
          }
        } finally {
          calloc.free(baseIn);
          calloc.free(baseOut);
        }

        final expected = await oracle.fftC2c(
          dtype: 'f64',
          shape: const <int>[n],
          direction: 'forward',
          data: toDoubleList(x64),
        );
        expectCloseList(actual, expected, tol: kTolF64);
      },
    );

    test(
      '[F17] concurrent multi-isolate execution of FFTW_MEASURE plans across f64 and f32',
      () async {
        final results = await Future.wait<bool>(
          List<Future<bool>>.generate(4, (workerId) {
            return Isolate.run<bool>(() {
              final useF64 = workerId.isEven;
              const n = 16;
              if (useF64) {
                final fwd = FftPlan.c2c1d(n, flags: FFTW_MEASURE);
                final bwd = FftPlan.c2c1d(
                  n,
                  direction: FftDirection.backward,
                  flags: FFTW_MEASURE,
                );
                try {
                  for (var i = 0; i < 5; i++) {
                    final x = complexSignalF64(
                      n,
                      seed: 5150 + workerId * 20 + i,
                    );
                    final back = bwd.executeList(fwd.executeList(x));
                    for (var k = 0; k < x.length; k++) {
                      if ((back[k] / n - x[k]).abs() > 1e-10) return false;
                    }
                  }
                } finally {
                  fwd.dispose();
                  bwd.dispose();
                }
              } else {
                final fwd = FftPlanF32.c2c1d(n, flags: FFTW_MEASURE);
                final bwd = FftPlanF32.c2c1d(
                  n,
                  direction: FftDirection.backward,
                  flags: FFTW_MEASURE,
                );
                try {
                  for (var i = 0; i < 5; i++) {
                    final x = complexSignalF32(
                      n,
                      seed: 5150 + workerId * 20 + i,
                    );
                    final back = bwd.executeList(fwd.executeList(x));
                    for (var k = 0; k < x.length; k++) {
                      if ((back[k] / n - x[k]).abs() > 1e-4) return false;
                    }
                  }
                } finally {
                  fwd.dispose();
                  bwd.dispose();
                }
              }
              return true;
            });
          }),
        );
        expect(results, everyElement(isTrue));
      },
    );
  });

  group('Tier 2 — F18 High-Level Contract Validation & Corner Cases', () {
    test(
      '[F18] FftPlan.r2cInPlaceRealLength and r2cComplexElementCount boundary shapes and undersized in-place buffer rejection',
      () {
        const cases = <List<int>>[
          <int>[1],
          <int>[2],
          <int>[3],
          <int>[2, 3],
          <int>[4, 6],
          <int>[5, 7, 3],
          <int>[3, 5, 2, 7],
        ];
        for (final shape in cases) {
          expect(
            FftPlan.r2cComplexElementCount(shape),
            equals(r2cComplexCount(shape)),
            reason: 'r2cComplexElementCount($shape)',
          );
          expect(
            FftPlan.r2cInPlaceRealLength(shape),
            equals(r2cInPlaceRealLength(shape)),
            reason: 'r2cInPlaceRealLength($shape)',
          );
        }

        // Undersized in-place R2C buffer (logical length 2*3=6 instead of
        // required padded length 2*4=8) must throw ArgumentError/RangeError.
        final plan = FftPlan.r2c2d(2, 3, inPlace: true);
        final tooSmall = AlignedBuffer(6);
        try {
          expect(
            () => plan.execute(tooSmall),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
        } finally {
          plan.dispose();
          tooSmall.dispose();
        }
      },
    );

    test(
      '[F18] FftPlan.execute and FftPlanF32.execute reject undersized or mismatched AlignedBuffer lengths with ArgumentError',
      () {
        final p64 = FftPlan.c2c1d(16);
        final okIn64 = AlignedBuffer.complex(16);
        final okOut64 = AlignedBuffer.complex(16);
        final bad64 = AlignedBuffer.complex(15);
        try {
          expect(
            () => p64.execute(bad64, okOut64),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
          expect(
            () => p64.execute(okIn64, bad64),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
        } finally {
          p64.dispose();
          okIn64.dispose();
          okOut64.dispose();
          bad64.dispose();
        }

        final p32 = FftPlanF32.c2c1d(16);
        final okIn32 = AlignedBufferF32.complex(16);
        final okOut32 = AlignedBufferF32.complex(16);
        final bad32 = AlignedBufferF32.complex(15);
        try {
          expect(
            () => p32.execute(bad32, okOut32),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
          expect(
            () => p32.execute(okIn32, bad32),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
        } finally {
          p32.dispose();
          okIn32.dispose();
          okOut32.dispose();
          bad32.dispose();
        }
      },
    );

    test(
      '[F18] FftPlan.executeList and FftPlanF32.executeList reject mismatched TypedData lengths with ArgumentError',
      () {
        final p64 = FftPlan.r2c1d(16);
        final p32 = FftPlanF32.r2c1d(16);
        try {
          expect(
            () => p64.executeList(Float64List(15)),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
          expect(
            () => p64.executeList(Float64List(16), Float64List(10)),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
          expect(
            () => p32.executeList(Float32List(17)),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
          expect(
            () => p32.executeList(Float32List(16), Float32List(10)),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );
        } finally {
          p64.dispose();
          p32.dispose();
        }
      },
    );

    test(
      '[F18] in-place vs out-of-place execution mismatch throws ArgumentError for FftPlan and FftPlanF32',
      () {
        final ip64 = FftPlan.c2c1d(8, inPlace: true);
        final oop64 = FftPlan.c2c1d(8, inPlace: false);
        final a64 = AlignedBuffer.complex(8);
        final b64 = AlignedBuffer.complex(8);
        try {
          expect(() => ip64.execute(a64, b64), throwsArgumentError);
          expect(() => oop64.execute(a64), throwsArgumentError);
          expect(() => oop64.execute(a64, a64), throwsArgumentError);
        } finally {
          ip64.dispose();
          oop64.dispose();
          a64.dispose();
          b64.dispose();
        }

        final ip32 = FftPlanF32.c2c1d(8, inPlace: true);
        final oop32 = FftPlanF32.c2c1d(8, inPlace: false);
        final a32 = AlignedBufferF32.complex(8);
        final b32 = AlignedBufferF32.complex(8);
        try {
          expect(() => ip32.execute(a32, b32), throwsArgumentError);
          expect(() => oop32.execute(a32), throwsArgumentError);
          expect(() => oop32.execute(a32, a32), throwsArgumentError);
        } finally {
          ip32.dispose();
          oop32.dispose();
          a32.dispose();
          b32.dispose();
        }
      },
    );

    test(
      '[F18] FftPlan with FFTW_MEASURE and FFTW_ESTIMATE match oracle without mutating caller inputs (f64 and f32)',
      () async {
        final x64 = complexSignalF64(17, seed: 5160);
        final x64Snap = Float64List.fromList(x64);
        final x32 = complexSignalF32(17, seed: 5161);
        final x32Snap = Float32List.fromList(x32);

        final est64 = FftPlan.c2c1d(17, flags: FFTW_ESTIMATE);
        final meas64 = FftPlan.c2c1d(17, flags: FFTW_MEASURE);
        final est32 = FftPlanF32.c2c1d(17, flags: FFTW_ESTIMATE);
        final meas32 = FftPlanF32.c2c1d(17, flags: FFTW_MEASURE);
        final Float64List oEst64;
        final Float64List oMeas64;
        final Float32List oEst32;
        final Float32List oMeas32;
        try {
          oEst64 = est64.executeList(x64);
          oMeas64 = meas64.executeList(x64);
          oEst32 = est32.executeList(x32);
          oMeas32 = meas32.executeList(x32);
        } finally {
          est64.dispose();
          meas64.dispose();
          est32.dispose();
          meas32.dispose();
        }

        expectBitwiseEqualF64(x64, x64Snap);
        expectBitwiseEqualF32(x32, x32Snap);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[17],
            direction: 'forward',
            data: toDoubleList(x64Snap),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[17],
            direction: 'forward',
            data: toDoubleList(x32Snap),
          ),
        ]);
        final ref64 = OracleClient.extractDoubles(batch[0]);
        final ref32 = OracleClient.extractDoubles(batch[1]);
        expectCloseList(oEst64, ref64, tol: kTolF64);
        expectCloseList(oMeas64, ref64, tol: kTolF64);
        expectCloseList(oEst32, ref32, tol: kTolF32);
        expectCloseList(oMeas32, ref32, tol: kTolF32);
      },
    );

    test(
      '[F18] one-shot helpers reject invalid inputs (empty list, odd complex double count, shape mismatch, REDFT00 N=1)',
      () {
        final expectedErr = anyOf(
          isA<ArgumentError>(),
          isA<RangeError>(),
          isA<FftwException>(),
        );
        expect(() => fft1d(Float64List(0)), throwsA(expectedErr));
        expect(() => fft1d(Float64List(5)), throwsA(expectedErr));
        expect(() => ifft1d(Float64List(3)), throwsA(expectedErr));
        expect(() => rfft1d(Float64List(0)), throwsA(expectedErr));
        expect(() => irfft1d(Float64List(4), 0), throwsA(expectedErr));
        expect(() => irfft1d(Float64List(4), 16), throwsA(expectedErr));
        expect(
          () => fftNd(Float64List(8), const <int>[3, 3]),
          throwsA(expectedErr),
        );
        expect(
          () => dct1d(Float64List.fromList(<double>[1.0]), kind: R2rKind.dct1),
          throwsA(expectedErr),
        );
        expect(
          () => r2rNd(
            Float64List(6),
            const <int>[2, 3],
            const <R2rKind>[R2rKind.dct2],
          ),
          throwsA(expectedErr),
        );

        expect(() => fft1dF32(Float32List(0)), throwsA(expectedErr));
        expect(() => fft1dF32(Float32List(5)), throwsA(expectedErr));
        expect(() => rfft1dF32(Float32List(0)), throwsA(expectedErr));
      },
    );

    test(
      '[F18] one-shot irfft1d and irfftNd preserve exact odd vs even target lengths (N=15 vs 16, 3x5 vs 3x6, f64 & f32)',
      () {
        final x15f64 = realSignalF64(15, seed: 5170);
        final x16f64 = realSignalF64(16, seed: 5171);
        final x3x5f64 = realSignalF64(15, seed: 5172);
        final x3x6f64 = realSignalF64(18, seed: 5173);

        final r15f64 = irfft1d(rfft1d(x15f64), 15);
        final r16f64 = irfft1d(rfft1d(x16f64), 16);
        final r3x5f64 = irfftNd(rfftNd(x3x5f64, const <int>[3, 5]), const <int>[
          3,
          5,
        ]);
        final r3x6f64 = irfftNd(rfftNd(x3x6f64, const <int>[3, 6]), const <int>[
          3,
          6,
        ]);

        expect(r15f64.length, equals(15));
        expect(r16f64.length, equals(16));
        expect(r3x5f64.length, equals(15));
        expect(r3x6f64.length, equals(18));

        expectAbsCloseList(
          scaleListF64(r15f64, 1.0 / 15),
          x15f64,
          tol: kTolF64,
        );
        expectAbsCloseList(
          scaleListF64(r16f64, 1.0 / 16),
          x16f64,
          tol: kTolF64,
        );
        expectAbsCloseList(
          scaleListF64(r3x5f64, 1.0 / 15),
          x3x5f64,
          tol: kTolF64,
        );
        expectAbsCloseList(
          scaleListF64(r3x6f64, 1.0 / 18),
          x3x6f64,
          tol: kTolF64,
        );

        final x15f32 = realSignalF32(15, seed: 5174);
        final x16f32 = realSignalF32(16, seed: 5175);
        final x3x5f32 = realSignalF32(15, seed: 5176);
        final x3x6f32 = realSignalF32(18, seed: 5177);

        final r15f32 = irfft1dF32(rfft1dF32(x15f32), 15);
        final r16f32 = irfft1dF32(rfft1dF32(x16f32), 16);
        final r3x5f32 = irfftNdF32(
          rfftNdF32(x3x5f32, const <int>[3, 5]),
          const <int>[3, 5],
        );
        final r3x6f32 = irfftNdF32(
          rfftNdF32(x3x6f32, const <int>[3, 6]),
          const <int>[3, 6],
        );

        expect(r15f32.length, equals(15));
        expect(r16f32.length, equals(16));
        expect(r3x5f32.length, equals(15));
        expect(r3x6f32.length, equals(18));

        expectAbsCloseList(
          scaleListF32(r15f32, 1.0 / 15),
          x15f32,
          tol: kTolF32,
        );
        expectAbsCloseList(
          scaleListF32(r16f32, 1.0 / 16),
          x16f32,
          tol: kTolF32,
        );
        expectAbsCloseList(
          scaleListF32(r3x5f32, 1.0 / 15),
          x3x5f32,
          tol: kTolF32,
        );
        expectAbsCloseList(
          scaleListF32(r3x6f32, 1.0 / 18),
          x3x6f32,
          tol: kTolF32,
        );
      },
    );

    test(
      '[F18] FftPlan.execute in-place accepts both execute(buf) and execute(buf, buf) cleanly (f64 and f32)',
      () {
        final x64 = complexSignalF64(16, seed: 5180);
        final p64 = FftPlan.c2c1d(16, inPlace: true);
        final b1 = AlignedBuffer.fromList(x64);
        final b2 = AlignedBuffer.fromList(x64);
        try {
          p64.execute(b1);
          p64.execute(b2, b2);
          expectCloseList(b1.toList(), b2.toList(), tol: kParityTolF64);
        } finally {
          p64.dispose();
          b1.dispose();
          b2.dispose();
        }

        final x32 = complexSignalF32(16, seed: 5181);
        final p32 = FftPlanF32.c2c1d(16, inPlace: true);
        final f1 = AlignedBufferF32.fromList(x32);
        final f2 = AlignedBufferF32.fromList(x32);
        try {
          p32.execute(f1);
          p32.execute(f2, f2);
          expectCloseList(f1.toList(), f2.toList(), tol: kParityTolF32);
        } finally {
          p32.dispose();
          f1.dispose();
          f2.dispose();
        }
      },
    );

    test('[F18] FftwException message and toString contract verification', () {
      final ex = const FftwException('plan creation failed');
      expect(ex, isA<Exception>());
      expect(ex.message, equals('plan creation failed'));
      expect(ex.toString(), contains('plan creation failed'));
    });
  });
}
