@Tags(['tier2'])
library;

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:fftw3/ffi.dart';
import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/raw_ffi_helpers.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 2 — F2 Raw FFI Boundary & Corner Cases', () {
    test(
      '[F2] raw ffi.dart planners return nullptr for zero and negative dimensions without crashing',
      () {
        ensurePlannerThreadSafe();
        withFftwBufferF64<void>(16, (a64, _) {
          withFftwBufferF64<void>(16, (b64, _) {
            for (final badN in const <int>[0, -1, -8]) {
              expect(
                fftw_plan_dft_1d(
                  badN,
                  a64.cast(),
                  b64.cast(),
                  FFTW_FORWARD,
                  FFTW_ESTIMATE,
                ),
                equals(ffi.nullptr),
                reason: 'fftw_plan_dft_1d($badN) must return nullptr',
              );
              expect(
                fftw_plan_dft_r2c_1d(
                  badN,
                  a64.cast(),
                  b64.cast(),
                  FFTW_ESTIMATE,
                ),
                equals(ffi.nullptr),
                reason: 'fftw_plan_dft_r2c_1d($badN) must return nullptr',
              );
              expect(
                fftw_plan_r2r_1d(
                  badN,
                  a64.cast(),
                  b64.cast(),
                  FFTW_REDFT10,
                  FFTW_ESTIMATE,
                ),
                equals(ffi.nullptr),
                reason: 'fftw_plan_r2r_1d($badN) must return nullptr',
              );
            }
          });
        });

        withFftwBufferF32<void>(16, (a32, _) {
          withFftwBufferF32<void>(16, (b32, _) {
            for (final badN in const <int>[0, -1, -8]) {
              expect(
                fftwf_plan_dft_1d(
                  badN,
                  a32.cast(),
                  b32.cast(),
                  FFTW_FORWARD,
                  FFTW_ESTIMATE,
                ),
                equals(ffi.nullptr),
                reason: 'fftwf_plan_dft_1d($badN) must return nullptr',
              );
              expect(
                fftwf_plan_dft_r2c_1d(
                  badN,
                  a32.cast(),
                  b32.cast(),
                  FFTW_ESTIMATE,
                ),
                equals(ffi.nullptr),
                reason: 'fftwf_plan_dft_r2c_1d($badN) must return nullptr',
              );
              expect(
                fftwf_plan_r2r_1d(
                  badN,
                  a32.cast(),
                  b32.cast(),
                  FFTW_REDFT10,
                  FFTW_ESTIMATE,
                ),
                equals(ffi.nullptr),
                reason: 'fftwf_plan_r2r_1d($badN) must return nullptr',
              );
            }
          });
        });
      },
    );

    test(
      '[F2] raw ffi.dart 2D C2R with FFTW_PRESERVE_INPUT returns nullptr while 1D C2R succeeds and preserves input',
      () {
        ensurePlannerThreadSafe();
        const flags = FFTW_ESTIMATE | FFTW_PRESERVE_INPUT;

        // f64: 2D C2R rejects FFTW_PRESERVE_INPUT, 1D C2R succeeds & preserves.
        withFftwBufferF64<void>(4 * 6, (inRaw, inView) {
          withFftwBufferF64<void>(4 * 4, (outRaw, _) {
            final plan2d = fftw_plan_dft_c2r_2d(
              4,
              4,
              inRaw.cast(),
              outRaw.cast(),
              flags,
            );
            expect(plan2d, equals(ffi.nullptr));

            final spec1d = rawR2c1dF64(realSignalF64(8, seed: 201));
            final specSnap = Float64List.fromList(spec1d);
            final plan1d = fftw_plan_dft_c2r_1d(
              8,
              inRaw.cast(),
              outRaw.cast(),
              flags,
            );
            expect(plan1d, isNot(equals(ffi.nullptr)));
            try {
              inView.setRange(0, spec1d.length, spec1d);
              fftw_execute(plan1d);
              expectBitwiseEqualF64(
                Float64List.fromList(inView.sublist(0, spec1d.length)),
                specSnap,
                reason:
                    '1D C2R f64 with FFTW_PRESERVE_INPUT must preserve input',
              );
            } finally {
              fftw_destroy_plan(plan1d);
            }
          });
        });

        // f32: identical behavior.
        withFftwBufferF32<void>(4 * 6, (inRaw, inView) {
          withFftwBufferF32<void>(4 * 4, (outRaw, _) {
            final plan2d = fftwf_plan_dft_c2r_2d(
              4,
              4,
              inRaw.cast(),
              outRaw.cast(),
              flags,
            );
            expect(plan2d, equals(ffi.nullptr));

            final spec1d = rawR2c1dF32(realSignalF32(8, seed: 202));
            final specSnap = Float32List.fromList(spec1d);
            final plan1d = fftwf_plan_dft_c2r_1d(
              8,
              inRaw.cast(),
              outRaw.cast(),
              flags,
            );
            expect(plan1d, isNot(equals(ffi.nullptr)));
            try {
              inView.setRange(0, spec1d.length, spec1d);
              fftwf_execute(plan1d);
              expectBitwiseEqualF32(
                Float32List.fromList(inView.sublist(0, spec1d.length)),
                specSnap,
                reason:
                    '1D C2R f32 with FFTW_PRESERVE_INPUT must preserve input',
              );
            } finally {
              fftwf_destroy_plan(plan1d);
            }
          });
        });
      },
    );

    test(
      '[F2] raw ffi.dart fftw_plan_r2r_1d and fftwf_plan_r2r_1d return nullptr for FFTW_REDFT00 at N=1',
      () {
        ensurePlannerThreadSafe();
        const validKinds = <int>[
          FFTW_REDFT01,
          FFTW_REDFT10,
          FFTW_REDFT11,
          FFTW_RODFT00,
          FFTW_RODFT01,
          FFTW_RODFT10,
          FFTW_RODFT11,
        ];

        withFftwBufferF64<void>(1, (inRaw, _) {
          withFftwBufferF64<void>(1, (outRaw, _) {
            expect(
              fftw_plan_r2r_1d(
                1,
                inRaw.cast(),
                outRaw.cast(),
                FFTW_REDFT00,
                FFTW_ESTIMATE,
              ),
              equals(ffi.nullptr),
            );
            for (final kind in validKinds) {
              final plan = fftw_plan_r2r_1d(
                1,
                inRaw.cast(),
                outRaw.cast(),
                kind,
                FFTW_ESTIMATE,
              );
              expect(plan, isNot(equals(ffi.nullptr)));
              fftw_destroy_plan(plan);
            }
          });
        });

        withFftwBufferF32<void>(1, (inRaw, _) {
          withFftwBufferF32<void>(1, (outRaw, _) {
            expect(
              fftwf_plan_r2r_1d(
                1,
                inRaw.cast(),
                outRaw.cast(),
                FFTW_REDFT00,
                FFTW_ESTIMATE,
              ),
              equals(ffi.nullptr),
            );
            for (final kind in validKinds) {
              final plan = fftwf_plan_r2r_1d(
                1,
                inRaw.cast(),
                outRaw.cast(),
                kind,
                FFTW_ESTIMATE,
              );
              expect(plan, isNot(equals(ffi.nullptr)));
              fftwf_destroy_plan(plan);
            }
          });
        });
      },
    );

    test(
      '[F2] raw ffi.dart fftw_plan_dft_1d and fftwf_plan_dft_1d with FFTW_MEASURE match oracle on prime N=17',
      () async {
        final x64 = complexSignalF64(17, seed: 203);
        final x32 = complexSignalF32(17, seed: 204);

        // rawC2c1d* populates the buffer AFTER planning so FFTW_MEASURE
        // benchmark writes do not corrupt caller data.
        final out64 = rawC2c1dF64(x64, sign: FFTW_FORWARD, flags: FFTW_MEASURE);
        final out32 = rawC2c1dF32(x32, sign: FFTW_FORWARD, flags: FFTW_MEASURE);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[17],
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[17],
            direction: 'forward',
            data: toDoubleList(x32),
          ),
        ]);
        expectCloseList(
          out64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          out32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );
  });

  group('Tier 2 — F3 Buffer Boundary & Offset Cases', () {
    test(
      '[F3] AlignedBuffer and AlignedBufferF32 reject zero/negative lengths and mismatched copyFrom',
      () {
        final invalidError = anyOf(isA<ArgumentError>(), isA<RangeError>());
        expect(() => AlignedBuffer(0), throwsA(invalidError));
        expect(() => AlignedBuffer(-1), throwsA(invalidError));
        expect(() => AlignedBuffer.complex(0), throwsA(invalidError));
        expect(() => AlignedBuffer.complex(-4), throwsA(invalidError));
        expect(
          () => AlignedBuffer.fromList(Float64List(0)),
          throwsA(invalidError),
        );

        expect(() => AlignedBufferF32(0), throwsA(invalidError));
        expect(() => AlignedBufferF32(-1), throwsA(invalidError));
        expect(() => AlignedBufferF32.complex(0), throwsA(invalidError));
        expect(() => AlignedBufferF32.complex(-4), throwsA(invalidError));
        expect(
          () => AlignedBufferF32.fromList(Float32List(0)),
          throwsA(invalidError),
        );

        final b64 = AlignedBuffer(8);
        final b32 = AlignedBufferF32(8);
        try {
          expect(() => b64.copyFrom(Float64List(7)), throwsA(invalidError));
          expect(() => b64.copyFrom(Float64List(9)), throwsA(invalidError));
          expect(() => b32.copyFrom(Float32List(7)), throwsA(invalidError));
          expect(() => b32.copyFrom(Float32List(9)), throwsA(invalidError));
        } finally {
          b64.dispose();
          b32.dispose();
        }
      },
    );

    test(
      '[F3] AlignedBuffer.fromList and toList return independent copies without aliasing caller TypedData',
      () {
        final src64 = realSignalF64(8, seed: 205);
        final orig64 = Float64List.fromList(src64);
        final b64 = AlignedBuffer.fromList(src64);
        try {
          src64[0] = 12345.0;
          expect(b64.asTypedList()[0], equals(orig64[0]));

          final snap64 = b64.toList();
          snap64[1] = -98765.0;
          expect(b64.asTypedList()[1], equals(orig64[1]));
        } finally {
          b64.dispose();
        }

        final src32 = realSignalF32(8, seed: 206);
        final orig32 = Float32List.fromList(src32);
        final b32 = AlignedBufferF32.fromList(src32);
        try {
          src32[0] = 12345.0;
          expect(b32.asTypedList()[0], equals(orig32[0]));

          final snap32 = b32.toList();
          snap32[1] = -98765.0;
          expect(b32.asTypedList()[1], equals(orig32[1]));
        } finally {
          b32.dispose();
        }
      },
    );

    test(
      '[F3] AlignedBuffer and AlignedBufferF32 boundary lengths 1 and large prime 4099 maintain SIMD alignment',
      () {
        for (final len in const <int>[1, 4099]) {
          final b64 = AlignedBuffer(len);
          final b32 = AlignedBufferF32(len);
          try {
            expect(b64.asTypedList().length, equals(len));
            expect(b64.pointer.address % 16, equals(0));
            b64.asTypedList()[0] = 1.25;
            b64.asTypedList()[len - 1] = -2.5;
            expect(b64.toList()[len - 1], equals(-2.5));

            expect(b32.asTypedList().length, equals(len));
            expect(b32.pointer.address % 16, equals(0));
            b32.asTypedList()[0] = 1.25;
            b32.asTypedList()[len - 1] = -2.5;
            expect(b32.toList()[len - 1], equals(-2.5));
          } finally {
            b64.dispose();
            b32.dispose();
          }
        }
      },
    );

    test(
      '[F3] executeList handles Float64List.sublistView and Float32List.sublistView with non-zero offsetInBytes',
      () async {
        // Embed a 16-point complex signal at offset 5 inside a larger buffer.
        final backing64 = complexSignalF64(25, seed: 207);
        final slice64 = Float64List.sublistView(backing64, 10, 42);
        expect(slice64.offsetInBytes, greaterThan(0));
        expect(slice64.length, equals(32));

        final outBacking64 = Float64List(50)..fillRange(0, 50, -42.0);
        final outSlice64 = Float64List.sublistView(outBacking64, 6, 38);

        final backing32 = complexSignalF32(25, seed: 208);
        final slice32 = Float32List.sublistView(backing32, 10, 42);
        expect(slice32.offsetInBytes, greaterThan(0));
        expect(slice32.length, equals(32));

        final outBacking32 = Float32List(50)..fillRange(0, 50, -42.0);
        final outSlice32 = Float32List.sublistView(outBacking32, 6, 38);

        final p64 = FftPlan.c2c1d(16);
        final p32 = FftPlanF32.c2c1d(16);
        try {
          p64.executeList(slice64, outSlice64);
          p32.executeList(slice32, outSlice32);
        } finally {
          p64.dispose();
          p32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(slice64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(slice32),
          ),
        ]);

        expectCloseList(
          outSlice64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outSlice32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
        // Verify elements outside the output view were untouched.
        for (var i = 0; i < 6; i++) {
          expect(outBacking64[i], equals(-42.0));
          expect(outBacking32[i], equals(-42.0));
        }
        for (var i = 38; i < 50; i++) {
          expect(outBacking64[i], equals(-42.0));
          expect(outBacking32[i], equals(-42.0));
        }
      },
    );
  });

  group('Tier 2 — F4 Idempotent Dispose & Post-Dispose StateError', () {
    test(
      '[F4] AlignedBuffer double and triple dispose is idempotent and post-dispose access throws StateError',
      () {
        final buf = AlignedBuffer(8);
        buf.dispose();
        buf.dispose();
        buf.dispose();
        expect(buf.isDisposed, isTrue);

        expect(() => buf.pointer, throwsStateError);
        expect(buf.asTypedList, throwsStateError);
        expect(buf.toList, throwsStateError);
        expect(() => buf.copyFrom(Float64List(8)), throwsStateError);
        expect(buf.zero, throwsStateError);
      },
    );

    test(
      '[F4] AlignedBufferF32 double and triple dispose is idempotent and post-dispose access throws StateError',
      () {
        final buf = AlignedBufferF32(8);
        buf.dispose();
        buf.dispose();
        buf.dispose();
        expect(buf.isDisposed, isTrue);

        expect(() => buf.pointer, throwsStateError);
        expect(buf.asTypedList, throwsStateError);
        expect(buf.toList, throwsStateError);
        expect(() => buf.copyFrom(Float32List(8)), throwsStateError);
        expect(buf.zero, throwsStateError);
      },
    );

    test(
      '[F4] FftPlan double and triple dispose is idempotent and post-dispose execute and executeList throw StateError',
      () {
        final plan = FftPlan.c2c1d(8);
        final inBuf = AlignedBuffer.complex(8);
        final outBuf = AlignedBuffer.complex(8);
        try {
          plan.dispose();
          plan.dispose();
          plan.dispose();
          expect(plan.isDisposed, isTrue);

          expect(() => plan.execute(inBuf, outBuf), throwsStateError);
          expect(() => plan.executeList(Float64List(16)), throwsStateError);
        } finally {
          inBuf.dispose();
          outBuf.dispose();
        }
      },
    );

    test(
      '[F4] FftPlanF32 double and triple dispose is idempotent and post-dispose execute and executeList throw StateError',
      () {
        final plan = FftPlanF32.c2c1d(8);
        final inBuf = AlignedBufferF32.complex(8);
        final outBuf = AlignedBufferF32.complex(8);
        try {
          plan.dispose();
          plan.dispose();
          plan.dispose();
          expect(plan.isDisposed, isTrue);

          expect(() => plan.execute(inBuf, outBuf), throwsStateError);
          expect(() => plan.executeList(Float32List(16)), throwsStateError);
        } finally {
          inBuf.dispose();
          outBuf.dispose();
        }
      },
    );

    test(
      '[F4] executing live FftPlan or FftPlanF32 with disposed input or output buffer throws StateError without corrupting plan',
      () {
        final p64 = FftPlan.c2c1d(8);
        final liveIn64 = AlignedBuffer.fromList(complexSignalF64(8, seed: 209));
        final liveOut64 = AlignedBuffer.complex(8);
        final deadIn64 = AlignedBuffer.complex(8)..dispose();
        final deadOut64 = AlignedBuffer.complex(8)..dispose();
        try {
          expect(() => p64.execute(deadIn64, liveOut64), throwsStateError);
          expect(() => p64.execute(liveIn64, deadOut64), throwsStateError);
          // Live plan must still work cleanly afterward.
          p64.execute(liveIn64, liveOut64);
          expectParsevalC2c(
            liveIn64.toList(),
            liveOut64.toList(),
            tol: kTolF64,
          );
        } finally {
          p64.dispose();
          liveIn64.dispose();
          liveOut64.dispose();
        }

        final p32 = FftPlanF32.c2c1d(8);
        final liveIn32 = AlignedBufferF32.fromList(
          complexSignalF32(8, seed: 210),
        );
        final liveOut32 = AlignedBufferF32.complex(8);
        final deadIn32 = AlignedBufferF32.complex(8)..dispose();
        final deadOut32 = AlignedBufferF32.complex(8)..dispose();
        try {
          expect(() => p32.execute(deadIn32, liveOut32), throwsStateError);
          expect(() => p32.execute(liveIn32, deadOut32), throwsStateError);
          p32.execute(liveIn32, liveOut32);
          expectParsevalC2c(
            liveIn32.toList(),
            liveOut32.toList(),
            tol: kTolF32,
          );
        } finally {
          p32.dispose();
          liveIn32.dispose();
          liveOut32.dispose();
        }
      },
    );
  });
}
