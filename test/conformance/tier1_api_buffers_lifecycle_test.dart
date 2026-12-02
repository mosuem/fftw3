@Tags(['tier1'])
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

  group('Tier 1 — F2 Two-Tier API Surface', () {
    test(
      '[F2] raw ffi.dart f64 1D C2C plan, execute, and destroy match oracle',
      () async {
        final input = complexSignalF64(16, seed: 101);
        final actual = rawC2c1dF64(
          input,
          sign: FFTW_FORWARD,
          flags: FFTW_ESTIMATE,
        );
        final expected = await oracle.fftC2c(
          dtype: 'f64',
          shape: const <int>[16],
          direction: 'forward',
          data: toDoubleList(input),
        );
        expectCloseList(actual, expected, tol: kTolF64);
      },
    );

    test(
      '[F2] raw ffi.dart f32 1D C2C plan, execute, and destroy match oracle',
      () async {
        final input = complexSignalF32(16, seed: 102);
        final actual = rawC2c1dF32(
          input,
          sign: FFTW_FORWARD,
          flags: FFTW_ESTIMATE,
        );
        final expected = await oracle.fftC2c(
          dtype: 'f32',
          shape: const <int>[16],
          direction: 'forward',
          data: toDoubleList(input),
        );
        expectCloseList(actual, expected, tol: kTolF32);
      },
    );

    test(
      '[F2] raw ffi.dart exports exact FFTW3 direction, flag, and r2r kind constants',
      () {
        expect(FFTW_FORWARD, equals(-1));
        expect(FFTW_BACKWARD, equals(1));

        expect(FFTW_MEASURE, equals(0));
        expect(FFTW_DESTROY_INPUT, equals(1));
        expect(FFTW_UNALIGNED, equals(2));
        expect(FFTW_EXHAUSTIVE, equals(8));
        expect(FFTW_PRESERVE_INPUT, equals(16));
        expect(FFTW_PATIENT, equals(32));
        expect(FFTW_ESTIMATE, equals(64));

        expect(FFTW_REDFT00, equals(3));
        expect(FFTW_REDFT01, equals(4));
        expect(FFTW_REDFT10, equals(5));
        expect(FFTW_REDFT11, equals(6));
        expect(FFTW_RODFT00, equals(7));
        expect(FFTW_RODFT01, equals(8));
        expect(FFTW_RODFT10, equals(9));
        expect(FFTW_RODFT11, equals(10));
      },
    );

    test(
      '[F2] raw ffi.dart and high-level fftw3.dart produce matching f64 and f32 1D R2C results',
      () {
        final x64 = realSignalF64(16, seed: 103);
        final raw64 = rawR2c1dF64(x64);
        final plan64 = FftPlan.r2c1d(16);
        try {
          final hi64 = plan64.executeList(x64);
          expectCloseList(hi64, raw64, tol: kParityTolF64);
        } finally {
          plan64.dispose();
        }

        final x32 = realSignalF32(16, seed: 104);
        final raw32 = rawR2c1dF32(x32);
        final plan32 = FftPlanF32.r2c1d(16);
        try {
          final hi32 = plan32.executeList(x32);
          expectCloseList(hi32, raw32, tol: kParityTolF32);
        } finally {
          plan32.dispose();
        }
      },
    );

    test(
      '[F2] raw ffi.dart f64 and f32 r2r and many_dft bindings match oracle',
      () async {
        final r64 = realSignalF64(12, seed: 105);
        final r32 = realSignalF32(12, seed: 106);
        final many64 = complexSignalF64(3 * 8, seed: 107);

        final actualR2r64 = rawR2r1dF64(r64, FFTW_REDFT10);
        final actualR2r32 = rawR2r1dF32(r32, FFTW_RODFT10);
        final actualMany64 = rawManyC2cF64(
          many64,
          const <int>[8],
          3,
          idist: 8,
          odist: 8,
          outputComplexLength: 3 * 8,
          sign: FFTW_FORWARD,
        );

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dct2'],
            data: toDoubleList(r64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[12],
            kinds: const <String>['dst2'],
            data: toDoubleList(r32),
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: const <int>[8],
            howmany: 3,
            direction: 'forward',
            data: toDoubleList(many64),
            idist: 8,
            odist: 8,
          ),
        ]);

        expectCloseList(
          actualR2r64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          actualR2r32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
        expectCloseList(
          actualMany64,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
      },
    );
  });

  group('Tier 1 — F3 Dual Buffer Modes', () {
    test(
      '[F3] AlignedBuffer f64 zero-copy construction, SIMD alignment, view mutation, copyFrom, and zero',
      () {
        final buf = AlignedBuffer(16);
        final complexBuf = AlignedBuffer.complex(8);
        final source = realSignalF64(16, seed: 108);
        final fromBuf = AlignedBuffer.fromList(source);
        try {
          expect(buf.asTypedList().length, equals(16));
          expect(complexBuf.asTypedList().length, equals(16));
          expect(fromBuf.asTypedList().length, equals(16));

          expect(buf.pointer.address % 16, equals(0));
          expect(complexBuf.pointer.address % 16, equals(0));
          expect(fromBuf.pointer.address % 16, equals(0));

          final view = buf.asTypedList();
          view[0] = 3.25;
          view[15] = -7.5;
          final snapshot = buf.toList();
          expect(snapshot[0], equals(3.25));
          expect(snapshot[15], equals(-7.5));

          buf.copyFrom(source);
          expectBitwiseEqualF64(buf.toList(), source);
          expectBitwiseEqualF64(fromBuf.toList(), source);

          buf.zero();
          for (final v in buf.asTypedList()) {
            expect(v, equals(0.0));
          }
        } finally {
          buf.dispose();
          complexBuf.dispose();
          fromBuf.dispose();
        }
      },
    );

    test(
      '[F3] AlignedBufferF32 zero-copy construction, SIMD alignment, view mutation, copyFrom, and zero',
      () {
        final buf = AlignedBufferF32(16);
        final complexBuf = AlignedBufferF32.complex(8);
        final source = realSignalF32(16, seed: 109);
        final fromBuf = AlignedBufferF32.fromList(source);
        try {
          expect(buf.asTypedList().length, equals(16));
          expect(complexBuf.asTypedList().length, equals(16));
          expect(fromBuf.asTypedList().length, equals(16));

          expect(buf.pointer.address % 16, equals(0));
          expect(complexBuf.pointer.address % 16, equals(0));
          expect(fromBuf.pointer.address % 16, equals(0));

          final view = buf.asTypedList();
          view[0] = 1.5;
          view[15] = -4.25;
          final snapshot = buf.toList();
          expect(snapshot[0], equals(1.5));
          expect(snapshot[15], equals(-4.25));

          buf.copyFrom(source);
          expectBitwiseEqualF32(buf.toList(), source);
          expectBitwiseEqualF32(fromBuf.toList(), source);

          buf.zero();
          for (final v in buf.asTypedList()) {
            expect(v, equals(0.0));
          }
        } finally {
          buf.dispose();
          complexBuf.dispose();
          fromBuf.dispose();
        }
      },
    );

    test(
      '[F3] ordinary Float64List copy path via executeList matches zero-copy AlignedBuffer execute',
      () {
        final cIn = complexSignalF64(32, seed: 110);
        final cInCopy = Float64List.fromList(cIn);
        final cPlan = FftPlan.c2c1d(32);
        final cBufIn = AlignedBuffer.fromList(cIn);
        final cBufOut = AlignedBuffer.complex(32);
        try {
          cPlan.execute(cBufIn, cBufOut);
          final listOut = cPlan.executeList(cIn);
          expectCloseList(listOut, cBufOut.toList(), tol: kParityTolF64);
          expectBitwiseEqualF64(cIn, cInCopy, reason: 'C2C input mutated');
        } finally {
          cPlan.dispose();
          cBufIn.dispose();
          cBufOut.dispose();
        }

        final rIn = realSignalF64(32, seed: 111);
        final rInCopy = Float64List.fromList(rIn);
        final rPlan = FftPlan.r2c1d(32);
        final rBufIn = AlignedBuffer.fromList(rIn);
        final rBufOut = AlignedBuffer.complex(17);
        try {
          rPlan.execute(rBufIn, rBufOut);
          final listOut = rPlan.executeList(rIn);
          expectCloseList(listOut, rBufOut.toList(), tol: kParityTolF64);
          expectBitwiseEqualF64(rIn, rInCopy, reason: 'R2C input mutated');
        } finally {
          rPlan.dispose();
          rBufIn.dispose();
          rBufOut.dispose();
        }
      },
    );

    test(
      '[F3] ordinary Float32List copy path via executeList matches zero-copy AlignedBufferF32 execute',
      () {
        final cIn = complexSignalF32(32, seed: 112);
        final cInCopy = Float32List.fromList(cIn);
        final cPlan = FftPlanF32.c2c1d(32);
        final cBufIn = AlignedBufferF32.fromList(cIn);
        final cBufOut = AlignedBufferF32.complex(32);
        try {
          cPlan.execute(cBufIn, cBufOut);
          final listOut = cPlan.executeList(cIn);
          expectCloseList(listOut, cBufOut.toList(), tol: kParityTolF32);
          expectBitwiseEqualF32(cIn, cInCopy, reason: 'C2C f32 input mutated');
        } finally {
          cPlan.dispose();
          cBufIn.dispose();
          cBufOut.dispose();
        }

        final rIn = realSignalF32(32, seed: 113);
        final rInCopy = Float32List.fromList(rIn);
        final rPlan = FftPlanF32.r2c1d(32);
        final rBufIn = AlignedBufferF32.fromList(rIn);
        final rBufOut = AlignedBufferF32.complex(17);
        try {
          rPlan.execute(rBufIn, rBufOut);
          final listOut = rPlan.executeList(rIn);
          expectCloseList(listOut, rBufOut.toList(), tol: kParityTolF32);
          expectBitwiseEqualF32(rIn, rInCopy, reason: 'R2C f32 input mutated');
        } finally {
          rPlan.dispose();
          rBufIn.dispose();
          rBufOut.dispose();
        }
      },
    );

    test(
      '[F3] executeList writes into caller-provided output TypedData buffer for f64 and f32',
      () async {
        final x64 = complexSignalF64(16, seed: 114);
        final out64 = Float64List(32);
        final plan64 = FftPlan.c2c1d(16);
        final Float64List ret64;
        try {
          ret64 = plan64.executeList(x64, out64);
        } finally {
          plan64.dispose();
        }

        final x32 = complexSignalF32(16, seed: 115);
        final out32 = Float32List(32);
        final plan32 = FftPlanF32.c2c1d(16);
        final Float32List ret32;
        try {
          ret32 = plan32.executeList(x32, out32);
        } finally {
          plan32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(x32),
          ),
        ]);

        expect(identical(ret64, out64), isTrue);
        expect(identical(ret32, out32), isTrue);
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

  group('Tier 1 — F4 Finalizable & Dispose Lifecycle', () {
    test(
      '[F4] AlignedBuffer and AlignedBufferF32 implement Finalizable with clean dispose lifecycle',
      () {
        final b64 = AlignedBuffer(32);
        final b32 = AlignedBufferF32(32);
        try {
          expect(b64, isA<ffi.Finalizable>());
          expect(b32, isA<ffi.Finalizable>());
          expect(b64.isDisposed, isFalse);
          expect(b32.isDisposed, isFalse);
        } finally {
          b64.dispose();
          b32.dispose();
        }
        expect(b64.isDisposed, isTrue);
        expect(b32.isDisposed, isTrue);
      },
    );

    test(
      '[F4] FftPlan and FftPlanF32 implement Finalizable with clean dispose lifecycle',
      () {
        final p64 = FftPlan.c2c1d(16);
        final p32 = FftPlanF32.c2c1d(16);
        try {
          expect(p64, isA<ffi.Finalizable>());
          expect(p32, isA<ffi.Finalizable>());
          expect(p64.isDisposed, isFalse);
          expect(p32.isDisposed, isFalse);

          for (var i = 0; i < 3; i++) {
            final out64 = p64.executeList(complexSignalF64(16, seed: 120 + i));
            final out32 = p32.executeList(complexSignalF32(16, seed: 130 + i));
            expect(out64.length, equals(32));
            expect(out32.length, equals(32));
          }
        } finally {
          p64.dispose();
          p32.dispose();
        }
        expect(p64.isDisposed, isTrue);
        expect(p32.isDisposed, isTrue);
      },
    );

    test(
      '[F4] NativeFinalizer reclaims un-disposed AlignedBuffer and FftPlan allocations without crash',
      () async {
        // Intentionally drop short-lived buffers and plans without calling
        // dispose() so Dart's GC / NativeFinalizer path is exercised.
        var checksum = 0.0;
        for (var i = 0; i < 200; i++) {
          final b64 = AlignedBuffer.fromList(
            complexSignalF64(16, seed: 200 + i),
          );
          final o64 = AlignedBuffer.complex(16);
          final p64 = FftPlan.c2c1d(16);
          p64.execute(b64, o64);
          checksum += o64.asTypedList()[0];

          final b32 = AlignedBufferF32.fromList(
            complexSignalF32(16, seed: 500 + i),
          );
          final o32 = AlignedBufferF32.complex(16);
          final p32 = FftPlanF32.c2c1d(16);
          p32.execute(b32, o32);
          checksum += o32.asTypedList()[0];
        }
        expect(checksum.isFinite, isTrue);

        // Apply heap churn to trigger GC / NativeFinalizer sweeps.
        final churn = List<Float64List>.generate(64, (i) => Float64List(4096));
        expect(churn.length, equals(64));

        // Verify subsequent plans & executions remain completely accurate.
        final x = complexSignalF64(16, seed: 999);
        final plan = FftPlan.c2c1d(16);
        final Float64List actual;
        try {
          actual = plan.executeList(x);
        } finally {
          plan.dispose();
        }
        final expected = await oracle.fftC2c(
          dtype: 'f64',
          shape: const <int>[16],
          direction: 'forward',
          data: toDoubleList(x),
        );
        expectCloseList(actual, expected, tol: kTolF64);
      },
    );

    test(
      '[F4] repeated explicit alloc-execute-dispose cycles complete cleanly for f64 and f32',
      () {
        for (var i = 0; i < 500; i++) {
          final in64 = AlignedBuffer.fromList(
            complexSignalF64(8, seed: 1000 + i),
          );
          final out64 = AlignedBuffer.complex(8);
          final p64 = FftPlan.c2c1d(8);
          try {
            p64.execute(in64, out64);
            expect(out64.asTypedList()[0].isFinite, isTrue);
          } finally {
            p64.dispose();
            in64.dispose();
            out64.dispose();
          }

          final in32 = AlignedBufferF32.fromList(
            complexSignalF32(8, seed: 2000 + i),
          );
          final out32 = AlignedBufferF32.complex(8);
          final p32 = FftPlanF32.c2c1d(8);
          try {
            p32.execute(in32, out32);
            expect(out32.asTypedList()[0].isFinite, isTrue);
          } finally {
            p32.dispose();
            in32.dispose();
            out32.dispose();
          }
        }
      },
    );
  });
}
