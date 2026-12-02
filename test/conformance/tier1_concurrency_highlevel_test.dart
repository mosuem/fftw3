@Tags(['tier1'])
library;

import 'dart:ffi' as ffi;
import 'dart:isolate';
import 'dart:typed_data';

import 'package:fftw3/ffi.dart';
import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/raw_ffi_helpers.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 1 — F17 Thread-Safe Planner & New-Array Execution', () {
    test(
      '[F17] ensurePlannerThreadSafe is idempotent across repeated f64 and f32 calls',
      () {
        for (var i = 0; i < 10; i++) {
          ensurePlannerThreadSafe();
        }
        final p64 = FftPlan.c2c1d(16);
        final p32 = FftPlanF32.c2c1d(16);
        try {
          expect(p64.executeList(complexSignalF64(16, seed: 1701)).length, 32);
          expect(p32.executeList(complexSignalF32(16, seed: 1702)).length, 32);
        } finally {
          p64.dispose();
          p32.dispose();
        }
      },
    );

    test(
      '[F17] concurrent multi-isolate f64 planning, execution, and destruction via Isolate.run',
      () async {
        final results = await Future.wait<List<double>>(
          List<Future<List<double>>>.generate(4, (workerId) {
            return Isolate.run<List<double>>(() {
              final lengths = <int>[16, 17, 24, 31];
              late Float64List lastOut;
              for (var iter = 0; iter < 20; iter++) {
                final n = lengths[(workerId + iter) % lengths.length];
                final x = complexSignalF64(
                  n,
                  seed: 1710 + workerId * 100 + iter,
                );
                final fwd = FftPlan.c2c1d(n);
                final bwd = FftPlan.c2c1d(n, direction: FftDirection.backward);
                try {
                  final spec = fwd.executeList(x);
                  final back = bwd.executeList(spec);
                  for (var k = 0; k < x.length; k++) {
                    if ((back[k] / n - x[k]).abs() > 1e-10) {
                      throw StateError(
                        'Worker $workerId iter $iter round-trip mismatch',
                      );
                    }
                  }
                  lastOut = spec;
                } finally {
                  fwd.dispose();
                  bwd.dispose();
                }
              }
              return toDoubleList(lastOut);
            });
          }),
        );

        // Verify each worker's final spectrum against the oracle.
        final requests = <Map<String, Object?>>[];
        final lengths = <int>[16, 17, 24, 31];
        for (var workerId = 0; workerId < 4; workerId++) {
          final n = lengths[(workerId + 19) % lengths.length];
          final x = complexSignalF64(n, seed: 1710 + workerId * 100 + 19);
          requests.add(
            OracleRequest.fftC2c(
              dtype: 'f64',
              shape: <int>[n],
              direction: 'forward',
              data: toDoubleList(x),
            ),
          );
        }
        final expected = await oracle.runBatch(requests);
        for (var workerId = 0; workerId < 4; workerId++) {
          expectCloseList(
            results[workerId],
            OracleClient.extractDoubles(expected[workerId]),
            tol: kTolF64,
          );
        }
      },
    );

    test(
      '[F17] concurrent multi-isolate f32 planning, execution, and destruction via Isolate.run',
      () async {
        final results = await Future.wait<List<double>>(
          List<Future<List<double>>>.generate(4, (workerId) {
            return Isolate.run<List<double>>(() {
              final lengths = <int>[16, 17, 24, 31];
              late Float32List lastOut;
              for (var iter = 0; iter < 20; iter++) {
                final n = lengths[(workerId + iter) % lengths.length];
                final x = complexSignalF32(
                  n,
                  seed: 1720 + workerId * 100 + iter,
                );
                final fwd = FftPlanF32.c2c1d(n);
                final bwd = FftPlanF32.c2c1d(
                  n,
                  direction: FftDirection.backward,
                );
                try {
                  final spec = fwd.executeList(x);
                  final back = bwd.executeList(spec);
                  for (var k = 0; k < x.length; k++) {
                    if ((back[k] / n - x[k]).abs() > 1e-4) {
                      throw StateError(
                        'Worker $workerId iter $iter f32 round-trip mismatch',
                      );
                    }
                  }
                  lastOut = spec;
                } finally {
                  fwd.dispose();
                  bwd.dispose();
                }
              }
              return toDoubleList(lastOut);
            });
          }),
        );

        final requests = <Map<String, Object?>>[];
        final lengths = <int>[16, 17, 24, 31];
        for (var workerId = 0; workerId < 4; workerId++) {
          final n = lengths[(workerId + 19) % lengths.length];
          final x = complexSignalF32(n, seed: 1720 + workerId * 100 + 19);
          requests.add(
            OracleRequest.fftC2c(
              dtype: 'f32',
              shape: <int>[n],
              direction: 'forward',
              data: toDoubleList(x),
            ),
          );
        }
        final expected = await oracle.runBatch(requests);
        for (var workerId = 0; workerId < 4; workerId++) {
          expectCloseList(
            results[workerId],
            OracleClient.extractDoubles(expected[workerId]),
            tol: kTolF32,
          );
        }
      },
    );

    test(
      '[F17] single FftPlan new-array execution across distinct AlignedBuffer pairs produces independent results',
      () async {
        const n = 16;
        final plan = FftPlan.c2c1d(n);
        final inputs = List<Float64List>.generate(
          5,
          (i) => complexSignalF64(n, seed: 1730 + i),
        );
        final inBufs = inputs.map(AlignedBuffer.fromList).toList();
        final outBufs = List<AlignedBuffer>.generate(
          5,
          (_) => AlignedBuffer.complex(n),
        );
        final outputs = <Float64List>[];
        try {
          for (var i = 0; i < 5; i++) {
            plan.execute(inBufs[i], outBufs[i]);
          }
          for (var i = 0; i < 5; i++) {
            outputs.add(outBufs[i].toList());
          }
        } finally {
          plan.dispose();
          for (final b in inBufs) {
            b.dispose();
          }
          for (final b in outBufs) {
            b.dispose();
          }
        }

        final expected = await oracle.runBatch(
          inputs
              .map(
                (x) => OracleRequest.fftC2c(
                  dtype: 'f64',
                  shape: const <int>[n],
                  direction: 'forward',
                  data: toDoubleList(x),
                ),
              )
              .toList(),
        );
        for (var i = 0; i < 5; i++) {
          expectCloseList(
            outputs[i],
            OracleClient.extractDoubles(expected[i]),
            tol: kTolF64,
          );
        }
      },
    );

    test(
      '[F17] raw ffi.dart fftw_execute_dft and fftwf_execute_dft new-array execution on fresh aligned buffers',
      () async {
        ensurePlannerThreadSafe();
        const n = 16;
        final x64 = complexSignalF64(n, seed: 1740);
        final x32 = complexSignalF32(n, seed: 1741);

        final out64 = withFftwBufferF64<Float64List>(2 * n, (planIn, _) {
          return withFftwBufferF64<Float64List>(2 * n, (planOut, _) {
            final plan = fftw_plan_dft_1d(
              n,
              planIn.cast(),
              planOut.cast(),
              FFTW_FORWARD,
              FFTW_ESTIMATE,
            );
            expect(plan, isNot(equals(ffi.nullptr)));
            try {
              return withFftwBufferF64<Float64List>(2 * n, (freshIn, inView) {
                return withFftwBufferF64<Float64List>(2 * n, (
                  freshOut,
                  outView,
                ) {
                  inView.setAll(0, x64);
                  fftw_execute_dft(plan, freshIn.cast(), freshOut.cast());
                  return Float64List.fromList(outView);
                });
              });
            } finally {
              fftw_destroy_plan(plan);
            }
          });
        });

        final out32 = withFftwBufferF32<Float32List>(2 * n, (planIn, _) {
          return withFftwBufferF32<Float32List>(2 * n, (planOut, _) {
            final plan = fftwf_plan_dft_1d(
              n,
              planIn.cast(),
              planOut.cast(),
              FFTW_FORWARD,
              FFTW_ESTIMATE,
            );
            expect(plan, isNot(equals(ffi.nullptr)));
            try {
              return withFftwBufferF32<Float32List>(2 * n, (freshIn, inView) {
                return withFftwBufferF32<Float32List>(2 * n, (
                  freshOut,
                  outView,
                ) {
                  inView.setAll(0, x32);
                  fftwf_execute_dft(plan, freshIn.cast(), freshOut.cast());
                  return Float32List.fromList(outView);
                });
              });
            } finally {
              fftwf_destroy_plan(plan);
            }
          });
        });

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[n],
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[n],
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

    test(
      '[F17] mixed f64 and f32 concurrent Isolate.run workers plan and execute simultaneously without race',
      () async {
        final futures = List<Future<double>>.generate(6, (workerId) {
          final useF64 = workerId.isEven;
          return Isolate.run<double>(() {
            var acc = 0.0;
            for (var i = 0; i < 15; i++) {
              final n = 12 + (i % 7);
              if (useF64) {
                final x = realSignalF64(n, seed: 1750 + workerId * 50 + i);
                final r2c = FftPlan.r2c1d(n);
                final c2r = FftPlan.c2r1d(n);
                try {
                  final spec = r2c.executeList(x);
                  final back = c2r.executeList(spec);
                  for (var j = 0; j < n; j++) {
                    if ((back[j] / n - x[j]).abs() > 1e-10) {
                      throw StateError('f64 worker $workerId mismatch');
                    }
                  }
                  acc += spec[0];
                } finally {
                  r2c.dispose();
                  c2r.dispose();
                }
              } else {
                final x = realSignalF32(n, seed: 1750 + workerId * 50 + i);
                final r2c = FftPlanF32.r2c1d(n);
                final c2r = FftPlanF32.c2r1d(n);
                try {
                  final spec = r2c.executeList(x);
                  final back = c2r.executeList(spec);
                  for (var j = 0; j < n; j++) {
                    if ((back[j] / n - x[j]).abs() > 1e-4) {
                      throw StateError('f32 worker $workerId mismatch');
                    }
                  }
                  acc += spec[0];
                } finally {
                  r2c.dispose();
                  c2r.dispose();
                }
              }
            }
            return acc;
          });
        });

        final totals = await Future.wait<double>(futures);
        expect(totals.length, equals(6));
        for (final t in totals) {
          expect(t.isFinite, isTrue);
        }
      },
    );
  });

  group('Tier 1 — F18 High-Level AlignedBuffer, FftPlan & One-Shot Helpers', () {
    test(
      '[F18] one-shot f64 fft1d and ifft1d convenience helpers match oracle',
      () async {
        final x = complexSignalF64(16, seed: 1801);
        final fwd = fft1d(x);
        final bwd = ifft1d(fwd);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(x),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[16],
            direction: 'backward',
            data: toDoubleList(fwd),
          ),
        ]);
        expectCloseList(
          fwd,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          bwd,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F18] one-shot f32 fft1dF32 and ifft1dF32 convenience helpers match oracle',
      () async {
        final x = complexSignalF32(16, seed: 1802);
        final fwd = fft1dF32(x);
        final bwd = ifft1dF32(fwd);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(x),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[16],
            direction: 'backward',
            data: toDoubleList(fwd),
          ),
        ]);
        expectCloseList(
          fwd,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF32,
        );
        expectCloseList(
          bwd,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F18] one-shot f64 rfft1d and irfft1d convenience helpers match oracle',
      () async {
        final xEven = realSignalF64(16, seed: 1803);
        final xOdd = realSignalF64(15, seed: 1804);
        final sEven = rfft1d(xEven);
        final rEven = irfft1d(sEven, 16);
        final sOdd = rfft1d(xOdd);
        final rOdd = irfft1d(sOdd, 15);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: const <int>[16],
            data: toDoubleList(xEven),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: const <int>[16],
            data: toDoubleList(sEven),
          ),
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: const <int>[15],
            data: toDoubleList(xOdd),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: const <int>[15],
            data: toDoubleList(sOdd),
          ),
        ]);
        expectCloseList(
          sEven,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          rEven,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          sOdd,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          rOdd,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F18] one-shot f32 rfft1dF32 and irfft1dF32 convenience helpers match oracle',
      () async {
        final xEven = realSignalF32(16, seed: 1805);
        final xOdd = realSignalF32(15, seed: 1806);
        final sEven = rfft1dF32(xEven);
        final rEven = irfft1dF32(sEven, 16);
        final sOdd = rfft1dF32(xOdd);
        final rOdd = irfft1dF32(sOdd, 15);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: const <int>[16],
            data: toDoubleList(xEven),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: const <int>[16],
            data: toDoubleList(sEven),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: const <int>[15],
            data: toDoubleList(xOdd),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: const <int>[15],
            data: toDoubleList(sOdd),
          ),
        ]);
        expectCloseList(
          sEven,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF32,
        );
        expectCloseList(
          rEven,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
        expectCloseList(
          sOdd,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          rOdd,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F18] one-shot f64 and f32 dct1d and dst1d convenience helpers match oracle',
      () async {
        final x64 = realSignalF64(12, seed: 1807);
        final x32 = realSignalF32(12, seed: 1808);

        final dctDef64 = dct1d(x64);
        final dct4f64 = dct1d(x64, kind: R2rKind.dct4);
        final dstDef64 = dst1d(x64);
        final dst2f64 = dst1d(x64, kind: R2rKind.dst2);

        final dctDef32 = dct1dF32(x32);
        final dstDef32 = dst1dF32(x32);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dct2'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dct4'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dst1'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dst2'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[12],
            kinds: const <String>['dct2'],
            data: toDoubleList(x32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[12],
            kinds: const <String>['dst1'],
            data: toDoubleList(x32),
          ),
        ]);

        expectCloseList(
          dctDef64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          dct4f64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          dstDef64,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          dst2f64,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF64,
        );
        expectCloseList(
          dctDef32,
          OracleClient.extractDoubles(batch[4]),
          tol: kTolF32,
        );
        expectCloseList(
          dstDef32,
          OracleClient.extractDoubles(batch[5]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F18] one-shot f64 and f32 fftNd and ifftNd convenience helpers match oracle',
      () async {
        const shape = <int>[4, 6];
        final x64 = complexSignalF64(24, seed: 1809);
        final x32 = complexSignalF32(24, seed: 1810);

        final f64 = fftNd(x64, shape);
        final i64 = ifftNd(f64, shape);
        final f32 = fftNdF32(x32, shape);
        final i32 = ifftNdF32(f32, shape);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'backward',
            data: toDoubleList(f64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(x32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: shape,
            direction: 'backward',
            data: toDoubleList(f32),
          ),
        ]);
        expectCloseList(
          f64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          i64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          f32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          i32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F18] one-shot f64 and f32 rfftNd, irfftNd, and r2rNd convenience helpers match oracle',
      () async {
        const shape = <int>[4, 5];
        final x64 = realSignalF64(20, seed: 1811);
        final x32 = realSignalF32(20, seed: 1812);

        final r64 = rfftNd(x64, shape);
        final ir64 = irfftNd(r64, shape);
        final r2r64 = r2rNd(x64, shape, const <R2rKind>[
          R2rKind.dct2,
          R2rKind.dst1,
        ]);

        final r32 = rfftNdF32(x32, shape);
        final ir32 = irfftNdF32(r32, shape);
        final r2r32 = r2rNdF32(x32, shape, const <R2rKind>[
          R2rKind.dct2,
          R2rKind.dst1,
        ]);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(r64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: shape,
            kinds: const <String>['dct2', 'dst1'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(x32),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(r32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: shape,
            kinds: const <String>['dct2', 'dst1'],
            data: toDoubleList(x32),
          ),
        ]);

        expectCloseList(
          r64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          ir64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          r2r64,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          r32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
        expectCloseList(
          ir32,
          OracleClient.extractDoubles(batch[4]),
          tol: kTolF32,
        );
        expectCloseList(
          r2r32,
          OracleClient.extractDoubles(batch[5]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F18] reusable FftPlan and FftPlanF32 execute repeatedly on 10 changing inputs without re-planning',
      () async {
        const n = 16;
        final p64 = FftPlan.c2c1d(n);
        final p32 = FftPlanF32.c2c1d(n);
        final inBuf64 = AlignedBuffer.complex(n);
        final outBuf64 = AlignedBuffer.complex(n);
        final inBuf32 = AlignedBufferF32.complex(n);
        final outBuf32 = AlignedBufferF32.complex(n);

        final actuals64 = <Float64List>[];
        final actuals32 = <Float32List>[];
        final requests = <Map<String, Object?>>[];
        try {
          for (var i = 0; i < 10; i++) {
            final x64 = complexSignalF64(n, seed: 1820 + i);
            inBuf64.copyFrom(x64);
            p64.execute(inBuf64, outBuf64);
            actuals64.add(outBuf64.toList());
            requests.add(
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: const <int>[n],
                direction: 'forward',
                data: toDoubleList(x64),
              ),
            );

            final x32 = complexSignalF32(n, seed: 1840 + i);
            inBuf32.copyFrom(x32);
            p32.execute(inBuf32, outBuf32);
            actuals32.add(outBuf32.toList());
            requests.add(
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: const <int>[n],
                direction: 'forward',
                data: toDoubleList(x32),
              ),
            );
          }
        } finally {
          p64.dispose();
          p32.dispose();
          inBuf64.dispose();
          outBuf64.dispose();
          inBuf32.dispose();
          outBuf32.dispose();
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < 10; i++) {
          expectCloseList(
            actuals64[i],
            OracleClient.extractDoubles(batch[2 * i]),
            tol: kTolF64,
          );
          expectCloseList(
            actuals32[i],
            OracleClient.extractDoubles(batch[2 * i + 1]),
            tol: kTolF32,
          );
        }
      },
    );
  });
}
