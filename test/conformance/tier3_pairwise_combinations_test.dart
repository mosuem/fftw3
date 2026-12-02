@Tags(['tier3'])
library;

import 'dart:isolate';
import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/raw_ffi_helpers.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 3 — Cross-Feature Pairwise Combinations', () {
    test(
      '[F2+F13] raw ffi.dart 3D prime C2C (5x7x3) matches high-level FftPlan.c2c3d and oracle (f64 and f32)',
      () async {
        const shape = <int>[5, 7, 3];
        final n = shapeProduct(shape);
        final x64 = complexSignalF64(n, seed: 7001);
        final x32 = complexSignalF32(n, seed: 7002);

        final raw64 = rawC2c3dF64(x64, 5, 7, 3, sign: FFTW_FORWARD);
        final raw32 = rawC2c3dF32(x32, 5, 7, 3, sign: FFTW_FORWARD);

        final p64 = FftPlan.c2c3d(5, 7, 3);
        final p32 = FftPlanF32.c2c3d(5, 7, 3);
        final Float64List hi64;
        final Float32List hi32;
        try {
          hi64 = p64.executeList(x64);
          hi32 = p32.executeList(x32);
        } finally {
          p64.dispose();
          p32.dispose();
        }

        expectCloseList(hi64, raw64, tol: kParityTolF64);
        expectCloseList(hi32, raw32, tol: kParityTolF32);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(x32),
          ),
        ]);
        expectCloseList(
          hi64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          hi32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F3+F14] zero-copy AlignedBuffer vs TypedData executeList on 2D/3D R2C and preserveInput C2R (4x5, 3x5x7, f64 & f32)',
      () async {
        const shapes = <List<int>>[
          <int>[4, 5],
          <int>[3, 5, 7],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final cCount = r2cComplexCount(shape);

          // f64 comparison.
          final x64 = realSignalF64(n, seed: 7010 + i);
          final r2c64 = FftPlan.r2cNd(shape);
          final c2r64 = FftPlan.c2rNd(shape, preserveInput: true);
          final inR64 = AlignedBuffer.fromList(x64);
          final specBuf64 = AlignedBuffer.complex(cCount);
          final outR64 = AlignedBuffer(n);
          try {
            r2c64.execute(inR64, specBuf64);
            final specList64 = r2c64.executeList(x64);
            expectCloseList(specList64, specBuf64.toList(), tol: kParityTolF64);

            final specSnap64 = specBuf64.toList();
            c2r64.execute(specBuf64, outR64);
            expectBitwiseEqualF64(specBuf64.toList(), specSnap64);

            final reconList64 = c2r64.executeList(specList64);
            expectCloseList(reconList64, outR64.toList(), tol: kParityTolF64);

            actuals.addAll(<List<double>>[specBuf64.toList(), outR64.toList()]);
            tols.addAll(<double>[kTolF64, kTolF64]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(x64),
              ),
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(specSnap64),
              ),
            ]);
          } finally {
            r2c64.dispose();
            c2r64.dispose();
            inR64.dispose();
            specBuf64.dispose();
            outR64.dispose();
          }

          // f32 comparison.
          final x32 = realSignalF32(n, seed: 7020 + i);
          final r2c32 = FftPlanF32.r2cNd(shape);
          final c2r32 = FftPlanF32.c2rNd(shape, preserveInput: true);
          final inR32 = AlignedBufferF32.fromList(x32);
          final specBuf32 = AlignedBufferF32.complex(cCount);
          final outR32 = AlignedBufferF32(n);
          try {
            r2c32.execute(inR32, specBuf32);
            final specList32 = r2c32.executeList(x32);
            expectCloseList(specList32, specBuf32.toList(), tol: kParityTolF32);

            final specSnap32 = specBuf32.toList();
            c2r32.execute(specBuf32, outR32);
            expectBitwiseEqualF32(specBuf32.toList(), specSnap32);

            final reconList32 = c2r32.executeList(specList32);
            expectCloseList(reconList32, outR32.toList(), tol: kParityTolF32);

            actuals.addAll(<List<double>>[specBuf32.toList(), outR32.toList()]);
            tols.addAll(<double>[kTolF32, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(x32),
              ),
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(specSnap32),
              ),
            ]);
          } finally {
            r2c32.dispose();
            c2r32.dispose();
            inR32.dispose();
            specBuf32.dispose();
            outR32.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
          );
        }
      },
    );

    test(
      '[F4+F17] concurrent 6-isolate planning/execution combining explicit dispose() and NativeFinalizer GC reclamation (f64 and f32)',
      () async {
        final results = await Future.wait<bool>(
          List<Future<bool>>.generate(6, (workerId) {
            return Isolate.run<bool>(() {
              final useF64 = workerId.isEven;
              for (var iter = 0; iter < 30; iter++) {
                final n = 13 + (iter % 11);
                final explicitDispose = iter % 3 != 0;
                if (useF64) {
                  final x = complexSignalF64(
                    n,
                    seed: 7030 + workerId * 100 + iter,
                  );
                  final inB = AlignedBuffer.fromList(x);
                  final midB = AlignedBuffer.complex(n);
                  final outB = AlignedBuffer.complex(n);
                  final fwd = FftPlan.c2c1d(n);
                  final bwd = FftPlan.c2c1d(
                    n,
                    direction: FftDirection.backward,
                  );
                  fwd.execute(inB, midB);
                  bwd.execute(midB, outB);
                  final res = outB.toList();
                  for (var k = 0; k < x.length; k++) {
                    if ((res[k] / n - x[k]).abs() > 1e-10) {
                      return false;
                    }
                  }
                  if (explicitDispose) {
                    fwd.dispose();
                    bwd.dispose();
                    inB.dispose();
                    midB.dispose();
                    outB.dispose();
                  }
                } else {
                  final x = complexSignalF32(
                    n,
                    seed: 7030 + workerId * 100 + iter,
                  );
                  final inB = AlignedBufferF32.fromList(x);
                  final midB = AlignedBufferF32.complex(n);
                  final outB = AlignedBufferF32.complex(n);
                  final fwd = FftPlanF32.c2c1d(n);
                  final bwd = FftPlanF32.c2c1d(
                    n,
                    direction: FftDirection.backward,
                  );
                  fwd.execute(inB, midB);
                  bwd.execute(midB, outB);
                  final res = outB.toList();
                  for (var k = 0; k < x.length; k++) {
                    if ((res[k] / n - x[k]).abs() > 1e-4) {
                      return false;
                    }
                  }
                  if (explicitDispose) {
                    fwd.dispose();
                    bwd.dispose();
                    inB.dispose();
                    midB.dispose();
                    outB.dispose();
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
      '[F13+F17] concurrent multi-isolate C2C 1D/2D/3D forward and backward execution on prime shapes via Isolate.run',
      () async {
        const shapes = <List<int>>[
          <int>[17],
          <int>[3, 5],
          <int>[5, 7, 3],
          <int>[127],
        ];
        final workerSpecs = await Future.wait<List<double>>(
          List<Future<List<double>>>.generate(shapes.length, (i) {
            final shape = shapes[i];
            return Isolate.run<List<double>>(() {
              final n = shapeProduct(shape);
              final x = complexSignalF64(n, seed: 7040 + i);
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
                    throw StateError('Prime shape $shape round-trip failed');
                  }
                }
                return toDoubleList(spec);
              } finally {
                fwd.dispose();
                bwd.dispose();
              }
            });
          }),
        );

        final requests = <Map<String, Object?>>[];
        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final x = complexSignalF64(shapeProduct(shape), seed: 7040 + i);
          requests.add(
            OracleRequest.fftC2c(
              dtype: 'f64',
              shape: shape,
              direction: 'forward',
              data: toDoubleList(x),
            ),
          );
        }
        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < shapes.length; i++) {
          expectCloseList(
            workerSpecs[i],
            OracleClient.extractDoubles(batch[i]),
            tol: kTolF64,
          );
        }
      },
    );

    test(
      '[F14+F23] 2D and 3D R2C/C2R Parseval, linearity, and round-trip invariants on padded in-place even and odd buffers',
      () {
        const shapes = <List<int>>[
          <int>[4, 6],
          <int>[4, 5],
          <int>[3, 4, 6],
          <int>[3, 4, 5],
        ];
        const a = 1.6;
        const b = -0.85;

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final x = realSignalF64(n, seed: 7050 + i);
          final y = realSignalF64(n, seed: 7060 + i);
          final comb = linearCombineF64(x, a, y, b);

          final r2c = FftPlan.r2cNd(shape, inPlace: true);
          final c2r = FftPlan.c2rNd(shape, inPlace: true);
          final bx = AlignedBuffer.fromList(packInPlaceR2cF64(x, shape));
          final by = AlignedBuffer.fromList(packInPlaceR2cF64(y, shape));
          final bc = AlignedBuffer.fromList(packInPlaceR2cF64(comb, shape));
          try {
            r2c.execute(bx);
            r2c.execute(by);
            r2c.execute(bc);

            final sx = bx.toList();
            final sy = by.toList();
            final sc = bc.toList();

            // Parseval on half-spectrum.
            expectParsevalR2c(x, sx, shape, tol: kTolF64);
            expectParsevalR2c(comb, sc, shape, tol: kTolF64);

            // Linearity: R2C(a*x + b*y) == a*R2C(x) + b*R2C(y).
            expectCloseList(sc, linearCombineF64(sx, a, sy, b), tol: kTolF64);

            // Round-trip via in-place C2R recovers logical slice.
            c2r.execute(bx);
            final backX = unpackInPlaceC2rF64(bx.toList(), shape);
            expectAbsCloseList(scaleListF64(backX, 1.0 / n), x, tol: kTolF64);
          } finally {
            r2c.dispose();
            c2r.dispose();
            bx.dispose();
            by.dispose();
            bc.dispose();
          }
        }
      },
    );

    test(
      '[F15+F18] reusable FftPlan.r2r2d and one-shot r2rNd across all 8 DCT/DST kinds with repeated execution and round-trip (f64 and f32)',
      () {
        const rows = 5;
        const cols = 6;
        const shape = <int>[rows, cols];

        for (var i = 0; i < kAllDctDstKinds.length; i++) {
          final kind = kAllDctDstKinds[i];
          final inv = inverseR2rKind(kind);
          final scale = r2rRoundTripScale(shape, <R2rKind>[kind, kind]);

          final fwd64 = FftPlan.r2r2d(rows, cols, kind, kind);
          final bwd64 = FftPlan.r2r2d(rows, cols, inv, inv);
          final fwd32 = FftPlanF32.r2r2d(rows, cols, kind, kind);
          final bwd32 = FftPlanF32.r2r2d(rows, cols, inv, inv);
          try {
            // Execute twice on different inputs to confirm reuse stability.
            for (var rep = 0; rep < 2; rep++) {
              final x64 = realSignalF64(rows * cols, seed: 7070 + i * 10 + rep);
              final yPlan64 = fwd64.executeList(x64);
              final yOneShot64 = r2rNd(x64, shape, <R2rKind>[kind, kind]);
              expectCloseList(yPlan64, yOneShot64, tol: kParityTolF64);
              expectAbsCloseList(
                scaleListF64(bwd64.executeList(yPlan64), 1.0 / scale),
                x64,
                tol: kTolF64,
              );

              final x32 = realSignalF32(rows * cols, seed: 7170 + i * 10 + rep);
              final yPlan32 = fwd32.executeList(x32);
              final yOneShot32 = r2rNdF32(x32, shape, <R2rKind>[kind, kind]);
              expectCloseList(yPlan32, yOneShot32, tol: kParityTolF32);
              expectAbsCloseList(
                scaleListF32(bwd32.executeList(yPlan32), 1.0 / scale),
                x32,
                tol: kTolF32,
              );
            }
          } finally {
            fwd64.dispose();
            bwd64.dispose();
            fwd32.dispose();
            bwd32.dispose();
          }
        }
      },
    );

    test(
      '[F16+F17] concurrent multi-isolate batched manyC2c, manyR2c, manyC2r, and manyR2r planning and execution with non-unit strides',
      () async {
        final results = await Future.wait<List<double>>(<Future<List<double>>>[
          // Worker 0: strided manyC2c.
          Isolate.run<List<double>>(() {
            final inBuf = packManyComplexF64(
              complexSignalF64(3 * 7, seed: 7201),
              const <int>[7],
              3,
              stride: 2,
              dist: 16,
              bufferComplexLength: 48,
            );
            final p = FftPlan.manyC2c(
              const <int>[7],
              3,
              istride: 2,
              idist: 16,
              ostride: 1,
              odist: 7,
            );
            final ib = AlignedBuffer.fromList(inBuf);
            final ob = AlignedBuffer.complex(21);
            try {
              p.execute(ib, ob);
              return toDoubleList(ob.toList());
            } finally {
              p.dispose();
              ib.dispose();
              ob.dispose();
            }
          }),
          // Worker 1: channel-interleaved manyR2c.
          Isolate.run<List<double>>(() {
            final x = realSignalF64(4 * 11, seed: 7202);
            final p = FftPlan.manyR2c(
              const <int>[11],
              4,
              istride: 4,
              idist: 1,
              ostride: 1,
              odist: 6,
            );
            try {
              return toDoubleList(p.executeList(x));
            } finally {
              p.dispose();
            }
          }),
          // Worker 2: manyR2c -> manyC2r round-trip.
          Isolate.run<List<double>>(() {
            final x = realSignalF64(3 * 12, seed: 7203);
            final r2c = FftPlan.manyR2c(
              const <int>[12],
              3,
              idist: 12,
              odist: 7,
            );
            final c2r = FftPlan.manyC2r(
              const <int>[12],
              3,
              idist: 7,
              odist: 12,
            );
            try {
              final spec = r2c.executeList(x);
              return toDoubleList(c2r.executeList(spec));
            } finally {
              r2c.dispose();
              c2r.dispose();
            }
          }),
          // Worker 3: strided manyR2r.
          Isolate.run<List<double>>(() {
            final inBuf = packManyRealF64(
              realSignalF64(3 * 8, seed: 7204),
              const <int>[8],
              3,
              stride: 2,
              dist: 16,
              bufferLength: 48,
            );
            final p = FftPlan.manyR2r(
              const <int>[8],
              3,
              const <R2rKind>[R2rKind.dct2],
              istride: 2,
              idist: 16,
              ostride: 1,
              odist: 8,
            );
            final ib = AlignedBuffer.fromList(inBuf);
            final ob = AlignedBuffer(24);
            try {
              p.execute(ib, ob);
              return toDoubleList(ob.toList());
            } finally {
              p.dispose();
              ib.dispose();
              ob.dispose();
            }
          }),
        ]);

        final inC = packManyComplexF64(
          complexSignalF64(3 * 7, seed: 7201),
          const <int>[7],
          3,
          stride: 2,
          dist: 16,
          bufferComplexLength: 48,
        );
        final inInter = realSignalF64(4 * 11, seed: 7202);
        final inC2rSrc = realSignalF64(3 * 12, seed: 7203);
        final inR2r = packManyRealF64(
          realSignalF64(3 * 8, seed: 7204),
          const <int>[8],
          3,
          stride: 2,
          dist: 16,
          bufferLength: 48,
        );

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: const <int>[7],
            howmany: 3,
            direction: 'forward',
            data: toDoubleList(inC),
            istride: 2,
            idist: 16,
            ostride: 1,
            odist: 7,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[11],
            howmany: 4,
            data: toDoubleList(inInter),
            istride: 4,
            idist: 1,
            ostride: 1,
            odist: 6,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: const <int>[8],
            kinds: const <String>['dct2'],
            howmany: 3,
            data: toDoubleList(inR2r),
            istride: 2,
            idist: 16,
            ostride: 1,
            odist: 8,
          ),
        ]);

        expectCloseList(
          results[0],
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          results[1],
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectAbsCloseList(
          scaleListF64(results[2], 1.0 / 12.0),
          inC2rSrc,
          tol: kTolF64,
        );
        expectCloseList(
          results[3],
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F18+F22] high-level FftPlan/FftPlanF32 and all one-shot TypedData helpers differential batch-check against oracle.py',
      () async {
        final c1d64 = complexSignalF64(13, seed: 7301);
        final r1d64 = realSignalF64(13, seed: 7302);
        final c2d64 = complexSignalF64(15, seed: 7303);
        final r2d64 = realSignalF64(15, seed: 7304);

        final c1d32 = complexSignalF32(13, seed: 7305);
        final r1d32 = realSignalF32(13, seed: 7306);
        final c2d32 = complexSignalF32(15, seed: 7307);
        final r2d32 = realSignalF32(15, seed: 7308);

        final oFft64 = fft1d(c1d64);
        final oIfft64 = ifft1d(oFft64);
        final oRfft64 = rfft1d(r1d64);
        final oIrfft64 = irfft1d(oRfft64, 13);
        final oDct64 = dct1d(r1d64, kind: R2rKind.dct2);
        final oDst64 = dst1d(r1d64, kind: R2rKind.dst1);
        final oFftNd64 = fftNd(c2d64, const <int>[3, 5]);
        final oIfftNd64 = ifftNd(oFftNd64, const <int>[3, 5]);
        final oRfftNd64 = rfftNd(r2d64, const <int>[3, 5]);
        final oIrfftNd64 = irfftNd(oRfftNd64, const <int>[3, 5]);
        final oR2rNd64 = r2rNd(
          r2d64,
          const <int>[3, 5],
          const <R2rKind>[R2rKind.dct2, R2rKind.dst2],
        );

        final oFft32 = fft1dF32(c1d32);
        final oIfft32 = ifft1dF32(oFft32);
        final oRfft32 = rfft1dF32(r1d32);
        final oIrfft32 = irfft1dF32(oRfft32, 13);
        final oDct32 = dct1dF32(r1d32, kind: R2rKind.dct2);
        final oDst32 = dst1dF32(r1d32, kind: R2rKind.dst1);
        final oFftNd32 = fftNdF32(c2d32, const <int>[3, 5]);
        final oIfftNd32 = ifftNdF32(oFftNd32, const <int>[3, 5]);
        final oRfftNd32 = rfftNdF32(r2d32, const <int>[3, 5]);
        final oIrfftNd32 = irfftNdF32(oRfftNd32, const <int>[3, 5]);
        final oR2rNd32 = r2rNdF32(
          r2d32,
          const <int>[3, 5],
          const <R2rKind>[R2rKind.dct2, R2rKind.dst2],
        );

        final actuals = <List<double>>[
          oFft64,
          oIfft64,
          oRfft64,
          oIrfft64,
          oDct64,
          oDst64,
          oFftNd64,
          oIfftNd64,
          oRfftNd64,
          oIrfftNd64,
          oR2rNd64,
          oFft32,
          oIfft32,
          oRfft32,
          oIrfft32,
          oDct32,
          oDst32,
          oFftNd32,
          oIfftNd32,
          oRfftNd32,
          oIrfftNd32,
          oR2rNd32,
        ];
        final tols = <double>[
          ...List<double>.filled(11, kTolF64),
          ...List<double>.filled(11, kTolF32),
        ];

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[13],
            direction: 'forward',
            data: toDoubleList(c1d64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[13],
            direction: 'backward',
            data: toDoubleList(oFft64),
          ),
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: const <int>[13],
            data: toDoubleList(r1d64),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: const <int>[13],
            data: toDoubleList(oRfft64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[13],
            kinds: const <String>['dct2'],
            data: toDoubleList(r1d64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[13],
            kinds: const <String>['dst1'],
            data: toDoubleList(r1d64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[3, 5],
            direction: 'forward',
            data: toDoubleList(c2d64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[3, 5],
            direction: 'backward',
            data: toDoubleList(oFftNd64),
          ),
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: const <int>[3, 5],
            data: toDoubleList(r2d64),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: const <int>[3, 5],
            data: toDoubleList(oRfftNd64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[3, 5],
            kinds: const <String>['dct2', 'dst2'],
            data: toDoubleList(r2d64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[13],
            direction: 'forward',
            data: toDoubleList(c1d32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[13],
            direction: 'backward',
            data: toDoubleList(oFft32),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: const <int>[13],
            data: toDoubleList(r1d32),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: const <int>[13],
            data: toDoubleList(oRfft32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[13],
            kinds: const <String>['dct2'],
            data: toDoubleList(r1d32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[13],
            kinds: const <String>['dst1'],
            data: toDoubleList(r1d32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[3, 5],
            direction: 'forward',
            data: toDoubleList(c2d32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[3, 5],
            direction: 'backward',
            data: toDoubleList(oFftNd32),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: const <int>[3, 5],
            data: toDoubleList(r2d32),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: const <int>[3, 5],
            data: toDoubleList(oRfftNd32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[3, 5],
            kinds: const <String>['dct2', 'dst2'],
            data: toDoubleList(r2d32),
          ),
        ]);

        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'One-shot helper case $i',
          );
        }
      },
    );

    test(
      '[F2+F15] raw ffi.dart fftw_plan_r2r_2d and fftwf_plan_r2r_2d match high-level FftPlan.r2r2d across DCT-I..IV and DST-I..IV',
      () {
        const rows = 5;
        const cols = 6;
        final x64 = realSignalF64(rows * cols, seed: 7401);
        final x32 = realSignalF32(rows * cols, seed: 7402);

        for (final kind in kAllDctDstKinds) {
          final rawConst = r2rKindToRawConstant(kind);
          final raw64 = rawR2r2dF64(x64, rows, cols, rawConst, rawConst);
          final raw32 = rawR2r2dF32(x32, rows, cols, rawConst, rawConst);

          final p64 = FftPlan.r2r2d(rows, cols, kind, kind);
          final p32 = FftPlanF32.r2r2d(rows, cols, kind, kind);
          try {
            expectCloseList(p64.executeList(x64), raw64, tol: kParityTolF64);
            expectCloseList(p32.executeList(x32), raw32, tol: kParityTolF32);
          } finally {
            p64.dispose();
            p32.dispose();
          }
        }
      },
    );

    test(
      '[F3+F16] zero-copy AlignedBuffer vs TypedData executeList for batched padded in-place manyR2c/manyC2r and strided manyC2c',
      () async {
        // 1. Batched padded in-place 2D manyR2c/manyC2r: shape=[4,5], howmany=2.
        const shape = <int>[4, 5];
        const howmany = 2;
        final logical = realSignalF64(20 * howmany, seed: 7501);
        final packed = packManyRealF64(
          logical,
          shape,
          howmany,
          dist: 24,
          embed: const <int>[4, 6],
          bufferLength: howmany * 24,
        );
        final r2c = FftPlan.manyR2c(
          shape,
          howmany,
          inembed: const <int>[4, 6],
          onembed: const <int>[4, 3],
          idist: 24,
          odist: 12,
          inPlace: true,
        );
        final c2r = FftPlan.manyC2r(
          shape,
          howmany,
          inembed: const <int>[4, 3],
          onembed: const <int>[4, 6],
          idist: 12,
          odist: 24,
          inPlace: true,
        );
        final buf = AlignedBuffer.fromList(packed);
        final Float64List specZeroCopy;
        final Float64List specList;
        try {
          r2c.execute(buf);
          specZeroCopy = buf.toList();
          specList = r2c.executeList(Float64List.fromList(packed));
          expectCloseList(specList, specZeroCopy, tol: kParityTolF64);

          c2r.execute(buf);
          final activeReal = manyActiveIndices(
            shape,
            howmany,
            dist: 24,
            embed: const <int>[4, 6],
          );
          expectAbsCloseList(
            scaleListF64(extractManyReal(buf.toList(), activeReal), 1.0 / 20.0),
            logical,
            tol: kTolF64,
          );
        } finally {
          r2c.dispose();
          c2r.dispose();
          buf.dispose();
        }

        // 2. Strided manyC2c zero-copy vs executeList parity.
        final cPacked = packManyComplexF64(
          complexSignalF64(3 * 6, seed: 7502),
          const <int>[6],
          3,
          stride: 2,
          dist: 14,
          bufferComplexLength: 42,
        );
        final mc = FftPlan.manyC2c(
          const <int>[6],
          3,
          istride: 2,
          idist: 14,
          ostride: 1,
          odist: 6,
        );
        final cIn = AlignedBuffer.fromList(cPacked);
        final cOut = AlignedBuffer.complex(18);
        final Float64List cZeroCopy;
        final Float64List cList;
        try {
          mc.execute(cIn, cOut);
          cZeroCopy = cOut.toList();
          cList = mc.executeList(cPacked);
        } finally {
          mc.dispose();
          cIn.dispose();
          cOut.dispose();
        }
        expectCloseList(cList, cZeroCopy, tol: kParityTolF64);

        final expected = await oracle.fftManyC2c(
          dtype: 'f64',
          shape: const <int>[6],
          howmany: 3,
          direction: 'forward',
          data: toDoubleList(cPacked),
          istride: 2,
          idist: 14,
          ostride: 1,
          odist: 6,
        );
        expectCloseList(cZeroCopy, expected, tol: kTolF64);
      },
    );

    test(
      '[F13+F23] C2C 1D prime (N=127) and 2D (5x7) circular shift theorem, Parseval, linearity, and round-trip combined verification',
      () {
        const a = 1.4;
        const b = -2.1;

        // 1D prime N=127.
        const n1 = 127;
        final x1 = complexSignalF64(n1, seed: 7601);
        final y1 = complexSignalF64(n1, seed: 7602);
        final f1 = FftPlan.c2c1d(n1);
        final b1 = FftPlan.c2c1d(n1, direction: FftDirection.backward);
        try {
          final fx1 = f1.executeList(x1);
          final fy1 = f1.executeList(y1);
          expectParsevalC2c(x1, fx1, tol: kTolF64);
          expectCloseList(
            f1.executeList(linearCombineF64(x1, a, y1, b)),
            linearCombineF64(fx1, a, fy1, b),
            tol: kTolF64,
          );
          final shifted1 = f1.executeList(circularShiftComplex1dF64(x1, 41));
          expectCloseList(
            shifted1,
            applyCircularShiftPhase1d(fx1, n1, 41),
            tol: kTolF64,
          );
          expectAbsCloseList(
            scaleListF64(b1.executeList(fx1), 1.0 / n1),
            x1,
            tol: kTolF64,
          );
        } finally {
          f1.dispose();
          b1.dispose();
        }

        // 2D odd 5x7.
        const rows = 5;
        const cols = 7;
        final x2 = complexSignalF64(rows * cols, seed: 7603);
        final y2 = complexSignalF64(rows * cols, seed: 7604);
        final f2 = FftPlan.c2c2d(rows, cols);
        final b2 = FftPlan.c2c2d(rows, cols, direction: FftDirection.backward);
        try {
          final fx2 = f2.executeList(x2);
          final fy2 = f2.executeList(y2);
          expectParsevalC2c(x2, fx2, tol: kTolF64);
          expectCloseList(
            f2.executeList(linearCombineF64(x2, a, y2, b)),
            linearCombineF64(fx2, a, fy2, b),
            tol: kTolF64,
          );
          final shifted2 = f2.executeList(
            circularShiftComplex2dF64(x2, rows, cols, 2, 5),
          );
          expectCloseList(
            shifted2,
            applyCircularShiftPhase2d(fx2, rows, cols, 2, 5),
            tol: kTolF64,
          );
          expectAbsCloseList(
            scaleListF64(b2.executeList(fx2), 1.0 / (rows * cols)),
            x2,
            tol: kTolF64,
          );
        } finally {
          f2.dispose();
          b2.dispose();
        }
      },
    );

    test(
      '[F4+F18] high-level FftPlan and AlignedBuffer lifecycle error boundaries (disposed isolation, double-dispose, and live plan recovery)',
      () {
        final livePlan = FftPlan.r2c1d(16);
        final deadPlan = FftPlan.r2c1d(16);
        final liveIn = AlignedBuffer.fromList(realSignalF64(16, seed: 7701));
        final liveOut = AlignedBuffer.complex(9);
        final deadBuf = AlignedBuffer(16);
        try {
          deadPlan.dispose();
          deadPlan.dispose();
          deadBuf.dispose();
          deadBuf.dispose();

          expect(deadPlan.isDisposed, isTrue);
          expect(deadBuf.isDisposed, isTrue);
          expect(livePlan.isDisposed, isFalse);

          // Errors on dead plan / dead buffer / mismatched length must not
          // impair subsequent valid executions on livePlan.
          expect(() => deadPlan.execute(liveIn, liveOut), throwsStateError);
          expect(() => livePlan.execute(deadBuf, liveOut), throwsStateError);
          expect(
            () => livePlan.executeList(Float64List(15)),
            throwsA(anyOf(isA<ArgumentError>(), isA<RangeError>())),
          );

          livePlan.execute(liveIn, liveOut);
          expectParsevalR2c(liveIn.toList(), liveOut.toList(), const <int>[
            16,
          ], tol: kTolF64);
        } finally {
          livePlan.dispose();
          liveIn.dispose();
          liveOut.dispose();
        }
      },
    );
  });
}
