@Tags(['tier1'])
library;

import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 1 — F22 SciPy Differential Verification', () {
    test(
      '[F22] batched differential verification of f64 C2C, R2C, C2R across 1D, 2D, 3D within 1e-10',
      () async {
        const shapes = <List<int>>[
          <int>[16],
          <int>[5, 6],
          <int>[3, 4, 5],
        ];
        final actuals = <List<double>>[];
        final requests = <Map<String, Object?>>[];

        for (var s = 0; s < shapes.length; s++) {
          final shape = shapes[s];
          final n = shapeProduct(shape);
          final cIn = complexSignalF64(n, seed: 2200 + s * 10);
          final rIn = realSignalF64(n, seed: 2201 + s * 10);

          final cPlan = FftPlan.c2cNd(shape);
          final r2cPlan = FftPlan.r2cNd(shape);
          final c2rPlan = FftPlan.c2rNd(shape, preserveInput: true);
          try {
            final cOut = cPlan.executeList(cIn);
            final r2cOut = r2cPlan.executeList(rIn);
            final c2rOut = c2rPlan.executeList(r2cOut);

            actuals.addAll(<List<double>>[cOut, r2cOut, c2rOut]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: shape,
                direction: 'forward',
                data: toDoubleList(cIn),
              ),
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(rIn),
              ),
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(r2cOut),
              ),
            ]);
          } finally {
            cPlan.dispose();
            r2cPlan.dispose();
            c2rPlan.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: kTolF64,
            reason: 'f64 differential case $i',
          );
        }
      },
    );

    test(
      '[F22] batched differential verification of f32 C2C, R2C, C2R across 1D, 2D, 3D within 1e-4',
      () async {
        const shapes = <List<int>>[
          <int>[16],
          <int>[5, 6],
          <int>[3, 4, 5],
        ];
        final actuals = <List<double>>[];
        final requests = <Map<String, Object?>>[];

        for (var s = 0; s < shapes.length; s++) {
          final shape = shapes[s];
          final n = shapeProduct(shape);
          final cIn = complexSignalF32(n, seed: 2230 + s * 10);
          final rIn = realSignalF32(n, seed: 2231 + s * 10);

          final cPlan = FftPlanF32.c2cNd(shape);
          final r2cPlan = FftPlanF32.r2cNd(shape);
          final c2rPlan = FftPlanF32.c2rNd(shape, preserveInput: true);
          try {
            final cOut = cPlan.executeList(cIn);
            final r2cOut = r2cPlan.executeList(rIn);
            final c2rOut = c2rPlan.executeList(r2cOut);

            actuals.addAll(<List<double>>[cOut, r2cOut, c2rOut]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: shape,
                direction: 'forward',
                data: toDoubleList(cIn),
              ),
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(rIn),
              ),
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(r2cOut),
              ),
            ]);
          } finally {
            cPlan.dispose();
            r2cPlan.dispose();
            c2rPlan.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: kTolF32,
            reason: 'f32 differential case $i',
          );
        }
      },
    );

    test(
      '[F22] differential verification of all 8 f64 R2R kinds vs scipy.fft norm=None within 1e-10',
      () async {
        final x = realSignalF64(10, seed: 2250);
        final actuals = <Float64List>[];
        final requests = <Map<String, Object?>>[];

        for (final kind in kAllDctDstKinds) {
          final plan = FftPlan.r2r1d(10, kind);
          try {
            actuals.add(plan.executeList(x));
          } finally {
            plan.dispose();
          }
          requests.add(
            OracleRequest.fftR2r(
              dtype: 'f64',
              shape: const <int>[10],
              kinds: <String>[r2rKindToOracleName(kind)],
              data: toDoubleList(x),
            ),
          );
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < kAllDctDstKinds.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: kTolF64,
            reason: 'f64 R2R ${kAllDctDstKinds[i]}',
          );
        }
      },
    );

    test(
      '[F22] differential verification of all 8 f32 R2R kinds vs scipy.fft norm=None within 1e-4',
      () async {
        final x = realSignalF32(10, seed: 2251);
        final actuals = <Float32List>[];
        final requests = <Map<String, Object?>>[];

        for (final kind in kAllDctDstKinds) {
          final plan = FftPlanF32.r2r1d(10, kind);
          try {
            actuals.add(plan.executeList(x));
          } finally {
            plan.dispose();
          }
          requests.add(
            OracleRequest.fftR2r(
              dtype: 'f32',
              shape: const <int>[10],
              kinds: <String>[r2rKindToOracleName(kind)],
              data: toDoubleList(x),
            ),
          );
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < kAllDctDstKinds.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: kTolF32,
            reason: 'f32 R2R ${kAllDctDstKinds[i]}',
          );
        }
      },
    );

    test(
      '[F22] differential verification of f64 and f32 batched many transforms against oracle.py',
      () async {
        final c64 = complexSignalF64(4 * 12, seed: 2260);
        final r64 = realSignalF64(4 * 12, seed: 2261);
        final c32 = complexSignalF32(4 * 12, seed: 2262);
        final r32 = realSignalF32(4 * 12, seed: 2263);

        final pC64 = FftPlan.manyC2c(const <int>[12], 4, idist: 12, odist: 12);
        final pR64 = FftPlan.manyR2c(const <int>[12], 4, idist: 12, odist: 7);
        final pR2r64 = FftPlan.manyR2r(
          const <int>[12],
          4,
          const <R2rKind>[R2rKind.dct2],
          idist: 12,
          odist: 12,
        );
        final pC32 = FftPlanF32.manyC2c(
          const <int>[12],
          4,
          idist: 12,
          odist: 12,
        );
        final pR32 = FftPlanF32.manyR2c(
          const <int>[12],
          4,
          idist: 12,
          odist: 7,
        );
        final pR2r32 = FftPlanF32.manyR2r(
          const <int>[12],
          4,
          const <R2rKind>[R2rKind.dst1],
          idist: 12,
          odist: 12,
        );

        final Float64List outC64;
        final Float64List outR64;
        final Float64List outR2r64;
        final Float32List outC32;
        final Float32List outR32;
        final Float32List outR2r32;
        try {
          outC64 = pC64.executeList(c64);
          outR64 = pR64.executeList(r64);
          outR2r64 = pR2r64.executeList(r64);
          outC32 = pC32.executeList(c32);
          outR32 = pR32.executeList(r32);
          outR2r32 = pR2r32.executeList(r32);
        } finally {
          pC64.dispose();
          pR64.dispose();
          pR2r64.dispose();
          pC32.dispose();
          pR32.dispose();
          pR2r32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: const <int>[12],
            howmany: 4,
            direction: 'forward',
            data: toDoubleList(c64),
            idist: 12,
            odist: 12,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[12],
            howmany: 4,
            data: toDoubleList(r64),
            idist: 12,
            odist: 7,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dct2'],
            howmany: 4,
            data: toDoubleList(r64),
            idist: 12,
            odist: 12,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: const <int>[12],
            howmany: 4,
            direction: 'forward',
            data: toDoubleList(c32),
            idist: 12,
            odist: 12,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f32',
            shape: const <int>[12],
            howmany: 4,
            data: toDoubleList(r32),
            idist: 12,
            odist: 7,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f32',
            shape: const <int>[12],
            kinds: const <String>['dst1'],
            howmany: 4,
            data: toDoubleList(r32),
            idist: 12,
            odist: 12,
          ),
        ]);

        expectCloseList(
          outC64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outR64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          outR2r64,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          outC32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
        expectCloseList(
          outR32,
          OracleClient.extractDoubles(batch[4]),
          tol: kTolF32,
        );
        expectCloseList(
          outR2r32,
          OracleClient.extractDoubles(batch[5]),
          tol: kTolF32,
        );
      },
    );
  });

  group('Tier 1 — F23 Signal Invariants', () {
    test(
      '[F23] Parseval theorem holds for 1D, 2D, and 3D C2C (f64 and f32)',
      () {
        const shapes = <List<int>>[
          <int>[16],
          <int>[5, 7],
          <int>[3, 4, 5],
        ];
        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final x64 = complexSignalF64(n, seed: 2300 + i);
          final x32 = complexSignalF32(n, seed: 2310 + i);

          final p64 = FftPlan.c2cNd(shape);
          final p32 = FftPlanF32.c2cNd(shape);
          try {
            expectParsevalC2c(
              x64,
              p64.executeList(x64),
              tol: kTolF64,
              reason: 'f64 C2C Parseval $shape',
            );
            expectParsevalC2c(
              x32,
              p32.executeList(x32),
              tol: kTolF32,
              reason: 'f32 C2C Parseval $shape',
            );
          } finally {
            p64.dispose();
            p32.dispose();
          }
        }
      },
    );

    test(
      '[F23] Parseval theorem holds for 1D, 2D, and 3D R2C half-spectrum (even and odd n_last, f64 and f32)',
      () {
        const shapes = <List<int>>[
          <int>[16],
          <int>[17],
          <int>[6, 8],
          <int>[5, 7],
          <int>[3, 4, 6],
          <int>[3, 4, 5],
        ];
        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final x64 = realSignalF64(n, seed: 2320 + i);
          final x32 = realSignalF32(n, seed: 2330 + i);

          final p64 = FftPlan.r2cNd(shape);
          final p32 = FftPlanF32.r2cNd(shape);
          try {
            expectParsevalR2c(
              x64,
              p64.executeList(x64),
              shape,
              tol: kTolF64,
              reason: 'f64 R2C Parseval $shape',
            );
            expectParsevalR2c(
              x32,
              p32.executeList(x32),
              shape,
              tol: kTolF32,
              reason: 'f32 R2C Parseval $shape',
            );
          } finally {
            p64.dispose();
            p32.dispose();
          }
        }
      },
    );

    test(
      '[F23] round-trip IFFT(FFT(x))/N == x and C2R(R2C(x))/N == x across 1D, 2D, 3D (f64 and f32)',
      () {
        const shapes = <List<int>>[
          <int>[16],
          <int>[6, 7],
          <int>[3, 4, 5],
        ];
        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);

          final c64 = complexSignalF64(n, seed: 2340 + i);
          final r64 = realSignalF64(n, seed: 2345 + i);
          final c32 = complexSignalF32(n, seed: 2350 + i);
          final r32 = realSignalF32(n, seed: 2355 + i);

          final fwdC64 = FftPlan.c2cNd(shape);
          final bwdC64 = FftPlan.c2cNd(shape, direction: FftDirection.backward);
          final r2c64 = FftPlan.r2cNd(shape);
          final c2r64 = FftPlan.c2rNd(shape, preserveInput: true);

          final fwdC32 = FftPlanF32.c2cNd(shape);
          final bwdC32 = FftPlanF32.c2cNd(
            shape,
            direction: FftDirection.backward,
          );
          final r2c32 = FftPlanF32.r2cNd(shape);
          final c2r32 = FftPlanF32.c2rNd(shape, preserveInput: true);

          try {
            final cBack64 = scaleListF64(
              bwdC64.executeList(fwdC64.executeList(c64)),
              1.0 / n,
            );
            final rBack64 = scaleListF64(
              c2r64.executeList(r2c64.executeList(r64)),
              1.0 / n,
            );
            expectAbsCloseList(cBack64, c64, tol: kTolF64);
            expectAbsCloseList(rBack64, r64, tol: kTolF64);

            final cBack32 = scaleListF32(
              bwdC32.executeList(fwdC32.executeList(c32)),
              1.0 / n,
            );
            final rBack32 = scaleListF32(
              c2r32.executeList(r2c32.executeList(r32)),
              1.0 / n,
            );
            expectAbsCloseList(cBack32, c32, tol: kTolF32);
            expectAbsCloseList(rBack32, r32, tol: kTolF32);
          } finally {
            fwdC64.dispose();
            bwdC64.dispose();
            r2c64.dispose();
            c2r64.dispose();
            fwdC32.dispose();
            bwdC32.dispose();
            r2c32.dispose();
            c2r32.dispose();
          }
        }
      },
    );

    test(
      '[F23] linearity T(a*x + b*y) == a*T(x) + b*T(y) holds for C2C, R2C, and DCT/DST (f64 and f32)',
      () {
        const a = 2.35;
        const b = -1.75;
        const n = 16;

        final cx64 = complexSignalF64(n, seed: 2360);
        final cy64 = complexSignalF64(n, seed: 2361);
        final rx64 = realSignalF64(n, seed: 2362);
        final ry64 = realSignalF64(n, seed: 2363);

        final cx32 = complexSignalF32(n, seed: 2364);
        final cy32 = complexSignalF32(n, seed: 2365);
        final rx32 = realSignalF32(n, seed: 2366);
        final ry32 = realSignalF32(n, seed: 2367);

        final c64 = FftPlan.c2c1d(n);
        final r64 = FftPlan.r2c1d(n);
        final d64 = FftPlan.r2r1d(n, R2rKind.dct2);
        final s64 = FftPlan.r2r1d(n, R2rKind.dst1);

        final c32 = FftPlanF32.c2c1d(n);
        final r32 = FftPlanF32.r2c1d(n);
        final d32 = FftPlanF32.r2r1d(n, R2rKind.dct2);
        final s32 = FftPlanF32.r2r1d(n, R2rKind.dst1);

        try {
          expectCloseList(
            c64.executeList(linearCombineF64(cx64, a, cy64, b)),
            linearCombineF64(
              c64.executeList(cx64),
              a,
              c64.executeList(cy64),
              b,
            ),
            tol: kTolF64,
          );
          expectCloseList(
            r64.executeList(linearCombineF64(rx64, a, ry64, b)),
            linearCombineF64(
              r64.executeList(rx64),
              a,
              r64.executeList(ry64),
              b,
            ),
            tol: kTolF64,
          );
          expectCloseList(
            d64.executeList(linearCombineF64(rx64, a, ry64, b)),
            linearCombineF64(
              d64.executeList(rx64),
              a,
              d64.executeList(ry64),
              b,
            ),
            tol: kTolF64,
          );
          expectCloseList(
            s64.executeList(linearCombineF64(rx64, a, ry64, b)),
            linearCombineF64(
              s64.executeList(rx64),
              a,
              s64.executeList(ry64),
              b,
            ),
            tol: kTolF64,
          );

          expectCloseList(
            c32.executeList(linearCombineF32(cx32, a, cy32, b)),
            linearCombineF32(
              c32.executeList(cx32),
              a,
              c32.executeList(cy32),
              b,
            ),
            tol: kTolF32,
          );
          expectCloseList(
            r32.executeList(linearCombineF32(rx32, a, ry32, b)),
            linearCombineF32(
              r32.executeList(rx32),
              a,
              r32.executeList(ry32),
              b,
            ),
            tol: kTolF32,
          );
          expectCloseList(
            d32.executeList(linearCombineF32(rx32, a, ry32, b)),
            linearCombineF32(
              d32.executeList(rx32),
              a,
              d32.executeList(ry32),
              b,
            ),
            tol: kTolF32,
          );
          expectCloseList(
            s32.executeList(linearCombineF32(rx32, a, ry32, b)),
            linearCombineF32(
              s32.executeList(rx32),
              a,
              s32.executeList(ry32),
              b,
            ),
            tol: kTolF32,
          );
        } finally {
          c64.dispose();
          r64.dispose();
          d64.dispose();
          s64.dispose();
          c32.dispose();
          r32.dispose();
          d32.dispose();
          s32.dispose();
        }
      },
    );

    test(
      '[F23] circular shift invariance Y[m] == exp(-2*pi*i*m*k/N)*X[m] and magnitude invariance (1D and 2D, f64 and f32)',
      () {
        // 1D circular right shift on prime N = 17 by k = 5.
        const n1 = 17;
        const shift1 = 5;
        final x1f64 = complexSignalF64(n1, seed: 2370);
        final y1f64 = circularShiftComplex1dF64(x1f64, shift1);
        final x1f32 = complexSignalF32(n1, seed: 2371);
        final y1f32 = circularShiftComplex1dF32(x1f32, shift1);

        final p1f64 = FftPlan.c2c1d(n1);
        final p1f32 = FftPlanF32.c2c1d(n1);
        try {
          final fx64 = p1f64.executeList(x1f64);
          final fy64 = p1f64.executeList(y1f64);
          expectCloseList(
            fy64,
            applyCircularShiftPhase1d(fx64, n1, shift1),
            tol: kTolF64,
          );
          expectCloseList(
            complexMagnitudes(fy64),
            complexMagnitudes(fx64),
            tol: kTolF64,
          );

          final fx32 = p1f32.executeList(x1f32);
          final fy32 = p1f32.executeList(y1f32);
          expectCloseList(
            fy32,
            applyCircularShiftPhase1d(fx32, n1, shift1),
            tol: kTolF32,
          );
          expectCloseList(
            complexMagnitudes(fy32),
            complexMagnitudes(fx32),
            tol: kTolF32,
          );
        } finally {
          p1f64.dispose();
          p1f32.dispose();
        }

        // 2D circular shift on 6x8 by (2, 3).
        const rows = 6;
        const cols = 8;
        final x2f64 = complexSignalF64(rows * cols, seed: 2372);
        final y2f64 = circularShiftComplex2dF64(x2f64, rows, cols, 2, 3);
        final x2f32 = complexSignalF32(rows * cols, seed: 2373);
        final y2f32 = circularShiftComplex2dF32(x2f32, rows, cols, 2, 3);

        final p2f64 = FftPlan.c2c2d(rows, cols);
        final p2f32 = FftPlanF32.c2c2d(rows, cols);
        try {
          final fx64 = p2f64.executeList(x2f64);
          final fy64 = p2f64.executeList(y2f64);
          expectCloseList(
            fy64,
            applyCircularShiftPhase2d(fx64, rows, cols, 2, 3),
            tol: kTolF64,
          );
          expectCloseList(
            complexMagnitudes(fy64),
            complexMagnitudes(fx64),
            tol: kTolF64,
          );

          final fx32 = p2f32.executeList(x2f32);
          final fy32 = p2f32.executeList(y2f32);
          expectCloseList(
            fy32,
            applyCircularShiftPhase2d(fx32, rows, cols, 2, 3),
            tol: kTolF32,
          );
          expectCloseList(
            complexMagnitudes(fy32),
            complexMagnitudes(fx32),
            tol: kTolF32,
          );
        } finally {
          p2f64.dispose();
          p2f32.dispose();
        }
      },
    );
  });
}
