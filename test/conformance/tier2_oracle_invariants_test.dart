@Tags(['tier2'])
library;

import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/raw_ffi_helpers.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 2 — F22 Differential Precision & Corner-Case Verification', () {
    test(
      '[F22] differential verification of prime N=17, 127 and 4D 3x5x2x7 in f64 (<=1e-10) and f32 (<=1e-4)',
      () async {
        const shapes = <List<int>>[
          <int>[17],
          <int>[127],
          <int>[3, 5, 2, 7],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final c64 = complexSignalF64(n, seed: 6200 + i);
          final r64 = realSignalF64(n, seed: 6210 + i);
          final c32 = complexSignalF32(n, seed: 6220 + i);
          final r32 = realSignalF32(n, seed: 6230 + i);

          final pc64 = FftPlan.c2cNd(shape);
          final pr64 = FftPlan.r2cNd(shape);
          final pc32 = FftPlanF32.c2cNd(shape);
          final pr32 = FftPlanF32.r2cNd(shape);
          try {
            actuals.addAll(<List<double>>[
              pc64.executeList(c64),
              pr64.executeList(r64),
              pc32.executeList(c32),
              pr32.executeList(r32),
            ]);
            tols.addAll(<double>[kTolF64, kTolF64, kTolF32, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: shape,
                direction: 'forward',
                data: toDoubleList(c64),
              ),
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(r64),
              ),
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: shape,
                direction: 'forward',
                data: toDoubleList(c32),
              ),
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(r32),
              ),
            ]);
          } finally {
            pc64.dispose();
            pr64.dispose();
            pc32.dispose();
            pr32.dispose();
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
      '[F22] differential verification across wide signal amplitude scales (1e-6 to 1e+4 f64; 1e-2 to 1e+2 f32)',
      () async {
        const scales64 = <double>[1e-6, 1.0, 1e+4];
        const scales32 = <double>[1e-2, 1.0, 1e+2];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        final p64 = FftPlan.c2c1d(32);
        final p32 = FftPlanF32.c2c1d(32);
        try {
          for (var i = 0; i < scales64.length; i++) {
            final x64 = complexSignalF64(
              32,
              seed: 6240 + i,
              scale: scales64[i],
            );
            actuals.add(p64.executeList(x64));
            tols.add(kTolF64);
            requests.add(
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: const <int>[32],
                direction: 'forward',
                data: toDoubleList(x64),
              ),
            );
          }
          for (var i = 0; i < scales32.length; i++) {
            final x32 = complexSignalF32(
              32,
              seed: 6250 + i,
              scale: scales32[i],
            );
            actuals.add(p32.executeList(x32));
            tols.add(kTolF32);
            requests.add(
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: const <int>[32],
                direction: 'forward',
                data: toDoubleList(x32),
              ),
            );
          }
        } finally {
          p64.dispose();
          p32.dispose();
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
      '[F22] differential verification of padded in-place R2C/C2R and strided/embedded many transforms vs oracle.py',
      () async {
        // 1. Padded in-place 2D R2C/C2R on 3x5.
        const s2d = <int>[3, 5];
        final x2d = realSignalF64(15, seed: 6260);
        final buf2d = AlignedBuffer.fromList(packInPlaceR2cF64(x2d, s2d));
        final r2c2d = FftPlan.r2c2d(3, 5, inPlace: true);
        final c2r2d = FftPlan.c2r2d(3, 5, inPlace: true);
        final Float64List spec2d;
        final Float64List recon2d;
        try {
          r2c2d.execute(buf2d);
          spec2d = buf2d.toList();
          c2r2d.execute(buf2d);
          recon2d = unpackInPlaceC2rF64(buf2d.toList(), s2d);
        } finally {
          r2c2d.dispose();
          c2r2d.dispose();
          buf2d.dispose();
        }

        // 2. Strided & embedded 2D manyC2c on 3x4 inside [4,5] -> [4,6].
        const manyShape = <int>[3, 4];
        const inembed = <int>[4, 5];
        const onembed = <int>[4, 6];
        const howmany = 2;
        final inMany = packManyComplexF64(
          complexSignalF64(12 * howmany, seed: 6261),
          manyShape,
          howmany,
          stride: 2,
          dist: 40,
          embed: inembed,
          bufferComplexLength: 80,
        );
        final outActive = manyActiveIndices(
          manyShape,
          howmany,
          stride: 1,
          dist: 24,
          embed: onembed,
        );
        final mPlan = FftPlan.manyC2c(
          manyShape,
          howmany,
          inembed: inembed,
          onembed: onembed,
          istride: 2,
          idist: 40,
          ostride: 1,
          odist: 24,
        );
        final inBuf = AlignedBuffer.fromList(inMany);
        final outBuf = AlignedBuffer.complex(48);
        final Float64List outMany;
        try {
          mPlan.execute(inBuf, outBuf);
          outMany = outBuf.toList();
        } finally {
          mPlan.dispose();
          inBuf.dispose();
          outBuf.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: s2d,
            data: toDoubleList(x2d),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: s2d,
            data: toDoubleList(spec2d),
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: manyShape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(inMany),
            inembed: inembed,
            onembed: onembed,
            istride: 2,
            idist: 40,
            ostride: 1,
            odist: 24,
          ),
        ]);
        expectCloseList(
          spec2d,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          recon2d,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectManyActiveClose(
          outMany,
          OracleClient.extractDoubles(batch[2]),
          outActive,
          isComplex: true,
          tol: kTolF64,
        );
      },
    );

    test(
      '[F22] differential verification of all 7 valid N=1 R2R kinds and N=2 DCT-I vs oracle.py',
      () async {
        final x1f64 = Float64List.fromList(<double>[3.5]);
        final x1f32 = Float32List.fromList(<double>[3.5]);
        final x2f64 = Float64List.fromList(<double>[1.25, -0.75]);
        final x2f32 = Float32List.fromList(<double>[1.25, -0.75]);

        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (final kind in kValidN1R2rKinds) {
          final p64 = FftPlan.r2r1d(1, kind);
          final p32 = FftPlanF32.r2r1d(1, kind);
          try {
            actuals.add(p64.executeList(x1f64));
            tols.add(kTolF64);
            requests.add(
              OracleRequest.fftR2r(
                dtype: 'f64',
                shape: const <int>[1],
                kinds: <String>[r2rKindToOracleName(kind)],
                data: toDoubleList(x1f64),
              ),
            );
            actuals.add(p32.executeList(x1f32));
            tols.add(kTolF32);
            requests.add(
              OracleRequest.fftR2r(
                dtype: 'f32',
                shape: const <int>[1],
                kinds: <String>[r2rKindToOracleName(kind)],
                data: toDoubleList(x1f32),
              ),
            );
          } finally {
            p64.dispose();
            p32.dispose();
          }
        }

        final d1n2f64 = FftPlan.r2r1d(2, R2rKind.dct1);
        final d1n2f32 = FftPlanF32.r2r1d(2, R2rKind.dct1);
        try {
          actuals.add(d1n2f64.executeList(x2f64));
          tols.add(kTolF64);
          requests.add(
            OracleRequest.fftR2r(
              dtype: 'f64',
              shape: const <int>[2],
              kinds: const <String>['dct1'],
              data: toDoubleList(x2f64),
            ),
          );
          actuals.add(d1n2f32.executeList(x2f32));
          tols.add(kTolF32);
          requests.add(
            OracleRequest.fftR2r(
              dtype: 'f32',
              shape: const <int>[2],
              kinds: const <String>['dct1'],
              data: toDoubleList(x2f32),
            ),
          );
        } finally {
          d1n2f64.dispose();
          d1n2f32.dispose();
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
      '[F22] differential verification of raw ffi.dart ND and many bindings across f64 (<=1e-10) and f32 (<=1e-4)',
      () async {
        const ndShape = <int>[2, 3, 5];
        final nd64 = complexSignalF64(30, seed: 6270);
        final nd32 = complexSignalF32(30, seed: 6271);
        final many64 = complexSignalF64(3 * 7, seed: 6272);
        final many32 = complexSignalF32(3 * 7, seed: 6273);

        final outNd64 = rawC2cNdF64(nd64, ndShape, sign: FFTW_FORWARD);
        final outNd32 = rawC2cNdF32(nd32, ndShape, sign: FFTW_FORWARD);
        final outMany64 = rawManyC2cF64(
          many64,
          const <int>[7],
          3,
          idist: 7,
          odist: 7,
          outputComplexLength: 21,
          sign: FFTW_BACKWARD,
        );
        final outMany32 = rawManyC2cF32(
          many32,
          const <int>[7],
          3,
          idist: 7,
          odist: 7,
          outputComplexLength: 21,
          sign: FFTW_BACKWARD,
        );

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: ndShape,
            direction: 'forward',
            data: toDoubleList(nd64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: ndShape,
            direction: 'forward',
            data: toDoubleList(nd32),
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: const <int>[7],
            howmany: 3,
            direction: 'backward',
            data: toDoubleList(many64),
            idist: 7,
            odist: 7,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: const <int>[7],
            howmany: 3,
            direction: 'backward',
            data: toDoubleList(many32),
            idist: 7,
            odist: 7,
          ),
        ]);
        expectCloseList(
          outNd64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outNd32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
        expectCloseList(
          outMany64,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          outMany32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );
  });

  group('Tier 2 — F23 Boundary Signal Invariants', () {
    test(
      '[F23] Parseval and round-trip invariants on prime N=1, 2, 3, 5, 7, 13, 17, 127 and 3D 5x7x3 (f64 and f32)',
      () {
        const shapes = <List<int>>[
          <int>[1],
          <int>[2],
          <int>[3],
          <int>[5],
          <int>[7],
          <int>[13],
          <int>[17],
          <int>[127],
          <int>[5, 7, 3],
        ];
        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);

          final c64 = complexSignalF64(n, seed: 6300 + i);
          final r64 = realSignalF64(n, seed: 6320 + i);
          final c32 = complexSignalF32(n, seed: 6340 + i);
          final r32 = realSignalF32(n, seed: 6360 + i);

          final fc64 = FftPlan.c2cNd(shape);
          final bc64 = FftPlan.c2cNd(shape, direction: FftDirection.backward);
          final r2c64 = FftPlan.r2cNd(shape);
          final c2r64 = FftPlan.c2rNd(shape, preserveInput: true);

          final fc32 = FftPlanF32.c2cNd(shape);
          final bc32 = FftPlanF32.c2cNd(
            shape,
            direction: FftDirection.backward,
          );
          final r2c32 = FftPlanF32.r2cNd(shape);
          final c2r32 = FftPlanF32.c2rNd(shape, preserveInput: true);

          try {
            final sc64 = fc64.executeList(c64);
            expectParsevalC2c(c64, sc64, tol: kTolF64);
            expectAbsCloseList(
              scaleListF64(bc64.executeList(sc64), 1.0 / n),
              c64,
              tol: kTolF64,
            );

            final sr64 = r2c64.executeList(r64);
            expectParsevalR2c(r64, sr64, shape, tol: kTolF64);
            expectAbsCloseList(
              scaleListF64(c2r64.executeList(sr64), 1.0 / n),
              r64,
              tol: kTolF64,
            );

            final sc32 = fc32.executeList(c32);
            expectParsevalC2c(c32, sc32, tol: kTolF32);
            expectAbsCloseList(
              scaleListF32(bc32.executeList(sc32), 1.0 / n),
              c32,
              tol: kTolF32,
            );

            final sr32 = r2c32.executeList(r32);
            expectParsevalR2c(r32, sr32, shape, tol: kTolF32);
            expectAbsCloseList(
              scaleListF32(c2r32.executeList(sr32), 1.0 / n),
              r32,
              tol: kTolF32,
            );
          } finally {
            fc64.dispose();
            bc64.dispose();
            r2c64.dispose();
            c2r64.dispose();
            fc32.dispose();
            bc32.dispose();
            r2c32.dispose();
            c2r32.dispose();
          }
        }
      },
    );

    test(
      '[F23] circular shift invariance boundary shifts: k=0, k=N (full wrap), k=N-1, and prime k=5, 41',
      () {
        const n = 127;
        final x64 = complexSignalF64(n, seed: 6370);
        final x32 = complexSignalF32(n, seed: 6371);

        final p64 = FftPlan.c2c1d(n);
        final p32 = FftPlanF32.c2c1d(n);
        try {
          final fx64 = p64.executeList(x64);
          final fx32 = p32.executeList(x32);
          final mag64 = complexMagnitudes(fx64);
          final mag32 = complexMagnitudes(fx32);

          for (final shift in const <int>[0, n, n - 1, 5, 41]) {
            final fy64 = p64.executeList(circularShiftComplex1dF64(x64, shift));
            expectCloseList(
              fy64,
              applyCircularShiftPhase1d(fx64, n, shift),
              tol: kTolF64,
              reason: 'f64 shift k=$shift',
            );
            expectCloseList(complexMagnitudes(fy64), mag64, tol: kTolF64);

            final fy32 = p32.executeList(circularShiftComplex1dF32(x32, shift));
            expectCloseList(
              fy32,
              applyCircularShiftPhase1d(fx32, n, shift),
              tol: kTolF32,
              reason: 'f32 shift k=$shift',
            );
            expectCloseList(complexMagnitudes(fy32), mag32, tol: kTolF32);
          }
        } finally {
          p64.dispose();
          p32.dispose();
        }
      },
    );

    test(
      '[F23] 2D circular shift invariance on odd shape 5x7 (f64 and f32)',
      () {
        const rows = 5;
        const cols = 7;
        final x64 = complexSignalF64(rows * cols, seed: 6372);
        final x32 = complexSignalF32(rows * cols, seed: 6373);
        final p64 = FftPlan.c2c2d(rows, cols);
        final p32 = FftPlanF32.c2c2d(rows, cols);
        try {
          final fx64 = p64.executeList(x64);
          final fy64 = p64.executeList(
            circularShiftComplex2dF64(x64, rows, cols, 3, 4),
          );
          expectCloseList(
            fy64,
            applyCircularShiftPhase2d(fx64, rows, cols, 3, 4),
            tol: kTolF64,
          );
          expectCloseList(
            complexMagnitudes(fy64),
            complexMagnitudes(fx64),
            tol: kTolF64,
          );

          final fx32 = p32.executeList(x32);
          final fy32 = p32.executeList(
            circularShiftComplex2dF32(x32, rows, cols, 3, 4),
          );
          expectCloseList(
            fy32,
            applyCircularShiftPhase2d(fx32, rows, cols, 3, 4),
            tol: kTolF32,
          );
          expectCloseList(
            complexMagnitudes(fy32),
            complexMagnitudes(fx32),
            tol: kTolF32,
          );
        } finally {
          p64.dispose();
          p32.dispose();
        }
      },
    );

    test(
      '[F23] conjugate symmetry of C2C on real input matches R2C half-spectrum on 1D prime N=17 and 2D 5x7',
      () {
        // 1D N=17: first 9 complex bins of C2C(real) match R2C(real).
        final r1d = realSignalF64(17, seed: 6374);
        final c1d = FftPlan.c2c1d(17);
        final r2c1d = FftPlan.r2c1d(17);
        try {
          final full = c1d.executeList(realToInterleavedComplexF64(r1d));
          final half = r2c1d.executeList(r1d);
          expectCloseList(full.sublist(0, half.length), half, tol: kTolF64);
        } finally {
          c1d.dispose();
          r2c1d.dispose();
        }

        // 2D 5x7: columns 0..3 of every row of C2C(real) match R2C(real).
        final r2d = realSignalF64(35, seed: 6375);
        final c2d = FftPlan.c2c2d(5, 7);
        final r2c2d = FftPlan.r2c2d(5, 7);
        try {
          final full = c2d.executeList(realToInterleavedComplexF64(r2d));
          final half = r2c2d.executeList(r2d);
          final extracted = Float64List(2 * 5 * 4);
          for (var row = 0; row < 5; row++) {
            for (var col = 0; col < 4; col++) {
              final src = 2 * (row * 7 + col);
              final dst = 2 * (row * 4 + col);
              extracted[dst] = full[src];
              extracted[dst + 1] = full[src + 1];
            }
          }
          expectCloseList(extracted, half, tol: kTolF64);
        } finally {
          c2d.dispose();
          r2c2d.dispose();
        }
      },
    );

    test(
      '[F23] orthonormal 1D and 2D DCT-II Parseval energy conservation on N=7, 8 and 8x8 blocks (f64 and f32)',
      () {
        for (final n in const <int>[7, 8]) {
          final x64 = realSignalF64(n, seed: 6380 + n);
          final x32 = realSignalF32(n, seed: 6390 + n);
          final p64 = FftPlan.r2r1d(n, R2rKind.dct2);
          final p32 = FftPlanF32.r2r1d(n, R2rKind.dct2);
          try {
            expectParsevalDct2_1d(x64, p64.executeList(x64), tol: kTolF64);
            expectParsevalDct2_1d(x32, p32.executeList(x32), tol: kTolF32);
          } finally {
            p64.dispose();
            p32.dispose();
          }
        }

        final block64 = realSignalF64(64, seed: 6399);
        final block32 = realSignalF32(64, seed: 6400);
        final p2d64 = FftPlan.r2r2d(8, 8, R2rKind.dct2, R2rKind.dct2);
        final p2d32 = FftPlanF32.r2r2d(8, 8, R2rKind.dct2, R2rKind.dct2);
        try {
          expectParsevalDct2_2d(
            block64,
            p2d64.executeList(block64),
            8,
            8,
            tol: kTolF64,
          );
          expectParsevalDct2_2d(
            block32,
            p2d32.executeList(block32),
            8,
            8,
            tol: kTolF32,
          );
        } finally {
          p2d64.dispose();
          p2d32.dispose();
        }
      },
    );
  });
}
