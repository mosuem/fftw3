@Tags(['tier2'])
library;

import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 2 — F13 C2C Boundary, Prime, Odd & Degenerate Cases', () {
    test(
      '[F13] 1D C2C boundary length N=1 f64 and f32 forward and backward (identity)',
      () async {
        final x64 = Float64List.fromList(<double>[3.75, -2.125]);
        final x32 = Float32List.fromList(<double>[3.75, -2.125]);

        final f64 = FftPlan.c2c1d(1);
        final b64 = FftPlan.c2c1d(1, direction: FftDirection.backward);
        final f32 = FftPlanF32.c2c1d(1);
        final b32 = FftPlanF32.c2c1d(1, direction: FftDirection.backward);
        final Float64List outF64;
        final Float64List outB64;
        final Float32List outF32;
        final Float32List outB32;
        try {
          outF64 = f64.executeList(x64);
          outB64 = b64.executeList(x64);
          outF32 = f32.executeList(x32);
          outB32 = b32.executeList(x32);
        } finally {
          f64.dispose();
          b64.dispose();
          f32.dispose();
          b32.dispose();
        }

        expectAbsCloseList(outF64, x64, tol: kTolF64);
        expectAbsCloseList(outB64, x64, tol: kTolF64);
        expectAbsCloseList(outF32, x32, tol: kTolF32);
        expectAbsCloseList(outB32, x32, tol: kTolF32);

        final expected = await oracle.fftC2c(
          dtype: 'f64',
          shape: const <int>[1],
          direction: 'forward',
          data: toDoubleList(x64),
        );
        expectCloseList(outF64, expected, tol: kTolF64);
      },
    );

    test(
      '[F13] 1D C2C prime lengths N=2, 3, 5, 7, 13, 17, 127 f64 and f32 forward and backward match oracle',
      () async {
        const primes = <int>[2, 3, 5, 7, 13, 17, 127];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < primes.length; i++) {
          final n = primes[i];
          final x64 = complexSignalF64(n, seed: 3100 + i);
          final x32 = complexSignalF32(n, seed: 3200 + i);

          final f64 = FftPlan.c2c1d(n);
          final b64 = FftPlan.c2c1d(n, direction: FftDirection.backward);
          final f32 = FftPlanF32.c2c1d(n);
          final b32 = FftPlanF32.c2c1d(n, direction: FftDirection.backward);
          try {
            final of64 = f64.executeList(x64);
            final ob64 = b64.executeList(of64);
            final of32 = f32.executeList(x32);
            final ob32 = b32.executeList(of32);

            actuals.addAll(<List<double>>[of64, ob64, of32, ob32]);
            tols.addAll(<double>[kTolF64, kTolF64, kTolF32, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: <int>[n],
                direction: 'forward',
                data: toDoubleList(x64),
              ),
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: <int>[n],
                direction: 'backward',
                data: toDoubleList(of64),
              ),
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: <int>[n],
                direction: 'forward',
                data: toDoubleList(x32),
              ),
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: <int>[n],
                direction: 'backward',
                data: toDoubleList(of32),
              ),
            ]);
          } finally {
            f64.dispose();
            b64.dispose();
            f32.dispose();
            b32.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'C2C prime case $i',
          );
        }
      },
    );

    test(
      '[F13] 2D 3x5 and 3D 5x7x3 prime/odd C2C f64 and f32 in-place and out-of-place match oracle',
      () async {
        const s2 = <int>[3, 5];
        const s3 = <int>[5, 7, 3];
        final x2f64 = complexSignalF64(15, seed: 3110);
        final x2f32 = complexSignalF32(15, seed: 3111);
        final x3f64 = complexSignalF64(105, seed: 3112);
        final x3f32 = complexSignalF32(105, seed: 3113);

        final p2o64 = FftPlan.c2c2d(3, 5);
        final p2i64 = FftPlan.c2c2d(3, 5, inPlace: true);
        final b2i64 = AlignedBuffer.fromList(x2f64);
        final p2o32 = FftPlanF32.c2c2d(3, 5);
        final p2i32 = FftPlanF32.c2c2d(3, 5, inPlace: true);
        final b2i32 = AlignedBufferF32.fromList(x2f32);

        final p3o64 = FftPlan.c2c3d(5, 7, 3);
        final p3i64 = FftPlan.c2c3d(5, 7, 3, inPlace: true);
        final b3i64 = AlignedBuffer.fromList(x3f64);
        final p3o32 = FftPlanF32.c2c3d(5, 7, 3);
        final p3i32 = FftPlanF32.c2c3d(5, 7, 3, inPlace: true);
        final b3i32 = AlignedBufferF32.fromList(x3f32);

        final Float64List o2o64;
        final Float64List o2i64;
        final Float32List o2o32;
        final Float32List o2i32;
        final Float64List o3o64;
        final Float64List o3i64;
        final Float32List o3o32;
        final Float32List o3i32;
        try {
          o2o64 = p2o64.executeList(x2f64);
          p2i64.execute(b2i64);
          o2i64 = b2i64.toList();
          o2o32 = p2o32.executeList(x2f32);
          p2i32.execute(b2i32);
          o2i32 = b2i32.toList();

          o3o64 = p3o64.executeList(x3f64);
          p3i64.execute(b3i64);
          o3i64 = b3i64.toList();
          o3o32 = p3o32.executeList(x3f32);
          p3i32.execute(b3i32);
          o3i32 = b3i32.toList();
        } finally {
          p2o64.dispose();
          p2i64.dispose();
          b2i64.dispose();
          p2o32.dispose();
          p2i32.dispose();
          b2i32.dispose();
          p3o64.dispose();
          p3i64.dispose();
          b3i64.dispose();
          p3o32.dispose();
          p3i32.dispose();
          b3i32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: s2,
            direction: 'forward',
            data: toDoubleList(x2f64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: s2,
            direction: 'forward',
            data: toDoubleList(x2f32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: s3,
            direction: 'forward',
            data: toDoubleList(x3f64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: s3,
            direction: 'forward',
            data: toDoubleList(x3f32),
          ),
        ]);

        final ref2f64 = OracleClient.extractDoubles(batch[0]);
        final ref2f32 = OracleClient.extractDoubles(batch[1]);
        final ref3f64 = OracleClient.extractDoubles(batch[2]);
        final ref3f32 = OracleClient.extractDoubles(batch[3]);

        expectCloseList(o2o64, ref2f64, tol: kTolF64);
        expectCloseList(o2i64, ref2f64, tol: kTolF64);
        expectCloseList(o2o32, ref2f32, tol: kTolF32);
        expectCloseList(o2i32, ref2f32, tol: kTolF32);
        expectCloseList(o3o64, ref3f64, tol: kTolF64);
        expectCloseList(o3i64, ref3f64, tol: kTolF64);
        expectCloseList(o3o32, ref3f32, tol: kTolF32);
        expectCloseList(o3i32, ref3f32, tol: kTolF32);
      },
    );

    test(
      '[F13] 4D mixed prime/even shape 3x5x2x7 C2C f64 and f32 forward and backward match oracle',
      () async {
        const shape = <int>[3, 5, 2, 7];
        final n = shapeProduct(shape);
        final x64 = complexSignalF64(n, seed: 3114);
        final x32 = complexSignalF32(n, seed: 3115);

        final f64 = FftPlan.c2cNd(shape);
        final b64 = FftPlan.c2cNd(shape, direction: FftDirection.backward);
        final f32 = FftPlanF32.c2cNd(shape);
        final b32 = FftPlanF32.c2cNd(shape, direction: FftDirection.backward);
        final Float64List of64;
        final Float64List ob64;
        final Float32List of32;
        final Float32List ob32;
        try {
          of64 = f64.executeList(x64);
          ob64 = b64.executeList(of64);
          of32 = f32.executeList(x32);
          ob32 = b32.executeList(of32);
        } finally {
          f64.dispose();
          b64.dispose();
          f32.dispose();
          b32.dispose();
        }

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
            data: toDoubleList(of64),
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
            data: toDoubleList(of32),
          ),
        ]);
        expectCloseList(
          of64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          ob64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          of32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          ob32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F13] C2C rejects zero, negative, and empty dimensions cleanly with ArgumentError or FftwException',
      () {
        final expectedErr = anyOf(
          isA<ArgumentError>(),
          isA<RangeError>(),
          isA<FftwException>(),
        );
        expect(() => FftPlan.c2c1d(0), throwsA(expectedErr));
        expect(() => FftPlan.c2c1d(-5), throwsA(expectedErr));
        expect(() => FftPlan.c2c2d(0, 4), throwsA(expectedErr));
        expect(() => FftPlan.c2c2d(4, -2), throwsA(expectedErr));
        expect(() => FftPlan.c2c3d(2, 0, 3), throwsA(expectedErr));
        expect(() => FftPlan.c2cNd(const <int>[]), throwsA(expectedErr));
        expect(
          () => FftPlan.c2cNd(const <int>[3, -1, 4]),
          throwsA(expectedErr),
        );

        expect(() => FftPlanF32.c2c1d(0), throwsA(expectedErr));
        expect(() => FftPlanF32.c2c1d(-5), throwsA(expectedErr));
        expect(() => FftPlanF32.c2cNd(const <int>[]), throwsA(expectedErr));
        expect(() => FftPlanF32.c2cNd(const <int>[2, 0]), throwsA(expectedErr));
      },
    );

    test(
      '[F13] C2C degenerate signals: all-zeros, DC constant, unit impulse delta, and Nyquist (+1,-1) f64 and f32',
      () {
        const n = 16;
        final zeros64 = Float64List(2 * n);
        final dc64 = realToInterleavedComplexF64(constantSignalF64(n, 2.5));
        final delta64 = impulseComplexF64(n, index: 0, re: 1.0, im: 0.0);
        final nyq64 = realToInterleavedComplexF64(nyquistRealF64(n));

        final zeros32 = Float32List(2 * n);
        final dc32 = realToInterleavedComplexF32(constantSignalF32(n, 2.5));
        final delta32 = impulseComplexF32(n, index: 0, re: 1.0, im: 0.0);
        final nyq32 = realToInterleavedComplexF32(nyquistRealF32(n));

        final p64 = FftPlan.c2c1d(n);
        final p32 = FftPlanF32.c2c1d(n);
        final p2d64 = FftPlan.c2c2d(4, 4);
        try {
          // All zeros -> all zeros.
          expectAbsCloseList(p64.executeList(zeros64), zeros64, tol: kTolF64);
          expectAbsCloseList(p32.executeList(zeros32), zeros32, tol: kTolF32);

          // DC constant c -> bin 0 = N*c, all other bins 0.
          final expDc = impulseComplexF64(n, index: 0, re: n * 2.5, im: 0.0);
          expectAbsCloseList(p64.executeList(dc64), expDc, tol: kTolF64);
          expectAbsCloseList(p32.executeList(dc32), expDc, tol: kTolF32);

          // Unit impulse delta[0]=1 -> flat 1+0i across all bins.
          final expDelta = realToInterleavedComplexF64(
            constantSignalF64(n, 1.0),
          );
          expectAbsCloseList(p64.executeList(delta64), expDelta, tol: kTolF64);
          expectAbsCloseList(p32.executeList(delta32), expDelta, tol: kTolF32);

          // Alternating (+1, -1) -> spike of N at Nyquist bin N/2.
          final expNyq = impulseComplexF64(n, index: n ~/ 2, re: n.toDouble());
          expectAbsCloseList(p64.executeList(nyq64), expNyq, tol: kTolF64);
          expectAbsCloseList(p32.executeList(nyq32), expNyq, tol: kTolF32);

          // 2D 4x4 delta[0,0]=1 -> flat 1+0i everywhere.
          final delta2d = impulseComplexF64(16, index: 0, re: 1.0, im: 0.0);
          expectAbsCloseList(
            p2d64.executeList(delta2d),
            expDelta,
            tol: kTolF64,
          );
        } finally {
          p64.dispose();
          p32.dispose();
          p2d64.dispose();
        }
      },
    );

    test(
      '[F13] 1D C2C larger prime N=257 f64 and f32 forward and backward match oracle',
      () async {
        const n = 257;
        final x64 = complexSignalF64(n, seed: 3116);
        final x32 = complexSignalF32(n, seed: 3117);

        final f64 = FftPlan.c2c1d(n);
        final b64 = FftPlan.c2c1d(n, direction: FftDirection.backward);
        final f32 = FftPlanF32.c2c1d(n);
        final b32 = FftPlanF32.c2c1d(n, direction: FftDirection.backward);
        final Float64List of64;
        final Float64List ob64;
        final Float32List of32;
        final Float32List ob32;
        try {
          of64 = f64.executeList(x64);
          ob64 = b64.executeList(of64);
          of32 = f32.executeList(x32);
          ob32 = b32.executeList(of32);
        } finally {
          f64.dispose();
          b64.dispose();
          f32.dispose();
          b32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[n],
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[n],
            direction: 'backward',
            data: toDoubleList(of64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[n],
            direction: 'forward',
            data: toDoubleList(x32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[n],
            direction: 'backward',
            data: toDoubleList(of32),
          ),
        ]);
        expectCloseList(
          of64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          ob64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          of32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          ob32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F13] 2D and 3D C2C singleton-axis shapes 1x7, 7x1, and 1x5x1 f64 and f32 match oracle',
      () async {
        const shapes = <List<int>>[
          <int>[1, 7],
          <int>[7, 1],
          <int>[1, 5, 1],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final x64 = complexSignalF64(n, seed: 3120 + i);
          final x32 = complexSignalF32(n, seed: 3130 + i);
          final p64 = FftPlan.c2cNd(shape);
          final p32 = FftPlanF32.c2cNd(shape);
          try {
            actuals.add(p64.executeList(x64));
            tols.add(kTolF64);
            requests.add(
              OracleRequest.fftC2c(
                dtype: 'f64',
                shape: shape,
                direction: 'forward',
                data: toDoubleList(x64),
              ),
            );
            actuals.add(p32.executeList(x32));
            tols.add(kTolF32);
            requests.add(
              OracleRequest.fftC2c(
                dtype: 'f32',
                shape: shape,
                direction: 'forward',
                data: toDoubleList(x32),
              ),
            );
          } finally {
            p64.dispose();
            p32.dispose();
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
      '[F13] C2C Hermitian symmetry on real input: X[(N-k)%N] == conj(X[k]) for odd N=17 and even N=16',
      () {
        for (final n in const <int>[16, 17]) {
          final real64 = realSignalF64(n, seed: 3140 + n);
          final cIn64 = realToInterleavedComplexF64(real64);
          final p64 = FftPlan.c2c1d(n);
          try {
            final x = p64.executeList(cIn64);
            // DC bin has zero imaginary part.
            expect(x[1].abs(), lessThanOrEqualTo(kTolF64));
            if (n.isEven) {
              expect(x[2 * (n ~/ 2) + 1].abs(), lessThanOrEqualTo(kTolF64));
            }
            for (var k = 1; k < n; k++) {
              final mirror = n - k;
              expect(
                (x[2 * mirror] - x[2 * k]).abs(),
                lessThanOrEqualTo(kTolF64),
              );
              expect(
                (x[2 * mirror + 1] + x[2 * k + 1]).abs(),
                lessThanOrEqualTo(kTolF64),
              );
            }
          } finally {
            p64.dispose();
          }
        }
      },
    );
  });

  group('Tier 2 — F14 R2C & C2R Boundary, Padding & Preservation Cases', () {
    test(
      '[F14] 1D R2C and C2R boundary lengths N=1 and N=2 f64 and f32 match oracle',
      () async {
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (final n in const <int>[1, 2]) {
          final x64 = realSignalF64(n, seed: 3400 + n);
          final x32 = realSignalF32(n, seed: 3410 + n);

          final r64 = FftPlan.r2c1d(n);
          final c64 = FftPlan.c2r1d(n);
          final r32 = FftPlanF32.r2c1d(n);
          final c32 = FftPlanF32.c2r1d(n);
          try {
            final s64 = r64.executeList(x64);
            final b64 = c64.executeList(s64);
            final s32 = r32.executeList(x32);
            final b32 = c32.executeList(s32);

            actuals.addAll(<List<double>>[s64, b64, s32, b32]);
            tols.addAll(<double>[kTolF64, kTolF64, kTolF32, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: <int>[n],
                data: toDoubleList(x64),
              ),
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: <int>[n],
                data: toDoubleList(s64),
              ),
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: <int>[n],
                data: toDoubleList(x32),
              ),
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: <int>[n],
                data: toDoubleList(s32),
              ),
            ]);
          } finally {
            r64.dispose();
            c64.dispose();
            r32.dispose();
            c32.dispose();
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
      '[F14] 1D R2C and C2R prime/odd lengths N=3, 5, 7, 13, 17, 127 f64 and f32 match oracle',
      () async {
        const primes = <int>[3, 5, 7, 13, 17, 127];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < primes.length; i++) {
          final n = primes[i];
          final x64 = realSignalF64(n, seed: 3420 + i);
          final x32 = realSignalF32(n, seed: 3440 + i);

          final r64 = FftPlan.r2c1d(n);
          final c64 = FftPlan.c2r1d(n);
          final r32 = FftPlanF32.r2c1d(n);
          final c32 = FftPlanF32.c2r1d(n);
          try {
            final s64 = r64.executeList(x64);
            final b64 = c64.executeList(s64);
            final s32 = r32.executeList(x32);
            final b32 = c32.executeList(s32);

            actuals.addAll(<List<double>>[s64, b64, s32, b32]);
            tols.addAll(<double>[kTolF64, kTolF64, kTolF32, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: <int>[n],
                data: toDoubleList(x64),
              ),
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: <int>[n],
                data: toDoubleList(s64),
              ),
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: <int>[n],
                data: toDoubleList(x32),
              ),
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: <int>[n],
                data: toDoubleList(s32),
              ),
            ]);
          } finally {
            r64.dispose();
            c64.dispose();
            r32.dispose();
            c32.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'R2C/C2R prime case $i',
          );
        }
      },
    );

    test(
      '[F14] 2D 3x5, 3D 5x7x3, and 4D 3x5x2x7 prime/odd R2C and C2R f64 and f32 match oracle',
      () async {
        const shapes = <List<int>>[
          <int>[3, 5],
          <int>[5, 7, 3],
          <int>[3, 5, 2, 7],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final x64 = realSignalF64(n, seed: 3460 + i);
          final x32 = realSignalF32(n, seed: 3470 + i);

          final r64 = FftPlan.r2cNd(shape);
          final c64 = FftPlan.c2rNd(shape, preserveInput: true);
          final r32 = FftPlanF32.r2cNd(shape);
          final c32 = FftPlanF32.c2rNd(shape, preserveInput: true);
          try {
            final s64 = r64.executeList(x64);
            final b64 = c64.executeList(s64);
            final s32 = r32.executeList(x32);
            final b32 = c32.executeList(s32);

            actuals.addAll(<List<double>>[s64, b64, s32, b32]);
            tols.addAll(<double>[kTolF64, kTolF64, kTolF32, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(x64),
              ),
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(s64),
              ),
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(x32),
              ),
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(s32),
              ),
            ]);
          } finally {
            r64.dispose();
            c64.dispose();
            r32.dispose();
            c32.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'ND R2C/C2R prime case $i',
          );
        }
      },
    );

    test(
      '[F14] in-place R2C row padding 2*(n_last~/2+1) ignores 999.0 sentinel pad slots (1D/2D/3D, even & odd, f64 & f32)',
      () async {
        const shapes = <List<int>>[
          <int>[6],
          <int>[7],
          <int>[2, 3],
          <int>[4, 5],
          <int>[3, 4, 5],
          <int>[3, 4, 6],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          expect(
            FftPlan.r2cInPlaceRealLength(shape),
            equals(r2cInPlaceRealLength(shape)),
          );

          final x64 = realSignalF64(n, seed: 3480 + i);
          final pad64 = packInPlaceR2cF64(
            x64,
            shape,
            padSentinel: kPadSentinel,
          );
          final b64 = AlignedBuffer.fromList(pad64);
          final p64 = FftPlan.r2cNd(shape, inPlace: true);
          try {
            p64.execute(b64);
            actuals.add(b64.toList());
            tols.add(kTolF64);
            requests.add(
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(x64),
              ),
            );
          } finally {
            p64.dispose();
            b64.dispose();
          }

          final x32 = realSignalF32(n, seed: 3490 + i);
          final pad32 = packInPlaceR2cF32(
            x32,
            shape,
            padSentinel: kPadSentinel,
          );
          final b32 = AlignedBufferF32.fromList(pad32);
          final p32 = FftPlanF32.r2cNd(shape, inPlace: true);
          try {
            p32.execute(b32);
            actuals.add(b32.toList());
            tols.add(kTolF32);
            requests.add(
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(x32),
              ),
            );
          } finally {
            p32.dispose();
            b32.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'In-place padded R2C case $i',
          );
        }
      },
    );

    test(
      '[F14] in-place C2R round-trip on padded 2x3, 4x6, and 3x5x7 recovers exact N*x on logical slice (f64 and f32)',
      () {
        const shapes = <List<int>>[
          <int>[2, 3],
          <int>[4, 6],
          <int>[3, 5, 7],
        ];
        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);

          final x64 = realSignalF64(n, seed: 3500 + i);
          final b64 = AlignedBuffer.fromList(packInPlaceR2cF64(x64, shape));
          final r2c64 = FftPlan.r2cNd(shape, inPlace: true);
          final c2r64 = FftPlan.c2rNd(shape, inPlace: true);
          try {
            r2c64.execute(b64);
            c2r64.execute(b64);
            final logical64 = unpackInPlaceC2rF64(b64.toList(), shape);
            expectAbsCloseList(
              scaleListF64(logical64, 1.0 / n),
              x64,
              tol: kTolF64,
              reason: 'f64 padded in-place C2R round-trip $shape',
            );
          } finally {
            r2c64.dispose();
            c2r64.dispose();
            b64.dispose();
          }

          final x32 = realSignalF32(n, seed: 3510 + i);
          final b32 = AlignedBufferF32.fromList(packInPlaceR2cF32(x32, shape));
          final r2c32 = FftPlanF32.r2cNd(shape, inPlace: true);
          final c2r32 = FftPlanF32.c2rNd(shape, inPlace: true);
          try {
            r2c32.execute(b32);
            c2r32.execute(b32);
            final logical32 = unpackInPlaceC2rF32(b32.toList(), shape);
            expectAbsCloseList(
              scaleListF32(logical32, 1.0 / n),
              x32,
              tol: kTolF32,
              reason: 'f32 padded in-place C2R round-trip $shape',
            );
          } finally {
            r2c32.dispose();
            c2r32.dispose();
            b32.dispose();
          }
        }
      },
    );

    test(
      '[F14] >=2D out-of-place C2R with preserveInput: true succeeds and leaves complex input bit-for-bit unmodified (2D 4x5, 6x8 & 3D 3x4x5, f64 & f32)',
      () async {
        const shapes = <List<int>>[
          <int>[4, 5],
          <int>[6, 8],
          <int>[3, 4, 5],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);

          // f64 via zero-copy AlignedBuffer (tests internal scratch preservation).
          final x64 = realSignalF64(n, seed: 3520 + i);
          FftPlan? r2c64;
          FftPlan? c2r64;
          AlignedBuffer? inBuf64;
          AlignedBuffer? outBuf64;
          try {
            r2c64 = FftPlan.r2cNd(shape);
            c2r64 = FftPlan.c2rNd(shape, preserveInput: true);
            final spec64 = r2c64.executeList(x64);
            final specSnap64 = Float64List.fromList(spec64);
            inBuf64 = AlignedBuffer.fromList(spec64);
            outBuf64 = AlignedBuffer(n);
            c2r64.execute(inBuf64, outBuf64);
            expectBitwiseEqualF64(
              inBuf64.toList(),
              specSnap64,
              reason: 'f64 >=2D C2R preserveInput:true mutated input ($shape)',
            );
            actuals.add(outBuf64.toList());
            tols.add(kTolF64);
            requests.add(
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(specSnap64),
              ),
            );
          } finally {
            r2c64?.dispose();
            c2r64?.dispose();
            inBuf64?.dispose();
            outBuf64?.dispose();
          }

          // f32 via zero-copy AlignedBufferF32.
          final x32 = realSignalF32(n, seed: 3530 + i);
          FftPlanF32? r2c32;
          FftPlanF32? c2r32;
          AlignedBufferF32? inBuf32;
          AlignedBufferF32? outBuf32;
          try {
            r2c32 = FftPlanF32.r2cNd(shape);
            c2r32 = FftPlanF32.c2rNd(shape, preserveInput: true);
            final spec32 = r2c32.executeList(x32);
            final specSnap32 = Float32List.fromList(spec32);
            inBuf32 = AlignedBufferF32.fromList(spec32);
            outBuf32 = AlignedBufferF32(n);
            c2r32.execute(inBuf32, outBuf32);
            expectBitwiseEqualF32(
              inBuf32.toList(),
              specSnap32,
              reason: 'f32 >=2D C2R preserveInput:true mutated input ($shape)',
            );
            actuals.add(outBuf32.toList());
            tols.add(kTolF32);
            requests.add(
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(specSnap32),
              ),
            );
          } finally {
            r2c32?.dispose();
            c2r32?.dispose();
            inBuf32?.dispose();
            outBuf32?.dispose();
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
      '[F14] >=2D out-of-place C2R with preserveInput: false succeeds and matches oracle (2D 4x5 & 3D 3x4x5, f64 & f32)',
      () async {
        const shapes = <List<int>>[
          <int>[4, 5],
          <int>[3, 4, 5],
        ];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);

          final x64 = realSignalF64(n, seed: 3540 + i);
          FftPlan? r2c64;
          FftPlan? c2r64;
          AlignedBuffer? inBuf64;
          AlignedBuffer? outBuf64;
          try {
            r2c64 = FftPlan.r2cNd(shape);
            c2r64 = FftPlan.c2rNd(shape, preserveInput: false);
            final spec64 = r2c64.executeList(x64);
            final specSnap64 = Float64List.fromList(spec64);
            inBuf64 = AlignedBuffer.fromList(spec64);
            outBuf64 = AlignedBuffer(n);
            c2r64.execute(inBuf64, outBuf64);
            actuals.add(outBuf64.toList());
            tols.add(kTolF64);
            requests.add(
              OracleRequest.fftC2r(
                dtype: 'f64',
                shape: shape,
                data: toDoubleList(specSnap64),
              ),
            );
          } finally {
            r2c64?.dispose();
            c2r64?.dispose();
            inBuf64?.dispose();
            outBuf64?.dispose();
          }

          final x32 = realSignalF32(n, seed: 3550 + i);
          FftPlanF32? r2c32;
          FftPlanF32? c2r32;
          AlignedBufferF32? inBuf32;
          AlignedBufferF32? outBuf32;
          try {
            r2c32 = FftPlanF32.r2cNd(shape);
            c2r32 = FftPlanF32.c2rNd(shape, preserveInput: false);
            final spec32 = r2c32.executeList(x32);
            final specSnap32 = Float32List.fromList(spec32);
            inBuf32 = AlignedBufferF32.fromList(spec32);
            outBuf32 = AlignedBufferF32(n);
            c2r32.execute(inBuf32, outBuf32);
            actuals.add(outBuf32.toList());
            tols.add(kTolF32);
            requests.add(
              OracleRequest.fftC2r(
                dtype: 'f32',
                shape: shape,
                data: toDoubleList(specSnap32),
              ),
            );
          } finally {
            r2c32?.dispose();
            c2r32?.dispose();
            inBuf32?.dispose();
            outBuf32?.dispose();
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
      '[F14] R2C and C2R reject zero, negative, and empty dimensions cleanly with ArgumentError or FftwException',
      () {
        final expectedErr = anyOf(
          isA<ArgumentError>(),
          isA<RangeError>(),
          isA<FftwException>(),
        );
        expect(() => FftPlan.r2c1d(0), throwsA(expectedErr));
        expect(() => FftPlan.r2c1d(-4), throwsA(expectedErr));
        expect(() => FftPlan.r2cNd(const <int>[]), throwsA(expectedErr));
        expect(() => FftPlan.r2cNd(const <int>[4, 0]), throwsA(expectedErr));
        expect(() => FftPlan.c2r1d(0), throwsA(expectedErr));
        expect(() => FftPlan.c2r1d(-4), throwsA(expectedErr));
        expect(() => FftPlan.c2rNd(const <int>[]), throwsA(expectedErr));
        expect(() => FftPlan.c2rNd(const <int>[4, -2]), throwsA(expectedErr));

        expect(() => FftPlanF32.r2c1d(0), throwsA(expectedErr));
        expect(() => FftPlanF32.c2r1d(-1), throwsA(expectedErr));
        expect(() => FftPlanF32.r2cNd(const <int>[]), throwsA(expectedErr));
        expect(() => FftPlanF32.c2rNd(const <int>[0, 4]), throwsA(expectedErr));
      },
    );

    test(
      '[F14] R2C and C2R degenerate signals: all-zeros, DC constant, unit impulse delta, and Nyquist (+1,-1) with zero DC/Nyquist imag (f64 and f32)',
      () {
        const n = 16;
        const cLen = n ~/ 2 + 1;
        final r64 = FftPlan.r2c1d(n);
        final c64 = FftPlan.c2r1d(n);
        final r32 = FftPlanF32.r2c1d(n);
        final c32 = FftPlanF32.c2r1d(n);
        try {
          // All zeros.
          expectAbsCloseList(
            r64.executeList(Float64List(n)),
            Float64List(2 * cLen),
            tol: kTolF64,
          );
          expectAbsCloseList(
            r32.executeList(Float32List(n)),
            Float32List(2 * cLen),
            tol: kTolF32,
          );

          // DC constant 3.0 -> bin 0 = (3*N, 0), rest 0.
          final dcExp = impulseComplexF64(cLen, index: 0, re: 3.0 * n);
          final dcSpec64 = r64.executeList(constantSignalF64(n, 3.0));
          expectAbsCloseList(dcSpec64, dcExp, tol: kTolF64);
          expect(dcSpec64[1].abs(), lessThanOrEqualTo(kTolF64));
          expect(
            dcSpec64[2 * (cLen - 1) + 1].abs(),
            lessThanOrEqualTo(kTolF64),
          );
          expectAbsCloseList(
            scaleListF64(c64.executeList(dcSpec64), 1.0 / n),
            constantSignalF64(n, 3.0),
            tol: kTolF64,
          );

          // Unit impulse delta[0]=1 -> flat (1, 0) on all half-spectrum bins.
          final deltaExp = realToInterleavedComplexF64(
            constantSignalF64(cLen, 1.0),
          );
          expectAbsCloseList(
            r64.executeList(impulseRealF64(n)),
            deltaExp,
            tol: kTolF64,
          );
          expectAbsCloseList(
            r32.executeList(impulseRealF32(n)),
            deltaExp,
            tol: kTolF32,
          );

          // Nyquist (+1, -1, ...) -> spike (N, 0) at bin N/2 with zero imag.
          final nyqExp = impulseComplexF64(
            cLen,
            index: n ~/ 2,
            re: n.toDouble(),
          );
          final nyqSpec64 = r64.executeList(nyquistRealF64(n));
          final nyqSpec32 = r32.executeList(nyquistRealF32(n));
          expectAbsCloseList(nyqSpec64, nyqExp, tol: kTolF64);
          expectAbsCloseList(nyqSpec32, nyqExp, tol: kTolF32);
          expect(nyqSpec64[1].abs(), lessThanOrEqualTo(kTolF64));
          expect(
            nyqSpec64[2 * (cLen - 1) + 1].abs(),
            lessThanOrEqualTo(kTolF64),
          );
          expectAbsCloseList(
            scaleListF32(c32.executeList(nyqSpec32), 1.0 / n),
            nyquistRealF32(n),
            tol: kTolF32,
          );
        } finally {
          r64.dispose();
          c64.dispose();
          r32.dispose();
          c32.dispose();
        }
      },
    );
  });
}
