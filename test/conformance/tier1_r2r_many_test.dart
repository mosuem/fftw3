@Tags(['tier1'])
library;

import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  Future<void> verify1dR2rKind({
    required R2rKind kind,
    required int n,
    required int seed,
  }) async {
    final x64 = realSignalF64(n, seed: seed);
    final x32 = realSignalF32(n, seed: seed + 100);

    final oop64 = FftPlan.r2r1d(n, kind);
    final ip64 = FftPlan.r2r1d(n, kind, inPlace: true);
    final buf64 = AlignedBuffer.fromList(x64);

    final oop32 = FftPlanF32.r2r1d(n, kind);
    final ip32 = FftPlanF32.r2r1d(n, kind, inPlace: true);
    final buf32 = AlignedBufferF32.fromList(x32);

    final Float64List outOop64;
    final Float64List outIp64;
    final Float32List outOop32;
    final Float32List outIp32;
    try {
      outOop64 = oop64.executeList(x64);
      ip64.execute(buf64);
      outIp64 = buf64.toList();

      outOop32 = oop32.executeList(x32);
      ip32.execute(buf32);
      outIp32 = buf32.toList();
    } finally {
      oop64.dispose();
      ip64.dispose();
      buf64.dispose();
      oop32.dispose();
      ip32.dispose();
      buf32.dispose();
    }

    final kindName = r2rKindToOracleName(kind);
    final batch = await oracle.runBatch(<Map<String, Object?>>[
      OracleRequest.fftR2r(
        dtype: 'f64',
        shape: <int>[n],
        kinds: <String>[kindName],
        data: toDoubleList(x64),
      ),
      OracleRequest.fftR2r(
        dtype: 'f32',
        shape: <int>[n],
        kinds: <String>[kindName],
        data: toDoubleList(x32),
      ),
    ]);
    final ref64 = OracleClient.extractDoubles(batch[0]);
    final ref32 = OracleClient.extractDoubles(batch[1]);
    expectCloseList(outOop64, ref64, tol: kTolF64);
    expectCloseList(outIp64, ref64, tol: kTolF64);
    expectCloseList(outOop32, ref32, tol: kTolF32);
    expectCloseList(outIp32, ref32, tol: kTolF32);
  }

  group('Tier 1 — F15 DCT-I..IV & DST-I..IV Transforms', () {
    test(
      '[F15] 1D DCT-I (REDFT00) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dct1, n: 9, seed: 1501),
    );

    test(
      '[F15] 1D DCT-II (REDFT10) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dct2, n: 12, seed: 1502),
    );

    test(
      '[F15] 1D DCT-III (REDFT01) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dct3, n: 12, seed: 1503),
    );

    test(
      '[F15] 1D DCT-IV (REDFT11) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dct4, n: 12, seed: 1504),
    );

    test(
      '[F15] 1D DST-I (RODFT00) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dst1, n: 9, seed: 1505),
    );

    test(
      '[F15] 1D DST-II (RODFT10) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dst2, n: 12, seed: 1506),
    );

    test(
      '[F15] 1D DST-III (RODFT01) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dst3, n: 12, seed: 1507),
    );

    test(
      '[F15] 1D DST-IV (RODFT11) f64 and f32 out-of-place and in-place match oracle',
      () => verify1dR2rKind(kind: R2rKind.dst4, n: 12, seed: 1508),
    );

    test(
      '[F15] 2D R2R f64 and f32 homogeneous and mixed DCT/DST kinds match oracle',
      () async {
        const shape = <int>[6, 8];
        final x64 = realSignalF64(48, seed: 1509);
        final x32 = realSignalF32(48, seed: 1510);

        final homo64 = FftPlan.r2r2d(6, 8, R2rKind.dct2, R2rKind.dct2);
        final mix64 = FftPlan.r2r2d(6, 8, R2rKind.dct2, R2rKind.dst1);
        final homo32 = FftPlanF32.r2r2d(6, 8, R2rKind.dct2, R2rKind.dct2);
        final mix32 = FftPlanF32.r2r2d(6, 8, R2rKind.dct2, R2rKind.dst1);

        final Float64List outHomo64;
        final Float64List outMix64;
        final Float32List outHomo32;
        final Float32List outMix32;
        try {
          outHomo64 = homo64.executeList(x64);
          outMix64 = mix64.executeList(x64);
          outHomo32 = homo32.executeList(x32);
          outMix32 = mix32.executeList(x32);
        } finally {
          homo64.dispose();
          mix64.dispose();
          homo32.dispose();
          mix32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: shape,
            kinds: const <String>['dct2', 'dct2'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: shape,
            kinds: const <String>['dct2', 'dst1'],
            data: toDoubleList(x64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: shape,
            kinds: const <String>['dct2', 'dct2'],
            data: toDoubleList(x32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: shape,
            kinds: const <String>['dct2', 'dst1'],
            data: toDoubleList(x32),
          ),
        ]);

        expectCloseList(
          outHomo64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outMix64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          outHomo32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          outMix32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test('[F15] 3D and 4D ND R2R f64 and f32 match oracle', () async {
      const shape3 = <int>[4, 5, 6];
      const shape4 = <int>[2, 3, 4, 5];
      final x3f64 = realSignalF64(shapeProduct(shape3), seed: 1511);
      final x3f32 = realSignalF32(shapeProduct(shape3), seed: 1512);
      final x4f64 = realSignalF64(shapeProduct(shape4), seed: 1513);
      final x4f32 = realSignalF32(shapeProduct(shape4), seed: 1514);

      final p3f64 = FftPlan.r2r3d(
        4,
        5,
        6,
        R2rKind.dct2,
        R2rKind.dst2,
        R2rKind.dct4,
      );
      final p3f32 = FftPlanF32.r2r3d(
        4,
        5,
        6,
        R2rKind.dct2,
        R2rKind.dst2,
        R2rKind.dct4,
      );
      final p4f64 = FftPlan.r2rNd(shape4, const <R2rKind>[
        R2rKind.dct1,
        R2rKind.dct2,
        R2rKind.dst1,
        R2rKind.dst4,
      ]);
      final p4f32 = FftPlanF32.r2rNd(shape4, const <R2rKind>[
        R2rKind.dct1,
        R2rKind.dct2,
        R2rKind.dst1,
        R2rKind.dst4,
      ]);

      final Float64List o3f64;
      final Float32List o3f32;
      final Float64List o4f64;
      final Float32List o4f32;
      try {
        o3f64 = p3f64.executeList(x3f64);
        o3f32 = p3f32.executeList(x3f32);
        o4f64 = p4f64.executeList(x4f64);
        o4f32 = p4f32.executeList(x4f32);
      } finally {
        p3f64.dispose();
        p3f32.dispose();
        p4f64.dispose();
        p4f32.dispose();
      }

      final batch = await oracle.runBatch(<Map<String, Object?>>[
        OracleRequest.fftR2r(
          dtype: 'f64',
          shape: shape3,
          kinds: const <String>['dct2', 'dst2', 'dct4'],
          data: toDoubleList(x3f64),
        ),
        OracleRequest.fftR2r(
          dtype: 'f32',
          shape: shape3,
          kinds: const <String>['dct2', 'dst2', 'dct4'],
          data: toDoubleList(x3f32),
        ),
        OracleRequest.fftR2r(
          dtype: 'f64',
          shape: shape4,
          kinds: const <String>['dct1', 'dct2', 'dst1', 'dst4'],
          data: toDoubleList(x4f64),
        ),
        OracleRequest.fftR2r(
          dtype: 'f32',
          shape: shape4,
          kinds: const <String>['dct1', 'dct2', 'dst1', 'dst4'],
          data: toDoubleList(x4f32),
        ),
      ]);

      expectCloseList(
        o3f64,
        OracleClient.extractDoubles(batch[0]),
        tol: kTolF64,
      );
      expectCloseList(
        o3f32,
        OracleClient.extractDoubles(batch[1]),
        tol: kTolF32,
      );
      expectCloseList(
        o4f64,
        OracleClient.extractDoubles(batch[2]),
        tol: kTolF64,
      );
      expectCloseList(
        o4f32,
        OracleClient.extractDoubles(batch[3]),
        tol: kTolF32,
      );
    });
  });

  group('Tier 1 — F16 Batched (many) Transforms', () {
    test(
      '[F16] batched 1D manyC2c f64 forward and backward contiguous batch match oracle',
      () async {
        const shape = <int>[16];
        const howmany = 5;
        final x = complexSignalF64(16 * howmany, seed: 1601);

        final fwd = FftPlan.manyC2c(
          shape,
          howmany,
          direction: FftDirection.forward,
          idist: 16,
          odist: 16,
        );
        final bwd = FftPlan.manyC2c(
          shape,
          howmany,
          direction: FftDirection.backward,
          idist: 16,
          odist: 16,
        );
        final Float64List outFwd;
        final Float64List outBwd;
        try {
          outFwd = fwd.executeList(x);
          outBwd = bwd.executeList(outFwd);
        } finally {
          fwd.dispose();
          bwd.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(x),
            idist: 16,
            odist: 16,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: shape,
            howmany: howmany,
            direction: 'backward',
            data: toDoubleList(outFwd),
            idist: 16,
            odist: 16,
          ),
        ]);
        expectCloseList(
          outFwd,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outBwd,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F16] batched 1D manyC2c f32 forward and backward contiguous batch match oracle',
      () async {
        const shape = <int>[16];
        const howmany = 5;
        final x = complexSignalF32(16 * howmany, seed: 1602);

        final fwd = FftPlanF32.manyC2c(
          shape,
          howmany,
          direction: FftDirection.forward,
          idist: 16,
          odist: 16,
        );
        final bwd = FftPlanF32.manyC2c(
          shape,
          howmany,
          direction: FftDirection.backward,
          idist: 16,
          odist: 16,
        );
        final Float32List outFwd;
        final Float32List outBwd;
        try {
          outFwd = fwd.executeList(x);
          outBwd = bwd.executeList(outFwd);
        } finally {
          fwd.dispose();
          bwd.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(x),
            idist: 16,
            odist: 16,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: shape,
            howmany: howmany,
            direction: 'backward',
            data: toDoubleList(outFwd),
            idist: 16,
            odist: 16,
          ),
        ]);
        expectCloseList(
          outFwd,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF32,
        );
        expectCloseList(
          outBwd,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] batched 2D manyC2c f64 and f32 in-place and out-of-place match oracle',
      () async {
        const shape = <int>[4, 6];
        const howmany = 4;
        final per = shapeProduct(shape);
        final x64 = complexSignalF64(per * howmany, seed: 1603);
        final x32 = complexSignalF32(per * howmany, seed: 1604);

        final oop64 = FftPlan.manyC2c(shape, howmany, idist: per, odist: per);
        final ip64 = FftPlan.manyC2c(
          shape,
          howmany,
          idist: per,
          odist: per,
          inPlace: true,
        );
        final buf64 = AlignedBuffer.fromList(x64);

        final oop32 = FftPlanF32.manyC2c(
          shape,
          howmany,
          idist: per,
          odist: per,
        );
        final ip32 = FftPlanF32.manyC2c(
          shape,
          howmany,
          idist: per,
          odist: per,
          inPlace: true,
        );
        final buf32 = AlignedBufferF32.fromList(x32);

        final Float64List outOop64;
        final Float64List outIp64;
        final Float32List outOop32;
        final Float32List outIp32;
        try {
          outOop64 = oop64.executeList(x64);
          ip64.execute(buf64);
          outIp64 = buf64.toList();

          outOop32 = oop32.executeList(x32);
          ip32.execute(buf32);
          outIp32 = buf32.toList();
        } finally {
          oop64.dispose();
          ip64.dispose();
          buf64.dispose();
          oop32.dispose();
          ip32.dispose();
          buf32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(x64),
            idist: per,
            odist: per,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(x32),
            idist: per,
            odist: per,
          ),
        ]);
        final ref64 = OracleClient.extractDoubles(batch[0]);
        final ref32 = OracleClient.extractDoubles(batch[1]);
        expectCloseList(outOop64, ref64, tol: kTolF64);
        expectCloseList(outIp64, ref64, tol: kTolF64);
        expectCloseList(outOop32, ref32, tol: kTolF32);
        expectCloseList(outIp32, ref32, tol: kTolF32);
      },
    );

    test(
      '[F16] batched 1D and 2D manyR2c f64 out-of-place match oracle',
      () async {
        final x1d = realSignalF64(16 * 5, seed: 1605);
        final x2d = realSignalF64(4 * 6 * 3, seed: 1606);

        final p1d = FftPlan.manyR2c(const <int>[16], 5, idist: 16, odist: 9);
        final p2d = FftPlan.manyR2c(const <int>[4, 6], 3, idist: 24, odist: 16);
        final Float64List o1d;
        final Float64List o2d;
        try {
          o1d = p1d.executeList(x1d);
          o2d = p2d.executeList(x2d);
        } finally {
          p1d.dispose();
          p2d.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[16],
            howmany: 5,
            data: toDoubleList(x1d),
            idist: 16,
            odist: 9,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[4, 6],
            howmany: 3,
            data: toDoubleList(x2d),
            idist: 24,
            odist: 16,
          ),
        ]);
        expectCloseList(
          o1d,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          o2d,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F16] batched 1D and 2D manyR2c f32 out-of-place match oracle',
      () async {
        final x1d = realSignalF32(16 * 5, seed: 1607);
        final x2d = realSignalF32(4 * 6 * 3, seed: 1608);

        final p1d = FftPlanF32.manyR2c(const <int>[16], 5, idist: 16, odist: 9);
        final p2d = FftPlanF32.manyR2c(
          const <int>[4, 6],
          3,
          idist: 24,
          odist: 16,
        );
        final Float32List o1d;
        final Float32List o2d;
        try {
          o1d = p1d.executeList(x1d);
          o2d = p2d.executeList(x2d);
        } finally {
          p1d.dispose();
          p2d.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2c(
            dtype: 'f32',
            shape: const <int>[16],
            howmany: 5,
            data: toDoubleList(x1d),
            idist: 16,
            odist: 9,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f32',
            shape: const <int>[4, 6],
            howmany: 3,
            data: toDoubleList(x2d),
            idist: 24,
            odist: 16,
          ),
        ]);
        expectCloseList(
          o1d,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF32,
        );
        expectCloseList(
          o2d,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] batched 1D and 2D manyC2r f64 and f32 out-of-place match oracle',
      () async {
        final x1d64 = realSignalF64(16 * 5, seed: 1609);
        final x2d64 = realSignalF64(4 * 6 * 3, seed: 1610);
        final x1d32 = realSignalF32(16 * 5, seed: 1611);
        final x2d32 = realSignalF32(4 * 6 * 3, seed: 1612);

        final r2c1d64 = FftPlan.manyR2c(
          const <int>[16],
          5,
          idist: 16,
          odist: 9,
        );
        final c2r1d64 = FftPlan.manyC2r(
          const <int>[16],
          5,
          idist: 9,
          odist: 16,
        );
        final r2c2d64 = FftPlan.manyR2c(
          const <int>[4, 6],
          3,
          idist: 24,
          odist: 16,
        );
        final c2r2d64 = FftPlan.manyC2r(
          const <int>[4, 6],
          3,
          idist: 16,
          odist: 24,
        );

        final r2c1d32 = FftPlanF32.manyR2c(
          const <int>[16],
          5,
          idist: 16,
          odist: 9,
        );
        final c2r1d32 = FftPlanF32.manyC2r(
          const <int>[16],
          5,
          idist: 9,
          odist: 16,
        );
        final r2c2d32 = FftPlanF32.manyR2c(
          const <int>[4, 6],
          3,
          idist: 24,
          odist: 16,
        );
        final c2r2d32 = FftPlanF32.manyC2r(
          const <int>[4, 6],
          3,
          idist: 16,
          odist: 24,
        );

        final Float64List spec1d64;
        final Float64List out1d64;
        final Float64List spec2d64;
        final Float64List out2d64;
        final Float32List spec1d32;
        final Float32List out1d32;
        final Float32List spec2d32;
        final Float32List out2d32;
        try {
          spec1d64 = r2c1d64.executeList(x1d64);
          out1d64 = c2r1d64.executeList(spec1d64);
          spec2d64 = r2c2d64.executeList(x2d64);
          out2d64 = c2r2d64.executeList(spec2d64);

          spec1d32 = r2c1d32.executeList(x1d32);
          out1d32 = c2r1d32.executeList(spec1d32);
          spec2d32 = r2c2d32.executeList(x2d32);
          out2d32 = c2r2d32.executeList(spec2d32);
        } finally {
          r2c1d64.dispose();
          c2r1d64.dispose();
          r2c2d64.dispose();
          c2r2d64.dispose();
          r2c1d32.dispose();
          c2r1d32.dispose();
          r2c2d32.dispose();
          c2r2d32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2r(
            dtype: 'f64',
            shape: const <int>[16],
            howmany: 5,
            data: toDoubleList(spec1d64),
            idist: 9,
            odist: 16,
          ),
          OracleRequest.fftManyC2r(
            dtype: 'f64',
            shape: const <int>[4, 6],
            howmany: 3,
            data: toDoubleList(spec2d64),
            idist: 16,
            odist: 24,
          ),
          OracleRequest.fftManyC2r(
            dtype: 'f32',
            shape: const <int>[16],
            howmany: 5,
            data: toDoubleList(spec1d32),
            idist: 9,
            odist: 16,
          ),
          OracleRequest.fftManyC2r(
            dtype: 'f32',
            shape: const <int>[4, 6],
            howmany: 3,
            data: toDoubleList(spec2d32),
            idist: 16,
            odist: 24,
          ),
        ]);
        expectCloseList(
          out1d64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          out2d64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          out1d32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          out2d32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] batched 1D and 2D manyR2r f64 DCT-II and DST-I match oracle',
      () async {
        final x1d = realSignalF64(12 * 5, seed: 1613);
        final x2d = realSignalF64(8 * 8 * 4, seed: 1614);

        final p1d = FftPlan.manyR2r(
          const <int>[12],
          5,
          const <R2rKind>[R2rKind.dct2],
          idist: 12,
          odist: 12,
        );
        final p2d = FftPlan.manyR2r(
          const <int>[8, 8],
          4,
          const <R2rKind>[R2rKind.dst1, R2rKind.dst1],
          idist: 64,
          odist: 64,
        );
        final Float64List o1d;
        final Float64List o2d;
        try {
          o1d = p1d.executeList(x1d);
          o2d = p2d.executeList(x2d);
        } finally {
          p1d.dispose();
          p2d.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: const <int>[12],
            kinds: const <String>['dct2'],
            howmany: 5,
            data: toDoubleList(x1d),
            idist: 12,
            odist: 12,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: const <int>[8, 8],
            kinds: const <String>['dst1', 'dst1'],
            howmany: 4,
            data: toDoubleList(x2d),
            idist: 64,
            odist: 64,
          ),
        ]);
        expectCloseList(
          o1d,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          o2d,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F16] batched 1D and 2D manyR2r f32 DCT-II and DST-IV match oracle',
      () async {
        final x1d = realSignalF32(12 * 5, seed: 1615);
        final x2d = realSignalF32(8 * 8 * 4, seed: 1616);

        final p1d = FftPlanF32.manyR2r(
          const <int>[12],
          5,
          const <R2rKind>[R2rKind.dct2],
          idist: 12,
          odist: 12,
        );
        final p2d = FftPlanF32.manyR2r(
          const <int>[8, 8],
          4,
          const <R2rKind>[R2rKind.dst4, R2rKind.dst4],
          idist: 64,
          odist: 64,
        );
        final Float32List o1d;
        final Float32List o2d;
        try {
          o1d = p1d.executeList(x1d);
          o2d = p2d.executeList(x2d);
        } finally {
          p1d.dispose();
          p2d.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2r(
            dtype: 'f32',
            shape: const <int>[12],
            kinds: const <String>['dct2'],
            howmany: 5,
            data: toDoubleList(x1d),
            idist: 12,
            odist: 12,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f32',
            shape: const <int>[8, 8],
            kinds: const <String>['dst4', 'dst4'],
            howmany: 4,
            data: toDoubleList(x2d),
            idist: 64,
            odist: 64,
          ),
        ]);
        expectCloseList(
          o1d,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF32,
        );
        expectCloseList(
          o2d,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );
  });
}
