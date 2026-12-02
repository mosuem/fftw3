@Tags(['tier2'])
library;

import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 2 — F15 R2R Boundary, N=1, Prime & Round-Trip Cases', () {
    test(
      '[F15] REDFT00 (DCT-I) at N=1 throws ArgumentError or FftwException in f64, f32, ND, and one-shot dct1d',
      () {
        final expectedErr = anyOf(
          isA<ArgumentError>(),
          isA<RangeError>(),
          isA<FftwException>(),
        );
        expect(() => FftPlan.r2r1d(1, R2rKind.dct1), throwsA(expectedErr));
        expect(() => FftPlanF32.r2r1d(1, R2rKind.dct1), throwsA(expectedErr));
        expect(
          () => FftPlan.r2r2d(4, 1, R2rKind.dct2, R2rKind.dct1),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlan.r2rNd(
            const <int>[1, 5],
            const <R2rKind>[R2rKind.dct1, R2rKind.dst1],
          ),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlanF32.r2rNd(
            const <int>[5, 1],
            const <R2rKind>[R2rKind.dct2, R2rKind.dct1],
          ),
          throwsA(expectedErr),
        );
        expect(
          () => dct1d(Float64List.fromList(<double>[3.5]), kind: R2rKind.dct1),
          throwsA(expectedErr),
        );
        expect(
          () =>
              dct1dF32(Float32List.fromList(<double>[3.5]), kind: R2rKind.dct1),
          throwsA(expectedErr),
        );
      },
    );

    test(
      '[F15] all 7 other R2R kinds succeed at N=1 with exact closed-form outputs (2x, x, sqrt(2)x) and round-trips (f64 and f32)',
      () {
        const val = 3.5;
        final x64 = Float64List.fromList(<double>[val]);
        final x32 = Float32List.fromList(<double>[val]);

        for (final kind in kValidN1R2rKinds) {
          final factor = r2rN1ScaleFactor(kind);
          final invKind = inverseR2rKind(kind);
          final rtScale = r2rRoundTripScale1d(1, kind);

          final fwd64 = FftPlan.r2r1d(1, kind);
          final inv64 = FftPlan.r2r1d(1, invKind);
          final fwd32 = FftPlanF32.r2r1d(1, kind);
          final inv32 = FftPlanF32.r2r1d(1, invKind);
          try {
            final y64 = fwd64.executeList(x64);
            expectAbsCloseList(
              y64,
              <double>[factor * val],
              tol: kTolF64,
              reason: 'f64 N=1 $kind',
            );
            expectAbsCloseList(
              scaleListF64(inv64.executeList(y64), 1.0 / rtScale),
              x64,
              tol: kTolF64,
              reason: 'f64 N=1 round-trip $kind',
            );

            final y32 = fwd32.executeList(x32);
            expectAbsCloseList(
              y32,
              <double>[factor * val],
              tol: kTolF32,
              reason: 'f32 N=1 $kind',
            );
            expectAbsCloseList(
              scaleListF32(inv32.executeList(y32), 1.0 / rtScale),
              x32,
              tol: kTolF32,
              reason: 'f32 N=1 round-trip $kind',
            );
          } finally {
            fwd64.dispose();
            inv64.dispose();
            fwd32.dispose();
            inv32.dispose();
          }
        }
      },
    );

    test(
      '[F15] 1D DCT-I..IV prime lengths N=2, 3, 5, 7, 13, 17, 127 f64 and f32 match oracle',
      () async {
        const primes = <int>[2, 3, 5, 7, 13, 17, 127];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var p = 0; p < primes.length; p++) {
          final n = primes[p];
          final x64 = realSignalF64(n, seed: 4100 + p);
          final x32 = realSignalF32(n, seed: 4200 + p);
          for (final kind in kAllDctKinds) {
            final p64 = FftPlan.r2r1d(n, kind);
            final p32 = FftPlanF32.r2r1d(n, kind);
            try {
              actuals.add(p64.executeList(x64));
              tols.add(kTolF64);
              requests.add(
                OracleRequest.fftR2r(
                  dtype: 'f64',
                  shape: <int>[n],
                  kinds: <String>[r2rKindToOracleName(kind)],
                  data: toDoubleList(x64),
                ),
              );

              actuals.add(p32.executeList(x32));
              tols.add(kTolF32);
              requests.add(
                OracleRequest.fftR2r(
                  dtype: 'f32',
                  shape: <int>[n],
                  kinds: <String>[r2rKindToOracleName(kind)],
                  data: toDoubleList(x32),
                ),
              );
            } finally {
              p64.dispose();
              p32.dispose();
            }
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'DCT prime case $i',
          );
        }
      },
    );

    test(
      '[F15] 1D DST-I..IV prime lengths N=2, 3, 5, 7, 13, 17, 127 f64 and f32 match oracle',
      () async {
        const primes = <int>[2, 3, 5, 7, 13, 17, 127];
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var p = 0; p < primes.length; p++) {
          final n = primes[p];
          final x64 = realSignalF64(n, seed: 4300 + p);
          final x32 = realSignalF32(n, seed: 4400 + p);
          for (final kind in kAllDstKinds) {
            final p64 = FftPlan.r2r1d(n, kind);
            final p32 = FftPlanF32.r2r1d(n, kind);
            try {
              actuals.add(p64.executeList(x64));
              tols.add(kTolF64);
              requests.add(
                OracleRequest.fftR2r(
                  dtype: 'f64',
                  shape: <int>[n],
                  kinds: <String>[r2rKindToOracleName(kind)],
                  data: toDoubleList(x64),
                ),
              );

              actuals.add(p32.executeList(x32));
              tols.add(kTolF32);
              requests.add(
                OracleRequest.fftR2r(
                  dtype: 'f32',
                  shape: <int>[n],
                  kinds: <String>[r2rKindToOracleName(kind)],
                  data: toDoubleList(x32),
                ),
              );
            } finally {
              p64.dispose();
              p32.dispose();
            }
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'DST prime case $i',
          );
        }
      },
    );

    test(
      '[F15] 2D 3x5 and 3D 5x7x3 prime-shape mixed DCT/DST transforms f64 and f32 match oracle',
      () async {
        const s2 = <int>[3, 5];
        const s3 = <int>[5, 7, 3];
        final x2f64 = realSignalF64(15, seed: 4501);
        final x2f32 = realSignalF32(15, seed: 4502);
        final x3f64 = realSignalF64(105, seed: 4503);
        final x3f32 = realSignalF32(105, seed: 4504);

        final p2f64 = FftPlan.r2r2d(3, 5, R2rKind.dct1, R2rKind.dst3);
        final p2f32 = FftPlanF32.r2r2d(3, 5, R2rKind.dct1, R2rKind.dst3);
        final p3f64 = FftPlan.r2r3d(
          5,
          7,
          3,
          R2rKind.dct3,
          R2rKind.dst1,
          R2rKind.dct4,
        );
        final p3f32 = FftPlanF32.r2r3d(
          5,
          7,
          3,
          R2rKind.dct3,
          R2rKind.dst1,
          R2rKind.dct4,
        );

        final Float64List o2f64;
        final Float32List o2f32;
        final Float64List o3f64;
        final Float32List o3f32;
        try {
          o2f64 = p2f64.executeList(x2f64);
          o2f32 = p2f32.executeList(x2f32);
          o3f64 = p3f64.executeList(x3f64);
          o3f32 = p3f32.executeList(x3f32);
        } finally {
          p2f64.dispose();
          p2f32.dispose();
          p3f64.dispose();
          p3f32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: s2,
            kinds: const <String>['dct1', 'dst3'],
            data: toDoubleList(x2f64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: s2,
            kinds: const <String>['dct1', 'dst3'],
            data: toDoubleList(x2f32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: s3,
            kinds: const <String>['dct3', 'dst1', 'dct4'],
            data: toDoubleList(x3f64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: s3,
            kinds: const <String>['dct3', 'dst1', 'dct4'],
            data: toDoubleList(x3f32),
          ),
        ]);
        expectCloseList(
          o2f64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          o2f32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
        expectCloseList(
          o3f64,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          o3f32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F15] R2R rejects zero/negative dimensions, empty shape, and shape/kinds length mismatch',
      () {
        final expectedErr = anyOf(
          isA<ArgumentError>(),
          isA<RangeError>(),
          isA<FftwException>(),
        );
        expect(() => FftPlan.r2r1d(0, R2rKind.dct2), throwsA(expectedErr));
        expect(() => FftPlan.r2r1d(-3, R2rKind.dst2), throwsA(expectedErr));
        expect(
          () => FftPlan.r2rNd(const <int>[], const <R2rKind>[]),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlan.r2rNd(const <int>[4, 5], const <R2rKind>[R2rKind.dct2]),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlan.r2rNd(
            const <int>[4, 0],
            const <R2rKind>[R2rKind.dct2, R2rKind.dct2],
          ),
          throwsA(expectedErr),
        );

        expect(() => FftPlanF32.r2r1d(0, R2rKind.dct2), throwsA(expectedErr));
        expect(
          () => FftPlanF32.r2rNd(
            const <int>[4, 5],
            const <R2rKind>[R2rKind.dct2, R2rKind.dct2, R2rKind.dct2],
          ),
          throwsA(expectedErr),
        );
      },
    );

    test(
      '[F15] R2R degenerate signals: all-zeros and constant-signal DC compaction on DCT-I (2*(N-1)*c) and DCT-II (2*N*c)',
      () {
        const c = 2.5;
        for (final n in const <int>[5, 8]) {
          final zeros64 = Float64List(n);
          final const64 = constantSignalF64(n, c);
          final const32 = constantSignalF32(n, c);

          final dct1f64 = FftPlan.r2r1d(n, R2rKind.dct1);
          final dct2f64 = FftPlan.r2r1d(n, R2rKind.dct2);
          final dct1f32 = FftPlanF32.r2r1d(n, R2rKind.dct1);
          final dct2f32 = FftPlanF32.r2r1d(n, R2rKind.dct2);
          try {
            expectAbsCloseList(
              dct1f64.executeList(zeros64),
              zeros64,
              tol: kTolF64,
            );
            expectAbsCloseList(
              dct2f64.executeList(zeros64),
              zeros64,
              tol: kTolF64,
            );

            final expDct1 = impulseRealF64(
              n,
              index: 0,
              amplitude: 2.0 * (n - 1) * c,
            );
            final expDct2 = impulseRealF64(n, index: 0, amplitude: 2.0 * n * c);
            expectAbsCloseList(
              dct1f64.executeList(const64),
              expDct1,
              tol: kTolF64,
            );
            expectAbsCloseList(
              dct2f64.executeList(const64),
              expDct2,
              tol: kTolF64,
            );
            expectAbsCloseList(
              dct1f32.executeList(const32),
              expDct1,
              tol: kTolF32,
            );
            expectAbsCloseList(
              dct2f32.executeList(const32),
              expDct2,
              tol: kTolF32,
            );
          } finally {
            dct1f64.dispose();
            dct2f64.dispose();
            dct1f32.dispose();
            dct2f32.dispose();
          }
        }
      },
    );

    test(
      '[F15] all 8 R2R kinds verify exact unnormalized round-trip scaling (2*(N-1), 2*N, 2*(N+1)) on prime N=7 and even N=8',
      () {
        for (final n in const <int>[7, 8]) {
          final x64 = realSignalF64(n, seed: 4550 + n);
          final x32 = realSignalF32(n, seed: 4560 + n);
          for (final kind in kAllDctDstKinds) {
            final inv = inverseR2rKind(kind);
            final scale = r2rRoundTripScale1d(n, kind);

            final f64 = FftPlan.r2r1d(n, kind);
            final b64 = FftPlan.r2r1d(n, inv);
            final f32 = FftPlanF32.r2r1d(n, kind);
            final b32 = FftPlanF32.r2r1d(n, inv);
            try {
              final rt64 = scaleListF64(
                b64.executeList(f64.executeList(x64)),
                1.0 / scale,
              );
              final rt32 = scaleListF32(
                b32.executeList(f32.executeList(x32)),
                1.0 / scale,
              );
              expectAbsCloseList(
                rt64,
                x64,
                tol: kTolF64,
                reason: 'f64 R2R round-trip N=$n $kind',
              );
              expectAbsCloseList(
                rt32,
                x32,
                tol: kTolF32,
                reason: 'f32 R2R round-trip N=$n $kind',
              );
            } finally {
              f64.dispose();
              b64.dispose();
              f32.dispose();
              b32.dispose();
            }
          }
        }
      },
    );

    test(
      '[F15] 2D R2R separable round-trip scaling product (DCT-I x DST-I = 4*(M-1)*(N+1)) on 5x7 (f64 and f32)',
      () {
        const m = 5;
        const n = 7;
        final expectedScale = r2rRoundTripScale(
          const <int>[m, n],
          const <R2rKind>[R2rKind.dct1, R2rKind.dst1],
        );
        expect(expectedScale, equals(4 * (m - 1) * (n + 1)));

        final x64 = realSignalF64(m * n, seed: 4570);
        final x32 = realSignalF32(m * n, seed: 4571);
        final p64 = FftPlan.r2r2d(m, n, R2rKind.dct1, R2rKind.dst1);
        final p32 = FftPlanF32.r2r2d(m, n, R2rKind.dct1, R2rKind.dst1);
        try {
          final rt64 = scaleListF64(
            p64.executeList(p64.executeList(x64)),
            1.0 / expectedScale,
          );
          final rt32 = scaleListF32(
            p32.executeList(p32.executeList(x32)),
            1.0 / expectedScale,
          );
          expectAbsCloseList(rt64, x64, tol: kTolF64);
          expectAbsCloseList(rt32, x32, tol: kTolF32);
        } finally {
          p64.dispose();
          p32.dispose();
        }
      },
    );

    test(
      '[F15] 1D DCT-I minimum valid length N=2 f64 and f32 exact closed-form (x0+x1, x0-x1) and round-trip scale 2',
      () {
        const x0 = 1.75;
        const x1 = -0.625;
        final x64 = Float64List.fromList(<double>[x0, x1]);
        final x32 = Float32List.fromList(<double>[x0, x1]);
        final expected = <double>[x0 + x1, x0 - x1];

        final p64 = FftPlan.r2r1d(2, R2rKind.dct1);
        final p32 = FftPlanF32.r2r1d(2, R2rKind.dct1);
        try {
          final y64 = p64.executeList(x64);
          expectAbsCloseList(y64, expected, tol: kTolF64);
          expectAbsCloseList(
            scaleListF64(p64.executeList(y64), 0.5),
            x64,
            tol: kTolF64,
          );

          final y32 = p32.executeList(x32);
          expectAbsCloseList(y32, expected, tol: kTolF32);
          expectAbsCloseList(
            scaleListF32(p32.executeList(y32), 0.5),
            x32,
            tol: kTolF32,
          );
        } finally {
          p64.dispose();
          p32.dispose();
        }
      },
    );
  });

  group('Tier 2 — F16 Batched (many) Strides, Embeds, Padding & Edge Cases', () {
    test(
      '[F16] manyC2c with non-unit istride=2 and ostride=3 preserves untouched output sentinel slots (f64 and f32)',
      () async {
        const shape = <int>[5];
        const howmany = 3;
        const istride = 2;
        const idist = 12;
        const ostride = 3;
        const odist = 18;
        final inLen = manyMinBufferLength(
          shape,
          howmany,
          stride: istride,
          dist: idist,
        );
        final outLen = manyMinBufferLength(
          shape,
          howmany,
          stride: ostride,
          dist: odist,
        );
        final outActive = manyActiveIndices(
          shape,
          howmany,
          stride: ostride,
          dist: odist,
        );
        final outActiveSet = outActive.toSet();

        final logical64 = complexSignalF64(5 * howmany, seed: 4601);
        final inPack64 = packManyComplexF64(
          logical64,
          shape,
          howmany,
          stride: istride,
          dist: idist,
          bufferComplexLength: inLen,
        );
        final logical32 = complexSignalF32(5 * howmany, seed: 4602);
        final inPack32 = packManyComplexF32(
          logical32,
          shape,
          howmany,
          stride: istride,
          dist: idist,
          bufferComplexLength: inLen,
        );

        final p64 = FftPlan.manyC2c(
          shape,
          howmany,
          istride: istride,
          idist: idist,
          ostride: ostride,
          odist: odist,
        );
        final inBuf64 = AlignedBuffer.fromList(inPack64);
        final outBuf64 = AlignedBuffer.complex(outLen);
        final outView64 = outBuf64.asTypedList();
        for (var k = 0; k < outLen; k++) {
          outView64[2 * k] = kStrideSentinelRe;
          outView64[2 * k + 1] = kStrideSentinelIm;
        }

        final p32 = FftPlanF32.manyC2c(
          shape,
          howmany,
          istride: istride,
          idist: idist,
          ostride: ostride,
          odist: odist,
        );
        final inBuf32 = AlignedBufferF32.fromList(inPack32);
        final outBuf32 = AlignedBufferF32.complex(outLen);
        final outView32 = outBuf32.asTypedList();
        for (var k = 0; k < outLen; k++) {
          outView32[2 * k] = kStrideSentinelRe;
          outView32[2 * k + 1] = kStrideSentinelIm;
        }

        final Float64List actual64;
        final Float32List actual32;
        try {
          p64.execute(inBuf64, outBuf64);
          actual64 = outBuf64.toList();
          p32.execute(inBuf32, outBuf32);
          actual32 = outBuf32.toList();
        } finally {
          p64.dispose();
          inBuf64.dispose();
          outBuf64.dispose();
          p32.dispose();
          inBuf32.dispose();
          outBuf32.dispose();
        }

        expectUntouchedComplexSentinels(actual64, outActiveSet);
        expectUntouchedComplexSentinels(actual32, outActiveSet);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(inPack64),
            istride: istride,
            idist: idist,
            ostride: ostride,
            odist: odist,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(inPack32),
            istride: istride,
            idist: idist,
            ostride: ostride,
            odist: odist,
          ),
        ]);

        expectManyActiveClose(
          actual64,
          OracleClient.extractDoubles(batch[0]),
          outActive,
          isComplex: true,
          tol: kTolF64,
        );
        expectManyActiveClose(
          actual32,
          OracleClient.extractDoubles(batch[1]),
          outActive,
          isComplex: true,
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] 2D manyC2c with custom inembed=[4,6] and onembed=[5,7] on logical 3x5 matches oracle (f64 and f32)',
      () async {
        const shape = <int>[3, 5];
        const inembed = <int>[4, 6];
        const onembed = <int>[5, 7];
        const howmany = 2;
        const idist = 24;
        const odist = 35;

        final outActive = manyActiveIndices(
          shape,
          howmany,
          dist: odist,
          embed: onembed,
        );
        final outActiveSet = outActive.toSet();

        final inPack64 = packManyComplexF64(
          complexSignalF64(15 * howmany, seed: 4603),
          shape,
          howmany,
          dist: idist,
          embed: inembed,
          bufferComplexLength: howmany * idist,
        );
        final inPack32 = packManyComplexF32(
          complexSignalF32(15 * howmany, seed: 4604),
          shape,
          howmany,
          dist: idist,
          embed: inembed,
          bufferComplexLength: howmany * idist,
        );

        final p64 = FftPlan.manyC2c(
          shape,
          howmany,
          inembed: inembed,
          onembed: onembed,
          idist: idist,
          odist: odist,
        );
        final inBuf64 = AlignedBuffer.fromList(inPack64);
        final outBuf64 = AlignedBuffer.complex(howmany * odist);
        final v64 = outBuf64.asTypedList();
        for (var k = 0; k < howmany * odist; k++) {
          v64[2 * k] = kStrideSentinelRe;
          v64[2 * k + 1] = kStrideSentinelIm;
        }

        final p32 = FftPlanF32.manyC2c(
          shape,
          howmany,
          inembed: inembed,
          onembed: onembed,
          idist: idist,
          odist: odist,
        );
        final inBuf32 = AlignedBufferF32.fromList(inPack32);
        final outBuf32 = AlignedBufferF32.complex(howmany * odist);
        final v32 = outBuf32.asTypedList();
        for (var k = 0; k < howmany * odist; k++) {
          v32[2 * k] = kStrideSentinelRe;
          v32[2 * k + 1] = kStrideSentinelIm;
        }

        final Float64List actual64;
        final Float32List actual32;
        try {
          p64.execute(inBuf64, outBuf64);
          actual64 = outBuf64.toList();
          p32.execute(inBuf32, outBuf32);
          actual32 = outBuf32.toList();
        } finally {
          p64.dispose();
          inBuf64.dispose();
          outBuf64.dispose();
          p32.dispose();
          inBuf32.dispose();
          outBuf32.dispose();
        }

        expectUntouchedComplexSentinels(actual64, outActiveSet);
        expectUntouchedComplexSentinels(actual32, outActiveSet);

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2c(
            dtype: 'f64',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(inPack64),
            inembed: inembed,
            onembed: onembed,
            idist: idist,
            odist: odist,
          ),
          OracleRequest.fftManyC2c(
            dtype: 'f32',
            shape: shape,
            howmany: howmany,
            direction: 'forward',
            data: toDoubleList(inPack32),
            inembed: inembed,
            onembed: onembed,
            idist: idist,
            odist: odist,
          ),
        ]);

        expectManyActiveClose(
          actual64,
          OracleClient.extractDoubles(batch[0]),
          outActive,
          isComplex: true,
          tol: kTolF64,
        );
        expectManyActiveClose(
          actual32,
          OracleClient.extractDoubles(batch[1]),
          outActive,
          isComplex: true,
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] padded in-place manyR2c and manyC2r (1D N=7 and 2D 4x5) ignore 999.0 pad sentinels and round-trip cleanly (f64 and f32)',
      () async {
        // 1D: shape=[7], howmany=3 -> real inembed=[8], idist=8; complex onembed=[4], odist=4.
        // 2D: shape=[4,5], howmany=3 -> real inembed=[4,6], idist=24; complex onembed=[4,3], odist=12.
        const howmany = 3;
        final r1dLogical64 = realSignalF64(7 * howmany, seed: 4605);
        final r1dPack64 = packManyRealF64(
          r1dLogical64,
          const <int>[7],
          howmany,
          dist: 8,
          embed: const <int>[8],
          bufferLength: howmany * 8,
          sentinel: kPadSentinel,
        );
        final r2dLogical64 = realSignalF64(20 * howmany, seed: 4606);
        final r2dPack64 = packManyRealF64(
          r2dLogical64,
          const <int>[4, 5],
          howmany,
          dist: 24,
          embed: const <int>[4, 6],
          bufferLength: howmany * 24,
          sentinel: kPadSentinel,
        );
        final r2dLogical32 = realSignalF32(20 * howmany, seed: 4607);
        final r2dPack32 = packManyRealF32(
          r2dLogical32,
          const <int>[4, 5],
          howmany,
          dist: 24,
          embed: const <int>[4, 6],
          bufferLength: howmany * 24,
          sentinel: kPadSentinel,
        );

        final r2c1d64 = FftPlan.manyR2c(
          const <int>[7],
          howmany,
          inembed: const <int>[8],
          onembed: const <int>[4],
          idist: 8,
          odist: 4,
          inPlace: true,
        );
        final c2r1d64 = FftPlan.manyC2r(
          const <int>[7],
          howmany,
          inembed: const <int>[4],
          onembed: const <int>[8],
          idist: 4,
          odist: 8,
          inPlace: true,
        );
        final buf1d64 = AlignedBuffer.fromList(r1dPack64);

        final r2c2d64 = FftPlan.manyR2c(
          const <int>[4, 5],
          howmany,
          inembed: const <int>[4, 6],
          onembed: const <int>[4, 3],
          idist: 24,
          odist: 12,
          inPlace: true,
        );
        final c2r2d64 = FftPlan.manyC2r(
          const <int>[4, 5],
          howmany,
          inembed: const <int>[4, 3],
          onembed: const <int>[4, 6],
          idist: 12,
          odist: 24,
          inPlace: true,
        );
        final buf2d64 = AlignedBuffer.fromList(r2dPack64);

        final r2c2d32 = FftPlanF32.manyR2c(
          const <int>[4, 5],
          howmany,
          inembed: const <int>[4, 6],
          onembed: const <int>[4, 3],
          idist: 24,
          odist: 12,
          inPlace: true,
        );
        final c2r2d32 = FftPlanF32.manyC2r(
          const <int>[4, 5],
          howmany,
          inembed: const <int>[4, 3],
          onembed: const <int>[4, 6],
          idist: 12,
          odist: 24,
          inPlace: true,
        );
        final buf2d32 = AlignedBufferF32.fromList(r2dPack32);

        final Float64List spec1d64;
        final Float64List back1d64;
        final Float64List spec2d64;
        final Float64List back2d64;
        final Float32List spec2d32;
        final Float32List back2d32;
        try {
          r2c1d64.execute(buf1d64);
          spec1d64 = buf1d64.toList();
          c2r1d64.execute(buf1d64);
          back1d64 = buf1d64.toList();

          r2c2d64.execute(buf2d64);
          spec2d64 = buf2d64.toList();
          c2r2d64.execute(buf2d64);
          back2d64 = buf2d64.toList();

          r2c2d32.execute(buf2d32);
          spec2d32 = buf2d32.toList();
          c2r2d32.execute(buf2d32);
          back2d32 = buf2d32.toList();
        } finally {
          r2c1d64.dispose();
          c2r1d64.dispose();
          buf1d64.dispose();
          r2c2d64.dispose();
          c2r2d64.dispose();
          buf2d64.dispose();
          r2c2d32.dispose();
          c2r2d32.dispose();
          buf2d32.dispose();
        }

        final active1dReal = manyActiveIndices(
          const <int>[7],
          howmany,
          dist: 8,
          embed: const <int>[8],
        );
        final active2dReal = manyActiveIndices(
          const <int>[4, 5],
          howmany,
          dist: 24,
          embed: const <int>[4, 6],
        );

        expectAbsCloseList(
          scaleListF64(extractManyReal(back1d64, active1dReal), 1.0 / 7.0),
          r1dLogical64,
          tol: kTolF64,
        );
        expectAbsCloseList(
          scaleListF64(extractManyReal(back2d64, active2dReal), 1.0 / 20.0),
          r2dLogical64,
          tol: kTolF64,
        );
        expectAbsCloseList(
          scaleListF32(extractManyReal(back2d32, active2dReal), 1.0 / 20.0),
          r2dLogical32,
          tol: kTolF32,
        );

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[7],
            howmany: howmany,
            data: toDoubleList(r1dPack64),
            inembed: const <int>[8],
            onembed: const <int>[4],
            idist: 8,
            odist: 4,
            inPlace: true,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[4, 5],
            howmany: howmany,
            data: toDoubleList(r2dPack64),
            inembed: const <int>[4, 6],
            onembed: const <int>[4, 3],
            idist: 24,
            odist: 12,
            inPlace: true,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f32',
            shape: const <int>[4, 5],
            howmany: howmany,
            data: toDoubleList(r2dPack32),
            inembed: const <int>[4, 6],
            onembed: const <int>[4, 3],
            idist: 24,
            odist: 12,
            inPlace: true,
          ),
        ]);
        expectCloseList(
          spec1d64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          spec2d64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          spec2d32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] batched many transforms with degenerate howmany=1 match single-transform plans across C2C, R2C, C2R, R2R (f64 and f32)',
      () {
        const n = 13;
        final c64 = complexSignalF64(n, seed: 4610);
        final r64 = realSignalF64(n, seed: 4611);
        final c32 = complexSignalF32(n, seed: 4612);
        final r32 = realSignalF32(n, seed: 4613);

        final sC64 = FftPlan.c2c1d(n);
        final mC64 = FftPlan.manyC2c(const <int>[n], 1);
        final sR64 = FftPlan.r2c1d(n);
        final mR64 = FftPlan.manyR2c(const <int>[n], 1);
        final sCr64 = FftPlan.c2r1d(n);
        final mCr64 = FftPlan.manyC2r(const <int>[n], 1);
        final sRr64 = FftPlan.r2r1d(n, R2rKind.dct2);
        final mRr64 = FftPlan.manyR2r(
          const <int>[n],
          1,
          const <R2rKind>[R2rKind.dct2],
        );

        final sC32 = FftPlanF32.c2c1d(n);
        final mC32 = FftPlanF32.manyC2c(const <int>[n], 1);
        final sR32 = FftPlanF32.r2c1d(n);
        final mR32 = FftPlanF32.manyR2c(const <int>[n], 1);
        final sCr32 = FftPlanF32.c2r1d(n);
        final mCr32 = FftPlanF32.manyC2r(const <int>[n], 1);
        final sRr32 = FftPlanF32.r2r1d(n, R2rKind.dst2);
        final mRr32 = FftPlanF32.manyR2r(
          const <int>[n],
          1,
          const <R2rKind>[R2rKind.dst2],
        );

        try {
          expectCloseList(
            mC64.executeList(c64),
            sC64.executeList(c64),
            tol: kParityTolF64,
          );
          final spec64 = sR64.executeList(r64);
          expectCloseList(mR64.executeList(r64), spec64, tol: kParityTolF64);
          expectCloseList(
            mCr64.executeList(spec64),
            sCr64.executeList(spec64),
            tol: kParityTolF64,
          );
          expectCloseList(
            mRr64.executeList(r64),
            sRr64.executeList(r64),
            tol: kParityTolF64,
          );

          expectCloseList(
            mC32.executeList(c32),
            sC32.executeList(c32),
            tol: kParityTolF32,
          );
          final spec32 = sR32.executeList(r32);
          expectCloseList(mR32.executeList(r32), spec32, tol: kParityTolF32);
          expectCloseList(
            mCr32.executeList(spec32),
            sCr32.executeList(spec32),
            tol: kParityTolF32,
          );
          expectCloseList(
            mRr32.executeList(r32),
            sRr32.executeList(r32),
            tol: kParityTolF32,
          );
        } finally {
          sC64.dispose();
          mC64.dispose();
          sR64.dispose();
          mR64.dispose();
          sCr64.dispose();
          mCr64.dispose();
          sRr64.dispose();
          mRr64.dispose();
          sC32.dispose();
          mC32.dispose();
          sR32.dispose();
          mR32.dispose();
          sCr32.dispose();
          mCr32.dispose();
          sRr32.dispose();
          mRr32.dispose();
        }
      },
    );

    test(
      '[F16] batched manyC2c, manyR2c, manyC2r, manyR2r on prime shapes N=7, 13, 17 and 2D 3x5 match oracle (f64 and f32)',
      () async {
        const shapes = <List<int>>[
          <int>[7],
          <int>[13],
          <int>[17],
          <int>[3, 5],
        ];
        const howmany = 3;
        final actuals = <List<double>>[];
        final tols = <double>[];
        final requests = <Map<String, Object?>>[];

        for (var i = 0; i < shapes.length; i++) {
          final shape = shapes[i];
          final n = shapeProduct(shape);
          final cCount = r2cComplexCount(shape);
          final kinds = List<R2rKind>.filled(shape.length, R2rKind.dct2);
          final kindNames = List<String>.filled(shape.length, 'dct2');

          final c64 = complexSignalF64(n * howmany, seed: 4620 + i);
          final r64 = realSignalF64(n * howmany, seed: 4630 + i);
          final c32 = complexSignalF32(n * howmany, seed: 4640 + i);
          final r32 = realSignalF32(n * howmany, seed: 4650 + i);

          final mc64 = FftPlan.manyC2c(shape, howmany, idist: n, odist: n);
          final mr64 = FftPlan.manyR2c(shape, howmany, idist: n, odist: cCount);
          final mcr64 = FftPlan.manyC2r(
            shape,
            howmany,
            idist: cCount,
            odist: n,
          );
          final mrr64 = FftPlan.manyR2r(
            shape,
            howmany,
            kinds,
            idist: n,
            odist: n,
          );

          final mc32 = FftPlanF32.manyC2c(shape, howmany, idist: n, odist: n);
          final mr32 = FftPlanF32.manyR2c(
            shape,
            howmany,
            idist: n,
            odist: cCount,
          );
          final mcr32 = FftPlanF32.manyC2r(
            shape,
            howmany,
            idist: cCount,
            odist: n,
          );
          final mrr32 = FftPlanF32.manyR2r(
            shape,
            howmany,
            kinds,
            idist: n,
            odist: n,
          );

          try {
            final oc64 = mc64.executeList(c64);
            final or64 = mr64.executeList(r64);
            final ocr64 = mcr64.executeList(or64);
            final orr64 = mrr64.executeList(r64);

            final oc32 = mc32.executeList(c32);
            final or32 = mr32.executeList(r32);
            final ocr32 = mcr32.executeList(or32);
            final orr32 = mrr32.executeList(r32);

            actuals.addAll(<List<double>>[
              oc64,
              or64,
              ocr64,
              orr64,
              oc32,
              or32,
              ocr32,
              orr32,
            ]);
            tols.addAll(<double>[
              kTolF64,
              kTolF64,
              kTolF64,
              kTolF64,
              kTolF32,
              kTolF32,
              kTolF32,
              kTolF32,
            ]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftManyC2c(
                dtype: 'f64',
                shape: shape,
                howmany: howmany,
                direction: 'forward',
                data: toDoubleList(c64),
                idist: n,
                odist: n,
              ),
              OracleRequest.fftManyR2c(
                dtype: 'f64',
                shape: shape,
                howmany: howmany,
                data: toDoubleList(r64),
                idist: n,
                odist: cCount,
              ),
              OracleRequest.fftManyC2r(
                dtype: 'f64',
                shape: shape,
                howmany: howmany,
                data: toDoubleList(or64),
                idist: cCount,
                odist: n,
              ),
              OracleRequest.fftManyR2r(
                dtype: 'f64',
                shape: shape,
                kinds: kindNames,
                howmany: howmany,
                data: toDoubleList(r64),
                idist: n,
                odist: n,
              ),
              OracleRequest.fftManyC2c(
                dtype: 'f32',
                shape: shape,
                howmany: howmany,
                direction: 'forward',
                data: toDoubleList(c32),
                idist: n,
                odist: n,
              ),
              OracleRequest.fftManyR2c(
                dtype: 'f32',
                shape: shape,
                howmany: howmany,
                data: toDoubleList(r32),
                idist: n,
                odist: cCount,
              ),
              OracleRequest.fftManyC2r(
                dtype: 'f32',
                shape: shape,
                howmany: howmany,
                data: toDoubleList(or32),
                idist: cCount,
                odist: n,
              ),
              OracleRequest.fftManyR2r(
                dtype: 'f32',
                shape: shape,
                kinds: kindNames,
                howmany: howmany,
                data: toDoubleList(r32),
                idist: n,
                odist: n,
              ),
            ]);
          } finally {
            mc64.dispose();
            mr64.dispose();
            mcr64.dispose();
            mrr64.dispose();
            mc32.dispose();
            mr32.dispose();
            mcr32.dispose();
            mrr32.dispose();
          }
        }

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actuals.length; i++) {
          expectCloseList(
            actuals[i],
            OracleClient.extractDoubles(batch[i]),
            tol: tols[i],
            reason: 'many prime case $i',
          );
        }
      },
    );

    test(
      '[F16] batched many planners reject invalid howmany<=0, stride<=0, n<=0, empty shape, and embed rank mismatch',
      () {
        final expectedErr = anyOf(
          isA<ArgumentError>(),
          isA<RangeError>(),
          isA<FftwException>(),
        );
        expect(() => FftPlan.manyC2c(const <int>[8], 0), throwsA(expectedErr));
        expect(() => FftPlan.manyC2c(const <int>[8], -2), throwsA(expectedErr));
        expect(
          () => FftPlan.manyC2c(const <int>[8], 2, istride: 0),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlan.manyC2c(const <int>[8], 2, ostride: -1),
          throwsA(expectedErr),
        );
        expect(() => FftPlan.manyC2c(const <int>[0], 2), throwsA(expectedErr));
        expect(() => FftPlan.manyC2c(const <int>[], 2), throwsA(expectedErr));
        expect(
          () => FftPlan.manyC2c(const <int>[4, 5], 2, inembed: const <int>[4]),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlan.manyR2r(
            const <int>[4, 5],
            2,
            const <R2rKind>[R2rKind.dct2],
          ),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlanF32.manyR2c(const <int>[8], -1),
          throwsA(expectedErr),
        );
        expect(
          () => FftPlanF32.manyC2r(
            const <int>[4, 5],
            2,
            onembed: const <int>[4, 5, 6],
          ),
          throwsA(expectedErr),
        );
      },
    );

    test(
      '[F16] channel-interleaved manyR2c (istride=4, idist=1) and strided manyR2r (istride=3, ostride=2) match oracle (f64 and f32)',
      () async {
        // Interleaved 4-channel 1D real signal of length 13:
        // sample[t, ch] = buf[t * 4 + ch] => istride=4, idist=1, ostride=1, odist=7.
        final inter64 = realSignalF64(4 * 13, seed: 4660);
        final inter32 = realSignalF32(4 * 13, seed: 4661);

        final mr64 = FftPlan.manyR2c(
          const <int>[13],
          4,
          istride: 4,
          idist: 1,
          ostride: 1,
          odist: 7,
        );
        final mr32 = FftPlanF32.manyR2c(
          const <int>[13],
          4,
          istride: 4,
          idist: 1,
          ostride: 1,
          odist: 7,
        );

        // Strided 1D R2R: howmany=3, shape=[6], istride=3, idist=18, ostride=2, odist=12.
        const r2rShape = <int>[6];
        const r2rHowmany = 3;
        final r2rIn64 = packManyRealF64(
          realSignalF64(6 * r2rHowmany, seed: 4662),
          r2rShape,
          r2rHowmany,
          stride: 3,
          dist: 18,
          bufferLength: 54,
        );
        final r2rIn32 = packManyRealF32(
          realSignalF32(6 * r2rHowmany, seed: 4663),
          r2rShape,
          r2rHowmany,
          stride: 3,
          dist: 18,
          bufferLength: 54,
        );
        final r2rOutActive = manyActiveIndices(
          r2rShape,
          r2rHowmany,
          stride: 2,
          dist: 12,
        );

        final rr64 = FftPlan.manyR2r(
          r2rShape,
          r2rHowmany,
          const <R2rKind>[R2rKind.dct2],
          istride: 3,
          idist: 18,
          ostride: 2,
          odist: 12,
        );
        final rr32 = FftPlanF32.manyR2r(
          r2rShape,
          r2rHowmany,
          const <R2rKind>[R2rKind.dct2],
          istride: 3,
          idist: 18,
          ostride: 2,
          odist: 12,
        );

        final rrInBuf64 = AlignedBuffer.fromList(r2rIn64);
        final rrOutBuf64 = AlignedBuffer(36);
        rrOutBuf64.asTypedList().fillRange(0, 36, kStrideSentinelRe);
        final rrInBuf32 = AlignedBufferF32.fromList(r2rIn32);
        final rrOutBuf32 = AlignedBufferF32(36);
        rrOutBuf32.asTypedList().fillRange(0, 36, kStrideSentinelRe);

        final Float64List outInter64;
        final Float32List outInter32;
        final Float64List outRr64;
        final Float32List outRr32;
        try {
          outInter64 = mr64.executeList(inter64);
          outInter32 = mr32.executeList(inter32);
          rr64.execute(rrInBuf64, rrOutBuf64);
          outRr64 = rrOutBuf64.toList();
          rr32.execute(rrInBuf32, rrOutBuf32);
          outRr32 = rrOutBuf32.toList();
        } finally {
          mr64.dispose();
          mr32.dispose();
          rr64.dispose();
          rr32.dispose();
          rrInBuf64.dispose();
          rrOutBuf64.dispose();
          rrInBuf32.dispose();
          rrOutBuf32.dispose();
        }

        expectUntouchedRealSentinels(
          outRr64,
          r2rOutActive.toSet(),
          kStrideSentinelRe,
        );
        expectUntouchedRealSentinels(
          outRr32,
          r2rOutActive.toSet(),
          kStrideSentinelRe,
        );

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[13],
            howmany: 4,
            data: toDoubleList(inter64),
            istride: 4,
            idist: 1,
            ostride: 1,
            odist: 7,
          ),
          OracleRequest.fftManyR2c(
            dtype: 'f32',
            shape: const <int>[13],
            howmany: 4,
            data: toDoubleList(inter32),
            istride: 4,
            idist: 1,
            ostride: 1,
            odist: 7,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: r2rShape,
            kinds: const <String>['dct2'],
            howmany: r2rHowmany,
            data: toDoubleList(r2rIn64),
            istride: 3,
            idist: 18,
            ostride: 2,
            odist: 12,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f32',
            shape: r2rShape,
            kinds: const <String>['dct2'],
            howmany: r2rHowmany,
            data: toDoubleList(r2rIn32),
            istride: 3,
            idist: 18,
            ostride: 2,
            odist: 12,
          ),
        ]);

        expectCloseList(
          outInter64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outInter32,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
        expectManyActiveClose(
          outRr64,
          OracleClient.extractDoubles(batch[2]),
          r2rOutActive,
          isComplex: false,
          tol: kTolF64,
        );
        expectManyActiveClose(
          outRr32,
          OracleClient.extractDoubles(batch[3]),
          r2rOutActive,
          isComplex: false,
          tol: kTolF32,
        );
      },
    );

    test(
      '[F16] 2D out-of-place manyC2r with preserveInput: true leaves complex batch input bit-for-bit unmodified (howmany=3, 4x5, f64 & f32)',
      () async {
        const shape = <int>[4, 5];
        const howmany = 3;
        const rDist = 20;
        const cDist = 12;

        final x64 = realSignalF64(rDist * howmany, seed: 4670);
        final x32 = realSignalF32(rDist * howmany, seed: 4671);

        FftPlan? r2c64;
        FftPlan? c2r64;
        AlignedBuffer? inBuf64;
        AlignedBuffer? outBuf64;
        FftPlanF32? r2c32;
        FftPlanF32? c2r32;
        AlignedBufferF32? inBuf32;
        AlignedBufferF32? outBuf32;

        final Float64List specSnap64;
        final Float32List specSnap32;
        final Float64List out64;
        final Float32List out32;
        try {
          r2c64 = FftPlan.manyR2c(shape, howmany, idist: rDist, odist: cDist);
          c2r64 = FftPlan.manyC2r(
            shape,
            howmany,
            preserveInput: true,
            idist: cDist,
            odist: rDist,
          );
          final spec64 = r2c64.executeList(x64);
          specSnap64 = Float64List.fromList(spec64);
          inBuf64 = AlignedBuffer.fromList(spec64);
          outBuf64 = AlignedBuffer(rDist * howmany);
          c2r64.execute(inBuf64, outBuf64);
          expectBitwiseEqualF64(inBuf64.toList(), specSnap64);
          out64 = outBuf64.toList();

          r2c32 = FftPlanF32.manyR2c(
            shape,
            howmany,
            idist: rDist,
            odist: cDist,
          );
          c2r32 = FftPlanF32.manyC2r(
            shape,
            howmany,
            preserveInput: true,
            idist: cDist,
            odist: rDist,
          );
          final spec32 = r2c32.executeList(x32);
          specSnap32 = Float32List.fromList(spec32);
          inBuf32 = AlignedBufferF32.fromList(spec32);
          outBuf32 = AlignedBufferF32(rDist * howmany);
          c2r32.execute(inBuf32, outBuf32);
          expectBitwiseEqualF32(inBuf32.toList(), specSnap32);
          out32 = outBuf32.toList();
        } finally {
          r2c64?.dispose();
          c2r64?.dispose();
          inBuf64?.dispose();
          outBuf64?.dispose();
          r2c32?.dispose();
          c2r32?.dispose();
          inBuf32?.dispose();
          outBuf32?.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyC2r(
            dtype: 'f64',
            shape: shape,
            howmany: howmany,
            data: toDoubleList(specSnap64),
            idist: cDist,
            odist: rDist,
          ),
          OracleRequest.fftManyC2r(
            dtype: 'f32',
            shape: shape,
            howmany: howmany,
            data: toDoubleList(specSnap32),
            idist: cDist,
            odist: rDist,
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
}
