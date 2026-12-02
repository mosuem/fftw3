@Tags(['tier1'])
library;

import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/signal_assertions.dart';

void main() {
  final oracle = OracleClient();

  group('Tier 1 — F13 1D/2D/3D/ND C2C Transforms', () {
    test(
      '[F13] 1D C2C f64 forward and backward out-of-place match oracle',
      () async {
        final x = complexSignalF64(16, seed: 1301);
        final fwd = FftPlan.c2c1d(16, direction: FftDirection.forward);
        final bwd = FftPlan.c2c1d(16, direction: FftDirection.backward);
        final Float64List actualFwd;
        final Float64List actualBwd;
        try {
          actualFwd = fwd.executeList(x);
          actualBwd = bwd.executeList(actualFwd);
        } finally {
          fwd.dispose();
          bwd.dispose();
        }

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
            data: toDoubleList(actualFwd),
          ),
        ]);
        expectCloseList(
          actualFwd,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          actualBwd,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[F13] 1D C2C f32 forward and backward out-of-place match oracle',
      () async {
        final x = complexSignalF32(16, seed: 1302);
        final fwd = FftPlanF32.c2c1d(16, direction: FftDirection.forward);
        final bwd = FftPlanF32.c2c1d(16, direction: FftDirection.backward);
        final Float32List actualFwd;
        final Float32List actualBwd;
        try {
          actualFwd = fwd.executeList(x);
          actualBwd = bwd.executeList(actualFwd);
        } finally {
          fwd.dispose();
          bwd.dispose();
        }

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
            data: toDoubleList(actualFwd),
          ),
        ]);
        expectCloseList(
          actualFwd,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF32,
        );
        expectCloseList(
          actualBwd,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F13] 1D C2C f64 and f32 in-place forward and backward match oracle',
      () async {
        final x64 = complexSignalF64(16, seed: 1303);
        final x32 = complexSignalF32(16, seed: 1304);

        final buf64 = AlignedBuffer.fromList(x64);
        final fwd64 = FftPlan.c2c1d(16, inPlace: true);
        final bwd64 = FftPlan.c2c1d(
          16,
          direction: FftDirection.backward,
          inPlace: true,
        );
        final Float64List outFwd64;
        final Float64List outBwd64;
        try {
          fwd64.execute(buf64);
          outFwd64 = buf64.toList();
          bwd64.execute(buf64);
          outBwd64 = buf64.toList();
        } finally {
          fwd64.dispose();
          bwd64.dispose();
          buf64.dispose();
        }

        final buf32 = AlignedBufferF32.fromList(x32);
        final fwd32 = FftPlanF32.c2c1d(16, inPlace: true);
        final bwd32 = FftPlanF32.c2c1d(
          16,
          direction: FftDirection.backward,
          inPlace: true,
        );
        final Float32List outFwd32;
        final Float32List outBwd32;
        try {
          fwd32.execute(buf32);
          outFwd32 = buf32.toList();
          bwd32.execute(buf32);
          outBwd32 = buf32.toList();
        } finally {
          fwd32.dispose();
          bwd32.dispose();
          buf32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: const <int>[16],
            direction: 'backward',
            data: toDoubleList(outFwd64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[16],
            direction: 'forward',
            data: toDoubleList(x32),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: const <int>[16],
            direction: 'backward',
            data: toDoubleList(outFwd32),
          ),
        ]);

        expectCloseList(
          outFwd64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outBwd64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          outFwd32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          outBwd32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F13] 2D C2C f64 forward and backward out-of-place and in-place match oracle',
      () async {
        const shape = <int>[6, 8];
        final x = complexSignalF64(48, seed: 1305);

        final fwdOop = FftPlan.c2c2d(6, 8);
        final bwdOop = FftPlan.c2c2d(6, 8, direction: FftDirection.backward);
        final fwdIp = FftPlan.c2c2d(6, 8, inPlace: true);
        final bwdIp = FftPlan.c2c2d(
          6,
          8,
          direction: FftDirection.backward,
          inPlace: true,
        );
        final buf = AlignedBuffer.fromList(x);
        final Float64List outFwdOop;
        final Float64List outBwdOop;
        final Float64List outFwdIp;
        final Float64List outBwdIp;
        try {
          outFwdOop = fwdOop.executeList(x);
          outBwdOop = bwdOop.executeList(outFwdOop);
          fwdIp.execute(buf);
          outFwdIp = buf.toList();
          bwdIp.execute(buf);
          outBwdIp = buf.toList();
        } finally {
          fwdOop.dispose();
          bwdOop.dispose();
          fwdIp.dispose();
          bwdIp.dispose();
          buf.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(x),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'backward',
            data: toDoubleList(outFwdOop),
          ),
        ]);
        final refFwd = OracleClient.extractDoubles(batch[0]);
        final refBwd = OracleClient.extractDoubles(batch[1]);
        expectCloseList(outFwdOop, refFwd, tol: kTolF64);
        expectCloseList(outFwdIp, refFwd, tol: kTolF64);
        expectCloseList(outBwdOop, refBwd, tol: kTolF64);
        expectCloseList(outBwdIp, refBwd, tol: kTolF64);
      },
    );

    test(
      '[F13] 2D C2C f32 forward and backward out-of-place and in-place match oracle',
      () async {
        const shape = <int>[6, 8];
        final x = complexSignalF32(48, seed: 1306);

        final fwdOop = FftPlanF32.c2c2d(6, 8);
        final bwdOop = FftPlanF32.c2c2d(6, 8, direction: FftDirection.backward);
        final fwdIp = FftPlanF32.c2c2d(6, 8, inPlace: true);
        final bwdIp = FftPlanF32.c2c2d(
          6,
          8,
          direction: FftDirection.backward,
          inPlace: true,
        );
        final buf = AlignedBufferF32.fromList(x);
        final Float32List outFwdOop;
        final Float32List outBwdOop;
        final Float32List outFwdIp;
        final Float32List outBwdIp;
        try {
          outFwdOop = fwdOop.executeList(x);
          outBwdOop = bwdOop.executeList(outFwdOop);
          fwdIp.execute(buf);
          outFwdIp = buf.toList();
          bwdIp.execute(buf);
          outBwdIp = buf.toList();
        } finally {
          fwdOop.dispose();
          bwdOop.dispose();
          fwdIp.dispose();
          bwdIp.dispose();
          buf.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(x),
          ),
          OracleRequest.fftC2c(
            dtype: 'f32',
            shape: shape,
            direction: 'backward',
            data: toDoubleList(outFwdOop),
          ),
        ]);
        final refFwd = OracleClient.extractDoubles(batch[0]);
        final refBwd = OracleClient.extractDoubles(batch[1]);
        expectCloseList(outFwdOop, refFwd, tol: kTolF32);
        expectCloseList(outFwdIp, refFwd, tol: kTolF32);
        expectCloseList(outBwdOop, refBwd, tol: kTolF32);
        expectCloseList(outBwdIp, refBwd, tol: kTolF32);
      },
    );

    test('[F13] 3D C2C f64 forward and backward match oracle', () async {
      const shape = <int>[4, 5, 6];
      final x = complexSignalF64(120, seed: 1307);
      final fwd = FftPlan.c2c3d(4, 5, 6);
      final bwd = FftPlan.c2c3d(4, 5, 6, direction: FftDirection.backward);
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
        OracleRequest.fftC2c(
          dtype: 'f64',
          shape: shape,
          direction: 'forward',
          data: toDoubleList(x),
        ),
        OracleRequest.fftC2c(
          dtype: 'f64',
          shape: shape,
          direction: 'backward',
          data: toDoubleList(outFwd),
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
    });

    test('[F13] 3D C2C f32 forward and backward match oracle', () async {
      const shape = <int>[4, 5, 6];
      final x = complexSignalF32(120, seed: 1308);
      final fwd = FftPlanF32.c2c3d(4, 5, 6);
      final bwd = FftPlanF32.c2c3d(4, 5, 6, direction: FftDirection.backward);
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
        OracleRequest.fftC2c(
          dtype: 'f32',
          shape: shape,
          direction: 'forward',
          data: toDoubleList(x),
        ),
        OracleRequest.fftC2c(
          dtype: 'f32',
          shape: shape,
          direction: 'backward',
          data: toDoubleList(outFwd),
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
    });

    test(
      '[F13] 4D ND C2C f64 and f32 forward and backward match oracle',
      () async {
        const shape = <int>[2, 3, 4, 5];
        final n = shapeProduct(shape);
        final x64 = complexSignalF64(n, seed: 1309);
        final x32 = complexSignalF32(n, seed: 1310);

        final fwd64 = FftPlan.c2cNd(shape);
        final bwd64 = FftPlan.c2cNd(shape, direction: FftDirection.backward);
        final fwd32 = FftPlanF32.c2cNd(shape);
        final bwd32 = FftPlanF32.c2cNd(shape, direction: FftDirection.backward);
        final Float64List outFwd64;
        final Float64List outBwd64;
        final Float32List outFwd32;
        final Float32List outBwd32;
        try {
          outFwd64 = fwd64.executeList(x64);
          outBwd64 = bwd64.executeList(outFwd64);
          outFwd32 = fwd32.executeList(x32);
          outBwd32 = bwd32.executeList(outFwd32);
        } finally {
          fwd64.dispose();
          bwd64.dispose();
          fwd32.dispose();
          bwd32.dispose();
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
            data: toDoubleList(outFwd64),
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
            data: toDoubleList(outFwd32),
          ),
        ]);
        expectCloseList(
          outFwd64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          outBwd64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          outFwd32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          outBwd32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );
  });

  group('Tier 1 — F14 1D/2D/3D/ND R2C & C2R Transforms', () {
    test('[F14] 1D R2C and C2R f64 out-of-place match oracle', () async {
      const shape = <int>[16];
      final x = realSignalF64(16, seed: 1401);
      final r2c = FftPlan.r2c1d(16);
      final c2r = FftPlan.c2r1d(16);
      final Float64List spec;
      final Float64List recon;
      try {
        spec = r2c.executeList(x);
        recon = c2r.executeList(spec);
      } finally {
        r2c.dispose();
        c2r.dispose();
      }

      final batch = await oracle.runBatch(<Map<String, Object?>>[
        OracleRequest.fftR2c(dtype: 'f64', shape: shape, data: toDoubleList(x)),
        OracleRequest.fftC2r(
          dtype: 'f64',
          shape: shape,
          data: toDoubleList(spec),
        ),
      ]);
      expect(OracleClient.extractInts(batch[0], 'out_shape'), equals(<int>[9]));
      expectCloseList(
        spec,
        OracleClient.extractDoubles(batch[0]),
        tol: kTolF64,
      );
      expectCloseList(
        recon,
        OracleClient.extractDoubles(batch[1]),
        tol: kTolF64,
      );
    });

    test('[F14] 1D R2C and C2R f32 out-of-place match oracle', () async {
      const shape = <int>[16];
      final x = realSignalF32(16, seed: 1402);
      final r2c = FftPlanF32.r2c1d(16);
      final c2r = FftPlanF32.c2r1d(16);
      final Float32List spec;
      final Float32List recon;
      try {
        spec = r2c.executeList(x);
        recon = c2r.executeList(spec);
      } finally {
        r2c.dispose();
        c2r.dispose();
      }

      final batch = await oracle.runBatch(<Map<String, Object?>>[
        OracleRequest.fftR2c(dtype: 'f32', shape: shape, data: toDoubleList(x)),
        OracleRequest.fftC2r(
          dtype: 'f32',
          shape: shape,
          data: toDoubleList(spec),
        ),
      ]);
      expectCloseList(
        spec,
        OracleClient.extractDoubles(batch[0]),
        tol: kTolF32,
      );
      expectCloseList(
        recon,
        OracleClient.extractDoubles(batch[1]),
        tol: kTolF32,
      );
    });

    test(
      '[F14] 1D R2C and C2R f64 and f32 in-place with padded buffer match oracle',
      () async {
        const shape = <int>[16];
        expect(FftPlan.r2cInPlaceRealLength(shape), equals(18));

        final x64 = realSignalF64(16, seed: 1403);
        final padded64 = packInPlaceR2cF64(x64, shape);
        final buf64 = AlignedBuffer.fromList(padded64);
        final r2c64 = FftPlan.r2c1d(16, inPlace: true);
        final c2r64 = FftPlan.c2r1d(16, inPlace: true);
        final Float64List spec64;
        final Float64List recon64;
        try {
          r2c64.execute(buf64);
          spec64 = buf64.toList();
          c2r64.execute(buf64);
          recon64 = unpackInPlaceC2rF64(buf64.toList(), shape);
        } finally {
          r2c64.dispose();
          c2r64.dispose();
          buf64.dispose();
        }

        final x32 = realSignalF32(16, seed: 1404);
        final padded32 = packInPlaceR2cF32(x32, shape);
        final buf32 = AlignedBufferF32.fromList(padded32);
        final r2c32 = FftPlanF32.r2c1d(16, inPlace: true);
        final c2r32 = FftPlanF32.c2r1d(16, inPlace: true);
        final Float32List spec32;
        final Float32List recon32;
        try {
          r2c32.execute(buf32);
          spec32 = buf32.toList();
          c2r32.execute(buf32);
          recon32 = unpackInPlaceC2rF32(buf32.toList(), shape);
        } finally {
          r2c32.dispose();
          c2r32.dispose();
          buf32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(spec64),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(x32),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(spec32),
          ),
        ]);
        expectCloseList(
          spec64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          recon64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          spec32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          recon32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[F14] 2D R2C and C2R f64 out-of-place and in-place match oracle',
      () async {
        const shape = <int>[6, 8];
        final x = realSignalF64(48, seed: 1405);

        final r2cOop = FftPlan.r2c2d(6, 8);
        final c2rOop = FftPlan.c2r2d(6, 8, preserveInput: true);
        final r2cIp = FftPlan.r2c2d(6, 8, inPlace: true);
        final c2rIp = FftPlan.c2r2d(6, 8, inPlace: true);
        final ipBuf = AlignedBuffer.fromList(packInPlaceR2cF64(x, shape));

        final Float64List specOop;
        final Float64List reconOop;
        final Float64List specIp;
        final Float64List reconIp;
        try {
          specOop = r2cOop.executeList(x);
          reconOop = c2rOop.executeList(specOop);

          r2cIp.execute(ipBuf);
          specIp = ipBuf.toList();
          c2rIp.execute(ipBuf);
          reconIp = unpackInPlaceC2rF64(ipBuf.toList(), shape);
        } finally {
          r2cOop.dispose();
          c2rOop.dispose();
          r2cIp.dispose();
          c2rIp.dispose();
          ipBuf.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(x),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(specOop),
          ),
        ]);
        final refSpec = OracleClient.extractDoubles(batch[0]);
        final refRecon = OracleClient.extractDoubles(batch[1]);
        expectCloseList(specOop, refSpec, tol: kTolF64);
        expectCloseList(specIp, refSpec, tol: kTolF64);
        expectCloseList(reconOop, refRecon, tol: kTolF64);
        expectCloseList(reconIp, refRecon, tol: kTolF64);
      },
    );

    test(
      '[F14] 2D R2C and C2R f32 out-of-place and in-place match oracle',
      () async {
        const shape = <int>[6, 8];
        final x = realSignalF32(48, seed: 1406);

        final r2cOop = FftPlanF32.r2c2d(6, 8);
        final c2rOop = FftPlanF32.c2r2d(6, 8, preserveInput: true);
        final r2cIp = FftPlanF32.r2c2d(6, 8, inPlace: true);
        final c2rIp = FftPlanF32.c2r2d(6, 8, inPlace: true);
        final ipBuf = AlignedBufferF32.fromList(packInPlaceR2cF32(x, shape));

        final Float32List specOop;
        final Float32List reconOop;
        final Float32List specIp;
        final Float32List reconIp;
        try {
          specOop = r2cOop.executeList(x);
          reconOop = c2rOop.executeList(specOop);

          r2cIp.execute(ipBuf);
          specIp = ipBuf.toList();
          c2rIp.execute(ipBuf);
          reconIp = unpackInPlaceC2rF32(ipBuf.toList(), shape);
        } finally {
          r2cOop.dispose();
          c2rOop.dispose();
          r2cIp.dispose();
          c2rIp.dispose();
          ipBuf.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(x),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(specOop),
          ),
        ]);
        final refSpec = OracleClient.extractDoubles(batch[0]);
        final refRecon = OracleClient.extractDoubles(batch[1]);
        expectCloseList(specOop, refSpec, tol: kTolF32);
        expectCloseList(specIp, refSpec, tol: kTolF32);
        expectCloseList(reconOop, refRecon, tol: kTolF32);
        expectCloseList(reconIp, refRecon, tol: kTolF32);
      },
    );

    test('[F14] 3D R2C and C2R f64 out-of-place match oracle', () async {
      const shape = <int>[4, 5, 6];
      final x = realSignalF64(120, seed: 1407);
      final r2c = FftPlan.r2c3d(4, 5, 6);
      final c2r = FftPlan.c2r3d(4, 5, 6, preserveInput: true);
      final Float64List spec;
      final Float64List recon;
      try {
        spec = r2c.executeList(x);
        recon = c2r.executeList(spec);
      } finally {
        r2c.dispose();
        c2r.dispose();
      }

      final batch = await oracle.runBatch(<Map<String, Object?>>[
        OracleRequest.fftR2c(dtype: 'f64', shape: shape, data: toDoubleList(x)),
        OracleRequest.fftC2r(
          dtype: 'f64',
          shape: shape,
          data: toDoubleList(spec),
        ),
      ]);
      expectCloseList(
        spec,
        OracleClient.extractDoubles(batch[0]),
        tol: kTolF64,
      );
      expectCloseList(
        recon,
        OracleClient.extractDoubles(batch[1]),
        tol: kTolF64,
      );
    });

    test('[F14] 3D R2C and C2R f32 out-of-place match oracle', () async {
      const shape = <int>[4, 5, 6];
      final x = realSignalF32(120, seed: 1408);
      final r2c = FftPlanF32.r2c3d(4, 5, 6);
      final c2r = FftPlanF32.c2r3d(4, 5, 6, preserveInput: true);
      final Float32List spec;
      final Float32List recon;
      try {
        spec = r2c.executeList(x);
        recon = c2r.executeList(spec);
      } finally {
        r2c.dispose();
        c2r.dispose();
      }

      final batch = await oracle.runBatch(<Map<String, Object?>>[
        OracleRequest.fftR2c(dtype: 'f32', shape: shape, data: toDoubleList(x)),
        OracleRequest.fftC2r(
          dtype: 'f32',
          shape: shape,
          data: toDoubleList(spec),
        ),
      ]);
      expectCloseList(
        spec,
        OracleClient.extractDoubles(batch[0]),
        tol: kTolF32,
      );
      expectCloseList(
        recon,
        OracleClient.extractDoubles(batch[1]),
        tol: kTolF32,
      );
    });

    test(
      '[F14] 4D ND R2C and C2R f64 and f32 out-of-place match oracle',
      () async {
        const shape = <int>[2, 3, 4, 6];
        final n = shapeProduct(shape);
        final x64 = realSignalF64(n, seed: 1409);
        final x32 = realSignalF32(n, seed: 1410);

        final r2c64 = FftPlan.r2cNd(shape);
        final c2r64 = FftPlan.c2rNd(shape, preserveInput: true);
        final r2c32 = FftPlanF32.r2cNd(shape);
        final c2r32 = FftPlanF32.c2rNd(shape, preserveInput: true);
        final Float64List spec64;
        final Float64List recon64;
        final Float32List spec32;
        final Float32List recon32;
        try {
          spec64 = r2c64.executeList(x64);
          recon64 = c2r64.executeList(spec64);
          spec32 = r2c32.executeList(x32);
          recon32 = c2r32.executeList(spec32);
        } finally {
          r2c64.dispose();
          c2r64.dispose();
          r2c32.dispose();
          c2r32.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(x64),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(spec64),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(x32),
          ),
          OracleRequest.fftC2r(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(spec32),
          ),
        ]);
        expectCloseList(
          spec64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          recon64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          spec32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          recon32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );
  });
}
