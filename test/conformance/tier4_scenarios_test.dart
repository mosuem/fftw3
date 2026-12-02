@Tags(['tier4'])
library;

import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

import 'helpers/oracle_client.dart';
import 'helpers/raw_ffi_helpers.dart';
import 'helpers/signal_assertions.dart';

/// Signed wavenumber for first-order spectral derivative along an axis of
/// length [n]: `0..floor((n-1)/2)` positive, `n/2` zeroed for even `n`,
/// remaining negative frequencies wrapped by `-n`.
double _signedWavenumber(int m, int n) {
  if (n.isEven && m == n ~/ 2) {
    return 0.0;
  }
  if (m < (n + 1) ~/ 2) {
    return m.toDouble();
  }
  return (m - n).toDouble();
}

/// 5-point discrete negative Laplacian `(-Delta_h u)` with homogeneous
/// Dirichlet boundary conditions (`u = 0` on ghost exterior).
Float64List _discreteNegLaplacian2d(
  List<double> u,
  int rows,
  int cols,
  double hx,
  double hy,
) {
  final invHx2 = 1.0 / (hx * hx);
  final invHy2 = 1.0 / (hy * hy);
  final out = Float64List(rows * cols);
  for (var i = 0; i < rows; i++) {
    for (var j = 0; j < cols; j++) {
      final center = u[i * cols + j];
      final up = i > 0 ? u[(i - 1) * cols + j] : 0.0;
      final down = i + 1 < rows ? u[(i + 1) * cols + j] : 0.0;
      final left = j > 0 ? u[i * cols + (j - 1)] : 0.0;
      final right = j + 1 < cols ? u[i * cols + (j + 1)] : 0.0;
      out[i * cols + j] =
          (2.0 * center - up - down) * invHx2 +
          (2.0 * center - left - right) * invHy2;
    }
  }
  return out;
}

void main() {
  final oracle = OracleClient();

  group('Tier 4 — Real-World FFTW3 Application Scenarios (S6–S11)', () {
    test(
      '[S6][F2,F3,F13,F14,F18,F22,F23] 2D Image Frequency-Domain Low-Pass Filtering & Circular Convolution (16x15, f64 & f32)',
      () async {
        const rows = 16;
        const cols = 15;
        const nTotal = rows * cols;
        const shape = <int>[rows, cols];
        const cCols = cols ~/ 2 + 1;

        // Build normalized wrap-around 2D Gaussian blur kernel (sum == 1).
        final kernel64 = Float64List(nTotal);
        var kSum = 0.0;
        for (var r = 0; r < rows; r++) {
          final dr = r <= rows ~/ 2 ? r : r - rows;
          for (var c = 0; c < cols; c++) {
            final dc = c <= cols ~/ 2 ? c : c - cols;
            final v = math.exp(-(dr * dr + dc * dc) / 4.0);
            kernel64[r * cols + c] = v;
            kSum += v;
          }
        }
        for (var i = 0; i < nTotal; i++) {
          kernel64[i] /= kSum;
        }
        final kernel32 = Float32List.fromList(kernel64);

        final img64 = realSignalF64(nTotal, seed: 8601);
        final img32 = Float32List.fromList(img64);

        // Direct spatial 2D circular convolution reference.
        final directConv64 = directCircularConv2d(img64, kernel64, rows, cols);

        // f64 pipeline using AlignedBuffer + reusable FftPlan.
        final r2c64 = FftPlan.r2c2d(rows, cols);
        final c2r64 = FftPlan.c2r2d(rows, cols, preserveInput: true);
        final c2c64 = FftPlan.c2c2d(rows, cols);
        final imgBuf64 = AlignedBuffer.fromList(img64);
        final kerBuf64 = AlignedBuffer.fromList(kernel64);
        final imgSpecBuf64 = AlignedBuffer.complex(rows * cCols);
        final kerSpecBuf64 = AlignedBuffer.complex(rows * cCols);
        final prodBuf64 = AlignedBuffer.complex(rows * cCols);
        final convBuf64 = AlignedBuffer(nTotal);

        final Float64List imgSpec64;
        final Float64List fftConv64;
        final Float64List lpfImg64;
        final Float64List lpfSpec64;
        final Float64List c2cSpec64;
        try {
          r2c64.execute(imgBuf64, imgSpecBuf64);
          r2c64.execute(kerBuf64, kerSpecBuf64);
          imgSpec64 = imgSpecBuf64.toList();
          expectParsevalR2c(img64, imgSpec64, shape, tol: kTolF64);

          // Convolution via R2C -> pointwise multiply -> C2R / (H*W).
          prodBuf64.copyFrom(
            complexMultiplyPointwiseF64(imgSpec64, kerSpecBuf64.toList()),
          );
          c2r64.execute(prodBuf64, convBuf64);
          fftConv64 = scaleListF64(convBuf64.toList(), 1.0 / nTotal);
          expectAbsCloseList(fftConv64, directConv64, tol: kTolF64);

          // Radial ideal low-pass filter (kr^2 + kc^2 <= 4^2 = 16).
          lpfSpec64 = Float64List.fromList(imgSpec64);
          for (var r = 0; r < rows; r++) {
            final kr = r <= rows ~/ 2 ? r : r - rows;
            for (var c = 0; c < cCols; c++) {
              if (kr * kr + c * c > 16) {
                final idx = 2 * (r * cCols + c);
                lpfSpec64[idx] = 0.0;
                lpfSpec64[idx + 1] = 0.0;
              }
            }
          }
          lpfImg64 = scaleListF64(c2r64.executeList(lpfSpec64), 1.0 / nTotal);

          // Verify Parseval post-filter, energy monotonic decrease, DC mean.
          expectParsevalR2c(
            lpfImg64,
            r2c64.executeList(lpfImg64),
            shape,
            tol: kTolF64,
          );
          expect(realEnergy(lpfImg64), lessThanOrEqualTo(realEnergy(img64)));
          final meanOrig = img64.reduce((a, b) => a + b) / nTotal;
          final meanFilt = lpfImg64.reduce((a, b) => a + b) / nTotal;
          expect((meanOrig - meanFilt).abs(), lessThanOrEqualTo(kTolF64));

          // Verify 2D C2C half-slice matches R2C and raw ffi.dart 1D row FFT.
          c2cSpec64 = c2c64.executeList(realToInterleavedComplexF64(img64));
          final rawRow0 = rawC2c1dF64(
            realToInterleavedComplexF64(img64.sublist(0, cols)),
          );
          expectParsevalC2c(
            realToInterleavedComplexF64(img64.sublist(0, cols)),
            rawRow0,
            tol: kTolF64,
          );
        } finally {
          r2c64.dispose();
          c2r64.dispose();
          c2c64.dispose();
          imgBuf64.dispose();
          kerBuf64.dispose();
          imgSpecBuf64.dispose();
          kerSpecBuf64.dispose();
          prodBuf64.dispose();
          convBuf64.dispose();
        }

        // f32 pipeline via FftPlanF32.
        final r2c32 = FftPlanF32.r2c2d(rows, cols);
        final c2r32 = FftPlanF32.c2r2d(rows, cols, preserveInput: true);
        final Float32List imgSpec32;
        final Float32List fftConv32;
        try {
          imgSpec32 = r2c32.executeList(img32);
          final kerSpec32 = r2c32.executeList(kernel32);
          expectParsevalR2c(img32, imgSpec32, shape, tol: kTolF32);
          final prod32 = complexMultiplyPointwiseF32(imgSpec32, kerSpec32);
          fftConv32 = scaleListF32(c2r32.executeList(prod32), 1.0 / nTotal);
          expectAbsCloseList(fftConv32, directConv64, tol: kTolF32);
        } finally {
          r2c32.dispose();
          c2r32.dispose();
        }

        // Differential check of 2D R2C, 2D C2C, and LPF C2R against oracle.py.
        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(img64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(realToInterleavedComplexF64(img64)),
          ),
          OracleRequest.fftC2r(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(lpfSpec64),
          ),
          OracleRequest.fftR2c(
            dtype: 'f32',
            shape: shape,
            data: toDoubleList(img32),
          ),
        ]);
        expectCloseList(
          imgSpec64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          c2cSpec64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          scaleListF64(lpfImg64, nTotal.toDouble()),
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF64,
        );
        expectCloseList(
          imgSpec32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[S7][F3,F13,F14,F18,F22,F23] 3D Volumetric Spectral Derivative & Advection Operator (7x8x9 odd/composite, R2C/C2R & C2C, f64 & f32)',
      () async {
        const nx = 7;
        const ny = 8;
        const nz = 9;
        const nTotal = nx * ny * nz; // 504
        const shape = <int>[nx, ny, nz];
        const cz = nz ~/ 2 + 1; // 5
        const vx = 1.2;
        const vy = -0.7;
        const vz = 0.3;

        // Band-limited smooth periodic 3D field and exact analytical derivatives.
        final u64 = Float64List(nTotal);
        final duxExact = Float64List(nTotal);
        final duyExact = Float64List(nTotal);
        final duzExact = Float64List(nTotal);
        final advExact = Float64List(nTotal);
        for (var i = 0; i < nx; i++) {
          final x = 2.0 * math.pi * i / nx;
          for (var j = 0; j < ny; j++) {
            final y = 2.0 * math.pi * j / ny;
            for (var k = 0; k < nz; k++) {
              final z = 2.0 * math.pi * k / nz;
              final idx = (i * ny + j) * nz + k;
              u64[idx] =
                  math.sin(x) * math.cos(2.0 * y) + 0.5 * math.cos(z - x);
              final dx =
                  math.cos(x) * math.cos(2.0 * y) + 0.5 * math.sin(z - x);
              final dy = -2.0 * math.sin(x) * math.sin(2.0 * y);
              final dz = -0.5 * math.sin(z - x);
              duxExact[idx] = dx;
              duyExact[idx] = dy;
              duzExact[idx] = dz;
              advExact[idx] = vx * dx + vy * dy + vz * dz;
            }
          }
        }
        final u32 = Float32List.fromList(u64);

        // f64 3D R2C/C2R derivatives reusing U_hat across all 3 axes.
        final r2c64 = FftPlan.r2c3d(nx, ny, nz);
        final c2r64 = FftPlan.c2r3d(nx, ny, nz, preserveInput: true);
        final uBuf64 = AlignedBuffer.fromList(u64);
        final uHatBuf64 = AlignedBuffer.complex(nx * ny * cz);
        final workSpec64 = AlignedBuffer.complex(nx * ny * cz);
        final outReal64 = AlignedBuffer(nTotal);

        final Float64List uHat64;
        final Float64List dux64;
        final Float64List duy64;
        final Float64List duz64;
        try {
          r2c64.execute(uBuf64, uHatBuf64);
          uHat64 = uHatBuf64.toList();
          expectParsevalR2c(u64, uHat64, shape, tol: kTolF64);

          Float64List computeDeriv(int axis) {
            final src = uHatBuf64.asTypedList();
            final dst = workSpec64.asTypedList();
            for (var i = 0; i < nx; i++) {
              final kx = _signedWavenumber(i, nx);
              for (var j = 0; j < ny; j++) {
                final ky = _signedWavenumber(j, ny);
                for (var k = 0; k < cz; k++) {
                  // nz=9 is odd so k in 0..4 are strictly positive frequencies.
                  final kz = k.toDouble();
                  final w = axis == 0 ? kx : (axis == 1 ? ky : kz);
                  final idx = 2 * ((i * ny + j) * cz + k);
                  // Multiply by i * w: i*w*(re + i*im) = (-w*im) + i*(w*re).
                  dst[idx] = -w * src[idx + 1];
                  dst[idx + 1] = w * src[idx];
                }
              }
            }
            final workSnap = workSpec64.toList();
            c2r64.execute(workSpec64, outReal64);
            expectBitwiseEqualF64(
              workSpec64.toList(),
              workSnap,
              reason: '3D C2R preserveInput:true must preserve spectrum',
            );
            return scaleListF64(outReal64.toList(), 1.0 / nTotal);
          }

          dux64 = computeDeriv(0);
          duy64 = computeDeriv(1);
          duz64 = computeDeriv(2);
          // Confirm U_hat itself was never altered.
          expectBitwiseEqualF64(uHatBuf64.toList(), uHat64);
        } finally {
          r2c64.dispose();
          c2r64.dispose();
          uBuf64.dispose();
          uHatBuf64.dispose();
          workSpec64.dispose();
          outReal64.dispose();
        }

        expectAbsCloseList(dux64, duxExact, tol: kTolF64);
        expectAbsCloseList(duy64, duyExact, tol: kTolF64);
        expectAbsCloseList(duz64, duzExact, tol: kTolF64);

        // 3D C2C spectral advection operator v . grad(u) in f64 and f32.
        final cFwd64 = FftPlan.c2c3d(nx, ny, nz);
        final cBwd64 = FftPlan.c2c3d(
          nx,
          ny,
          nz,
          direction: FftDirection.backward,
        );
        final cFwd32 = FftPlanF32.c2c3d(nx, ny, nz);
        final cBwd32 = FftPlanF32.c2c3d(
          nx,
          ny,
          nz,
          direction: FftDirection.backward,
        );
        final Float64List cSpec64;
        final Float64List adv64;
        final Float32List adv32;
        try {
          cSpec64 = cFwd64.executeList(realToInterleavedComplexF64(u64));
          final mod64 = Float64List(2 * nTotal);
          for (var i = 0; i < nx; i++) {
            final kx = _signedWavenumber(i, nx);
            for (var j = 0; j < ny; j++) {
              final ky = _signedWavenumber(j, ny);
              for (var k = 0; k < nz; k++) {
                final kz = _signedWavenumber(k, nz);
                final w = vx * kx + vy * ky + vz * kz;
                final idx = 2 * ((i * ny + j) * nz + k);
                mod64[idx] = -w * cSpec64[idx + 1];
                mod64[idx + 1] = w * cSpec64[idx];
              }
            }
          }
          final advComplex64 = cBwd64.executeList(mod64);
          adv64 = Float64List(nTotal);
          for (var idx = 0; idx < nTotal; idx++) {
            adv64[idx] = advComplex64[2 * idx] / nTotal;
            expect(
              (advComplex64[2 * idx + 1] / nTotal).abs(),
              lessThanOrEqualTo(kTolF64),
            );
          }

          final cSpec32 = cFwd32.executeList(realToInterleavedComplexF32(u32));
          final mod32 = Float32List(2 * nTotal);
          for (var i = 0; i < nx; i++) {
            final kx = _signedWavenumber(i, nx);
            for (var j = 0; j < ny; j++) {
              final ky = _signedWavenumber(j, ny);
              for (var k = 0; k < nz; k++) {
                final kz = _signedWavenumber(k, nz);
                final w = vx * kx + vy * ky + vz * kz;
                final idx = 2 * ((i * ny + j) * nz + k);
                mod32[idx] = -w * cSpec32[idx + 1];
                mod32[idx + 1] = w * cSpec32[idx];
              }
            }
          }
          final advComplex32 = cBwd32.executeList(mod32);
          adv32 = Float32List(nTotal);
          for (var idx = 0; idx < nTotal; idx++) {
            adv32[idx] = advComplex32[2 * idx] / nTotal;
          }
        } finally {
          cFwd64.dispose();
          cBwd64.dispose();
          cFwd32.dispose();
          cBwd32.dispose();
        }

        expectAbsCloseList(adv64, advExact, tol: kTolF64);
        expectAbsCloseList(adv32, advExact, tol: kTolF32);

        // Differential verification of 3D R2C and 3D C2C spectra vs oracle.py.
        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2c(
            dtype: 'f64',
            shape: shape,
            data: toDoubleList(u64),
          ),
          OracleRequest.fftC2c(
            dtype: 'f64',
            shape: shape,
            direction: 'forward',
            data: toDoubleList(realToInterleavedComplexF64(u64)),
          ),
        ]);
        expectCloseList(
          uHat64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          cSpec64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
      },
    );

    test(
      '[S8][F3,F15,F16,F18,F22,F23] JPEG-Style 2D 8x8 Block DCT-II Quantization & DCT-III Reconstruction (16x8x8 batched manyR2r + 2D plans, f64 & f32)',
      () async {
        const numBlocks = 16;
        const blockSize = 64;
        const scale2d = 256.0; // (2*8) * (2*8)

        // Generate 16 smooth normalized 8x8 blocks in [-1.0, 1.0].
        final blocks64 = Float64List(numBlocks * blockSize);
        for (var b = 0; b < numBlocks; b++) {
          final freqU = 1.0 + (b % 3) * 0.5;
          final freqV = 0.5 + ((b ~/ 3) % 3) * 0.5;
          final phase = b * 0.37;
          for (var r = 0; r < 8; r++) {
            for (var c = 0; c < 8; c++) {
              final val =
                  0.6 *
                      math.cos(math.pi * freqU * (r + 0.5) / 8.0 + phase) *
                      math.cos(math.pi * freqV * (c + 0.5) / 8.0) +
                  0.25 * math.sin(math.pi * (r + c) / 16.0);
              blocks64[b * blockSize + r * 8 + c] = val;
            }
          }
        }
        final blocks32 = Float32List.fromList(blocks64);

        final fwdMany64 = FftPlan.manyR2r(
          const <int>[8, 8],
          numBlocks,
          const <R2rKind>[R2rKind.dct2, R2rKind.dct2],
          idist: blockSize,
          odist: blockSize,
        );
        final invMany64 = FftPlan.manyR2r(
          const <int>[8, 8],
          numBlocks,
          const <R2rKind>[R2rKind.dct3, R2rKind.dct3],
          idist: blockSize,
          odist: blockSize,
        );
        final single2d64 = FftPlan.r2r2d(8, 8, R2rKind.dct2, R2rKind.dct2);

        final fwdMany32 = FftPlanF32.manyR2r(
          const <int>[8, 8],
          numBlocks,
          const <R2rKind>[R2rKind.dct2, R2rKind.dct2],
          idist: blockSize,
          odist: blockSize,
        );
        final invMany32 = FftPlanF32.manyR2r(
          const <int>[8, 8],
          numBlocks,
          const <R2rKind>[R2rKind.dct3, R2rKind.dct3],
          idist: blockSize,
          odist: blockSize,
        );

        final inBuf64 = AlignedBuffer.fromList(blocks64);
        final coeffBuf64 = AlignedBuffer(numBlocks * blockSize);

        final Float64List coeffs64;
        final Float64List lossless64;
        final Float64List maskedCoeffs64;
        final Float64List maskedRecon64;
        final Float64List quantCoeffs64;
        final Float64List quantRecon64;
        final Float32List coeffs32;
        final Float32List lossless32;
        final Float32List maskedCoeffs32;
        final Float32List maskedRecon32;

        try {
          fwdMany64.execute(inBuf64, coeffBuf64);
          coeffs64 = coeffBuf64.toList();

          // Consistency between batched manyR2r and single-block r2r2d.
          final block0Single = single2d64.executeList(
            Float64List.sublistView(blocks64, 0, blockSize),
          );
          expectCloseList(
            coeffs64.sublist(0, blockSize),
            block0Single,
            tol: kParityTolF64,
          );

          // Lossless round-trip & orthonormal 2D DCT-II Parseval per block.
          lossless64 = scaleListF64(
            invMany64.executeList(coeffs64),
            1.0 / scale2d,
          );
          expectAbsCloseList(lossless64, blocks64, tol: kTolF64);

          for (var b = 0; b < numBlocks; b++) {
            expectParsevalDct2_2d(
              blocks64.sublist(b * blockSize, (b + 1) * blockSize),
              coeffs64.sublist(b * blockSize, (b + 1) * blockSize),
              8,
              8,
              tol: kTolF64,
            );
          }

          // Smooth-block zigzag low-pass cutoff (u + v <= 4): retains > 99%
          // energy and avoids float32 half-integer rounding discontinuities.
          maskedCoeffs64 = Float64List.fromList(coeffs64);
          for (var b = 0; b < numBlocks; b++) {
            for (var u = 0; u < 8; u++) {
              for (var v = 0; v < 8; v++) {
                if (u + v > 4) {
                  maskedCoeffs64[b * blockSize + u * 8 + v] = 0.0;
                }
              }
            }
          }
          maskedRecon64 = scaleListF64(
            invMany64.executeList(maskedCoeffs64),
            1.0 / scale2d,
          );
          final retainedRatio =
              realEnergy(maskedRecon64) / realEnergy(blocks64);
          expect(retainedRatio, greaterThan(0.99));

          // f64 step quantization + dequantization verified against oracle.
          quantCoeffs64 = Float64List(numBlocks * blockSize);
          for (var b = 0; b < numBlocks; b++) {
            for (var u = 0; u < 8; u++) {
              for (var v = 0; v < 8; v++) {
                final qStep = 0.25 * (1.0 + u + v);
                final idx = b * blockSize + u * 8 + v;
                quantCoeffs64[idx] =
                    (coeffs64[idx] / qStep).roundToDouble() * qStep;
              }
            }
          }
          quantRecon64 = invMany64.executeList(quantCoeffs64);

          // f32 batched pipeline.
          coeffs32 = fwdMany32.executeList(blocks32);
          lossless32 = scaleListF32(
            invMany32.executeList(coeffs32),
            1.0 / scale2d,
          );
          expectAbsCloseList(lossless32, blocks32, tol: kTolF32);

          maskedCoeffs32 = Float32List.fromList(coeffs32);
          for (var b = 0; b < numBlocks; b++) {
            for (var u = 0; u < 8; u++) {
              for (var v = 0; v < 8; v++) {
                if (u + v > 4) {
                  maskedCoeffs32[b * blockSize + u * 8 + v] = 0.0;
                }
              }
            }
          }
          maskedRecon32 = invMany32.executeList(maskedCoeffs32);
        } finally {
          fwdMany64.dispose();
          invMany64.dispose();
          single2d64.dispose();
          fwdMany32.dispose();
          invMany32.dispose();
          inBuf64.dispose();
          coeffBuf64.dispose();
        }

        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: const <int>[8, 8],
            kinds: const <String>['dct2', 'dct2'],
            howmany: numBlocks,
            data: toDoubleList(blocks64),
            idist: blockSize,
            odist: blockSize,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f64',
            shape: const <int>[8, 8],
            kinds: const <String>['dct3', 'dct3'],
            howmany: numBlocks,
            data: toDoubleList(quantCoeffs64),
            idist: blockSize,
            odist: blockSize,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f32',
            shape: const <int>[8, 8],
            kinds: const <String>['dct2', 'dct2'],
            howmany: numBlocks,
            data: toDoubleList(blocks32),
            idist: blockSize,
            odist: blockSize,
          ),
          OracleRequest.fftManyR2r(
            dtype: 'f32',
            shape: const <int>[8, 8],
            kinds: const <String>['dct3', 'dct3'],
            howmany: numBlocks,
            data: toDoubleList(maskedCoeffs32),
            idist: blockSize,
            odist: blockSize,
          ),
        ]);

        expectCloseList(
          coeffs64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          quantRecon64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          coeffs32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          maskedRecon32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );

    test(
      '[S9][F3,F4,F14,F16,F17,F18,F22,F23] Multi-Channel Audio STFT Spectrogram Pipeline via Batched manyR2c (pow2 L=32 & prime L=31) & Concurrent Isolate.run',
      () async {
        const numChannels = 4;
        const numFrames = 8;

        Float64List buildWindowedFrames(int ch, int frameSize, int hop) {
          final totalSamples = (numFrames - 1) * hop + frameSize;
          final fCh = 3 + ch;
          final signal = Float64List(totalSamples);
          for (var t = 0; t < totalSamples; t++) {
            signal[t] =
                0.8 * math.sin(2.0 * math.pi * fCh * t / frameSize) +
                0.3 * math.cos(2.0 * math.pi * (fCh + 5) * t / frameSize);
          }
          final frames = Float64List(numFrames * frameSize);
          for (var f = 0; f < numFrames; f++) {
            final start = f * hop;
            for (var j = 0; j < frameSize; j++) {
              final hann =
                  0.5 * (1.0 - math.cos(2.0 * math.pi * j / frameSize));
              frames[f * frameSize + j] = signal[start + j] * hann;
            }
          }
          return frames;
        }

        // Launch 4 concurrent Isolate.run workers (one per audio channel), each
        // computing BOTH power-of-2 (L=32, hop=8) and prime (L=31, hop=7) STFTs.
        final workerResults = await Future.wait<List<List<double>>>(
          List<Future<List<List<double>>>>.generate(numChannels, (ch) {
            final frames32 = buildWindowedFrames(ch, 32, 8);
            final frames31 = buildWindowedFrames(ch, 31, 7);
            return Isolate.run<List<List<double>>>(() {
              List<double> runStft(Float64List frames, int frameSize) {
                final cLen = frameSize ~/ 2 + 1;
                final plan = FftPlan.manyR2c(
                  <int>[frameSize],
                  numFrames,
                  idist: frameSize,
                  odist: cLen,
                );
                final inBuf = AlignedBuffer.fromList(frames);
                final outBuf = AlignedBuffer.complex(numFrames * cLen);
                try {
                  plan.execute(inBuf, outBuf);
                  return toDoubleList(outBuf.toList());
                } finally {
                  plan.dispose();
                  inBuf.dispose();
                  outBuf.dispose();
                }
              }

              return <List<double>>[
                runStft(frames32, 32),
                runStft(frames31, 31),
              ];
            });
          }),
        );

        // Verify peak frequency bin & per-frame Parseval energy for every frame
        // and channel, plus batch-check all spectra against oracle.py.
        final requests = <Map<String, Object?>>[];
        final actualSpectra = <List<double>>[];

        for (var ch = 0; ch < numChannels; ch++) {
          final expectedPeakBin = 3 + ch;
          final configs = <(int, int)>[(32, 8), (31, 7)];
          for (var cIdx = 0; cIdx < configs.length; cIdx++) {
            final frameSize = configs[cIdx].$1;
            final hop = configs[cIdx].$2;
            final cLen = frameSize ~/ 2 + 1;
            final frames = buildWindowedFrames(ch, frameSize, hop);
            final spec = workerResults[ch][cIdx];

            actualSpectra.add(spec);
            requests.add(
              OracleRequest.fftManyR2c(
                dtype: 'f64',
                shape: <int>[frameSize],
                howmany: numFrames,
                data: toDoubleList(frames),
                idist: frameSize,
                odist: cLen,
              ),
            );

            for (var f = 0; f < numFrames; f++) {
              final frameTime = frames.sublist(
                f * frameSize,
                (f + 1) * frameSize,
              );
              final frameSpec = spec.sublist(f * 2 * cLen, (f + 1) * 2 * cLen);
              expectParsevalR2c(
                frameTime,
                frameSpec,
                <int>[frameSize],
                tol: kTolF64,
                reason: 'ch=$ch L=$frameSize frame=$f Parseval',
              );

              final mags = complexMagnitudes(frameSpec);
              var bestBin = 0;
              var bestMag = -1.0;
              for (var k = 0; k < mags.length; k++) {
                if (mags[k] > bestMag) {
                  bestMag = mags[k];
                  bestBin = k;
                }
              }
              expect(
                bestBin,
                equals(expectedPeakBin),
                reason: 'ch=$ch L=$frameSize frame=$f peak bin',
              );
            }
          }
        }

        // Also verify channel-interleaved multi-channel manyR2c (`istride=4, idist=1`).
        const interLen = 31;
        const interCLen = interLen ~/ 2 + 1;
        final interleaved = Float64List(numChannels * interLen);
        for (var t = 0; t < interLen; t++) {
          for (var ch = 0; ch < numChannels; ch++) {
            final fCh = 3 + ch;
            interleaved[t * numChannels + ch] = math.sin(
              2.0 * math.pi * fCh * t / interLen,
            );
          }
        }
        final interPlan = FftPlan.manyR2c(
          const <int>[interLen],
          numChannels,
          istride: numChannels,
          idist: 1,
          ostride: 1,
          odist: interCLen,
        );
        final Float64List interSpec;
        try {
          interSpec = interPlan.executeList(interleaved);
        } finally {
          interPlan.dispose();
        }
        actualSpectra.add(interSpec);
        requests.add(
          OracleRequest.fftManyR2c(
            dtype: 'f64',
            shape: const <int>[interLen],
            howmany: numChannels,
            data: toDoubleList(interleaved),
            istride: numChannels,
            idist: 1,
            ostride: 1,
            odist: interCLen,
          ),
        );

        final batch = await oracle.runBatch(requests);
        for (var i = 0; i < actualSpectra.length; i++) {
          expectCloseList(
            actualSpectra[i],
            OracleClient.extractDoubles(batch[i]),
            tol: kTolF64,
            reason: 'STFT oracle case $i',
          );
        }
      },
    );

    test(
      '[S10][F2,F3,F13,F14,F18,F22,F23] Circular Convolution Theorem & Time-Shift Invariance across Prime Lengths (N=17, 127, C2C & R2C/C2R, f64 & f32)',
      () async {
        const cases = <(int, int)>[(17, 5), (127, 41)];
        final requests = <Map<String, Object?>>[];
        final actuals = <List<double>>[];
        final tols = <double>[];

        for (var c = 0; c < cases.length; c++) {
          final n = cases[c].$1;
          final shift = cases[c].$2;

          final a64 = realSignalF64(n, seed: 8900 + c * 10);
          final b64 = realSignalF64(n, seed: 8901 + c * 10);
          final direct64 = directCircularConv1d(a64, b64);

          final a32 = Float32List.fromList(a64);
          final b32 = Float32List.fromList(b64);

          // (a) R2C/C2R circular convolution (AlignedBuffer + executeList).
          final r2c64 = FftPlan.r2c1d(n);
          final c2r64 = FftPlan.c2r1d(n);
          final r2c32 = FftPlanF32.r2c1d(n);
          final c2r32 = FftPlanF32.c2r1d(n);
          final cFwd64 = FftPlan.c2c1d(n);
          final cBwd64 = FftPlan.c2c1d(n, direction: FftDirection.backward);
          final aBuf64 = AlignedBuffer.fromList(a64);
          final aSpecBuf64 = AlignedBuffer.complex(n ~/ 2 + 1);
          try {
            r2c64.execute(aBuf64, aSpecBuf64);
            final fa64 = aSpecBuf64.toList();
            final fb64 = r2c64.executeList(b64);
            final convR2c64 = scaleListF64(
              c2r64.executeList(complexMultiplyPointwiseF64(fa64, fb64)),
              1.0 / n,
            );
            expectAbsCloseList(convR2c64, direct64, tol: kTolF64);

            final fa32 = r2c32.executeList(a32);
            final fb32 = r2c32.executeList(b32);
            final convR2c32 = scaleListF32(
              c2r32.executeList(complexMultiplyPointwiseF32(fa32, fb32)),
              1.0 / n,
            );
            expectAbsCloseList(convR2c32, direct64, tol: kTolF32);

            // (b) High-level C2C & (c) raw ffi.dart C2C convolution.
            final ca64 = realToInterleavedComplexF64(a64);
            final cb64 = realToInterleavedComplexF64(b64);
            final cFa64 = cFwd64.executeList(ca64);
            final cFb64 = cFwd64.executeList(cb64);
            final cConvFull64 = cBwd64.executeList(
              complexMultiplyPointwiseF64(cFa64, cFb64),
            );
            final cConvReal64 = Float64List(n);
            for (var i = 0; i < n; i++) {
              cConvReal64[i] = cConvFull64[2 * i] / n;
              expect(
                (cConvFull64[2 * i + 1] / n).abs(),
                lessThanOrEqualTo(kTolF64),
              );
            }
            expectAbsCloseList(cConvReal64, direct64, tol: kTolF64);

            final rawFa64 = rawC2c1dF64(ca64, sign: FFTW_FORWARD);
            final rawFb64 = rawC2c1dF64(cb64, sign: FFTW_FORWARD);
            final rawConvFull64 = rawC2c1dF64(
              complexMultiplyPointwiseF64(rawFa64, rawFb64),
              sign: FFTW_BACKWARD,
            );
            expectCloseList(rawConvFull64, cConvFull64, tol: kParityTolF64);

            final rawFa32 = rawC2c1dF32(
              realToInterleavedComplexF32(a32),
              sign: FFTW_FORWARD,
            );
            final rawFb32 = rawC2c1dF32(
              realToInterleavedComplexF32(b32),
              sign: FFTW_FORWARD,
            );
            final rawConvFull32 = rawC2c1dF32(
              complexMultiplyPointwiseF32(rawFa32, rawFb32),
              sign: FFTW_BACKWARD,
            );
            final rawConvReal32 = Float32List(n);
            for (var i = 0; i < n; i++) {
              rawConvReal32[i] = rawConvFull32[2 * i] / n;
            }
            expectAbsCloseList(rawConvReal32, direct64, tol: kTolF32);

            // Time-shift invariance & convolution shift equivariance:
            // (S_k a) * b == S_k (a * b).
            final aShifted64 = circularShiftReal1dF64(a64, shift);
            final faShifted64 = r2c64.executeList(aShifted64);
            expectCloseList(
              faShifted64,
              applyCircularShiftPhase1d(fa64, n, shift),
              tol: kTolF64,
            );
            expectCloseList(
              complexMagnitudes(faShifted64),
              complexMagnitudes(fa64),
              tol: kTolF64,
            );
            final convShifted64 = scaleListF64(
              c2r64.executeList(complexMultiplyPointwiseF64(faShifted64, fb64)),
              1.0 / n,
            );
            expectAbsCloseList(
              convShifted64,
              circularShiftReal1dF64(direct64, shift),
              tol: kTolF64,
            );

            // Queue oracle checks for both f64 and f32 spectra.
            actuals.addAll(<List<double>>[fa64, fa32]);
            tols.addAll(<double>[kTolF64, kTolF32]);
            requests.addAll(<Map<String, Object?>>[
              OracleRequest.fftR2c(
                dtype: 'f64',
                shape: <int>[n],
                data: toDoubleList(a64),
              ),
              OracleRequest.fftR2c(
                dtype: 'f32',
                shape: <int>[n],
                data: toDoubleList(a32),
              ),
            ]);
          } finally {
            r2c64.dispose();
            c2r64.dispose();
            r2c32.dispose();
            c2r32.dispose();
            cFwd64.dispose();
            cBwd64.dispose();
            aBuf64.dispose();
            aSpecBuf64.dispose();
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
      '[S11][F3,F15,F18,F22,F23] 2D Discrete Poisson PDE Solver with Homogeneous Dirichlet BCs via 2D DST-I (RODFT00, 15x13 f64 & 7x5 f32)',
      () async {
        // 1. f64 solve on 15x13 interior grid (hx = 1/16, hy = 1/14).
        const m64 = 15;
        const n64 = 13;
        const hx64 = 1.0 / (m64 + 1);
        const hy64 = 1.0 / (n64 + 1);
        final uExact64 = Float64List(m64 * n64);
        for (var i = 0; i < m64; i++) {
          final x = (i + 1) * hx64;
          for (var j = 0; j < n64; j++) {
            final y = (j + 1) * hy64;
            uExact64[i * n64 + j] =
                1.5 * math.sin(math.pi * x) * math.sin(2.0 * math.pi * y) -
                0.7 * math.sin(3.0 * math.pi * x) * math.sin(math.pi * y) +
                0.4 * math.sin(5.0 * math.pi * x) * math.sin(4.0 * math.pi * y);
          }
        }
        final rhs64 = _discreteNegLaplacian2d(uExact64, m64, n64, hx64, hy64);

        final dst64 = FftPlan.r2r2d(m64, n64, R2rKind.dst1, R2rKind.dst1);
        final rhsBuf64 = AlignedBuffer.fromList(rhs64);
        final fHatBuf64 = AlignedBuffer(m64 * n64);
        final uHatBuf64 = AlignedBuffer(m64 * n64);
        final uSolBuf64 = AlignedBuffer(m64 * n64);

        final Float64List fHat64;
        final Float64List uHat64;
        final Float64List uSolUnscaled64;
        final Float64List uSol64;
        try {
          dst64.execute(rhsBuf64, fHatBuf64);
          fHat64 = fHatBuf64.toList();

          final uHatView = uHatBuf64.asTypedList();
          for (var p = 0; p < m64; p++) {
            final sX = math.sin(math.pi * (p + 1) / (2.0 * (m64 + 1)));
            final lamX = 4.0 * sX * sX / (hx64 * hx64);
            for (var q = 0; q < n64; q++) {
              final sY = math.sin(math.pi * (q + 1) / (2.0 * (n64 + 1)));
              final lamY = 4.0 * sY * sY / (hy64 * hy64);
              final idx = p * n64 + q;
              uHatView[idx] = fHat64[idx] / (lamX + lamY);
            }
          }
          uHat64 = uHatBuf64.toList();

          dst64.execute(uHatBuf64, uSolBuf64);
          uSolUnscaled64 = uSolBuf64.toList();
          const scale64 = 4.0 * (m64 + 1) * (n64 + 1);
          uSol64 = scaleListF64(uSolUnscaled64, 1.0 / scale64);
        } finally {
          dst64.dispose();
          rhsBuf64.dispose();
          fHatBuf64.dispose();
          uHatBuf64.dispose();
          uSolBuf64.dispose();
        }

        expectAbsCloseList(uSol64, uExact64, tol: kTolF64);
        final lapCheck64 = _discreteNegLaplacian2d(
          uSol64,
          m64,
          n64,
          hx64,
          hy64,
        );
        expectAbsCloseList(
          lapCheck64,
          rhs64,
          tol: kTolF64,
          reason: 'f64 discrete 5-point Laplacian residual',
        );

        // 2. f32 solve on 7x5 interior grid (hx = 1/8, hy = 1/6).
        const m32 = 7;
        const n32 = 5;
        const hx32 = 1.0 / (m32 + 1);
        const hy32 = 1.0 / (n32 + 1);
        final uExact32 = Float32List(m32 * n32);
        for (var i = 0; i < m32; i++) {
          final x = (i + 1) * hx32;
          for (var j = 0; j < n32; j++) {
            final y = (j + 1) * hy32;
            uExact32[i * n32 + j] =
                1.5 * math.sin(math.pi * x) * math.sin(2.0 * math.pi * y) -
                0.7 * math.sin(3.0 * math.pi * x) * math.sin(math.pi * y);
          }
        }
        final rhs32 = Float32List.fromList(
          _discreteNegLaplacian2d(uExact32, m32, n32, hx32, hy32),
        );

        final dst32 = FftPlanF32.r2r2d(m32, n32, R2rKind.dst1, R2rKind.dst1);
        final Float32List fHat32;
        final Float32List uHat32;
        final Float32List uSolUnscaled32;
        final Float32List uSol32;
        try {
          fHat32 = dst32.executeList(rhs32);
          uHat32 = Float32List(m32 * n32);
          for (var p = 0; p < m32; p++) {
            final sX = math.sin(math.pi * (p + 1) / (2.0 * (m32 + 1)));
            final lamX = 4.0 * sX * sX / (hx32 * hx32);
            for (var q = 0; q < n32; q++) {
              final sY = math.sin(math.pi * (q + 1) / (2.0 * (n32 + 1)));
              final lamY = 4.0 * sY * sY / (hy32 * hy32);
              final idx = p * n32 + q;
              uHat32[idx] = fHat32[idx] / (lamX + lamY);
            }
          }
          uSolUnscaled32 = dst32.executeList(uHat32);
          const scale32 = 4.0 * (m32 + 1) * (n32 + 1);
          uSol32 = scaleListF32(uSolUnscaled32, 1.0 / scale32);
        } finally {
          dst32.dispose();
        }

        expectAbsCloseList(uSol32, uExact32, tol: kTolF32);
        final lapCheck32 = _discreteNegLaplacian2d(
          uSol32,
          m32,
          n32,
          hx32,
          hy32,
        );
        expectCloseList(
          lapCheck32,
          rhs32,
          tol: kTolF32,
          reason: 'f32 discrete 5-point Laplacian residual',
        );

        // Verify forward & inverse 2D DST-I spectra against oracle.py.
        final batch = await oracle.runBatch(<Map<String, Object?>>[
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[m64, n64],
            kinds: const <String>['dst1', 'dst1'],
            data: toDoubleList(rhs64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f64',
            shape: const <int>[m64, n64],
            kinds: const <String>['dst1', 'dst1'],
            data: toDoubleList(uHat64),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[m32, n32],
            kinds: const <String>['dst1', 'dst1'],
            data: toDoubleList(rhs32),
          ),
          OracleRequest.fftR2r(
            dtype: 'f32',
            shape: const <int>[m32, n32],
            kinds: const <String>['dst1', 'dst1'],
            data: toDoubleList(uHat32),
          ),
        ]);
        expectCloseList(
          fHat64,
          OracleClient.extractDoubles(batch[0]),
          tol: kTolF64,
        );
        expectCloseList(
          uSolUnscaled64,
          OracleClient.extractDoubles(batch[1]),
          tol: kTolF64,
        );
        expectCloseList(
          fHat32,
          OracleClient.extractDoubles(batch[2]),
          tol: kTolF32,
        );
        expectCloseList(
          uSolUnscaled32,
          OracleClient.extractDoubles(batch[3]),
          tol: kTolF32,
        );
      },
    );
  });
}
