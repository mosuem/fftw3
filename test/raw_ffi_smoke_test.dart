import 'dart:ffi' as ffi;
import 'dart:math' as math;

import 'package:ffi/ffi.dart';
import 'package:fftw3/ffi.dart';
import 'package:test/test.dart';

void main() {
  setUpAll(() {
    fftw_make_planner_thread_safe();
    fftwf_make_planner_thread_safe();
    expect(fftw_init_threads(), isNot(0));
    expect(fftwf_init_threads(), isNot(0));
  });

  group('ABI layout, alignment, and constants', () {
    test('complex struct sizes match C double[2] and float[2]', () {
      expect(ffi.sizeOf<fftw_complex>(), 16);
      expect(ffi.sizeOf<fftwf_complex>(), 8);
    });

    test('fftw_complex and fftwf_complex indexing and RangeError guards', () {
      final dPtr = fftw_alloc_complex(1);
      final fPtr = fftwf_alloc_complex(1);
      expect(dPtr, isNot(ffi.nullptr));
      expect(fPtr, isNot(ffi.nullptr));
      try {
        dPtr[0][0] = 3.25;
        dPtr[0][1] = -4.5;
        expect(dPtr[0].real, 3.25);
        expect(dPtr[0].imag, -4.5);
        expect(dPtr[0][0], 3.25);
        expect(dPtr[0][1], -4.5);
        expect(() => dPtr[0][-1], throwsRangeError);
        expect(() => dPtr[0][2], throwsRangeError);
        expect(() => dPtr[0][2] = 0.0, throwsRangeError);

        fPtr[0][0] = 1.5;
        fPtr[0][1] = -2.25;
        expect(fPtr[0].real, closeTo(1.5, 1e-6));
        expect(fPtr[0].imag, closeTo(-2.25, 1e-6));
        expect(fPtr[0][0], closeTo(1.5, 1e-6));
        expect(fPtr[0][1], closeTo(-2.25, 1e-6));
        expect(() => fPtr[0][-1], throwsRangeError);
        expect(() => fPtr[0][2], throwsRangeError);
        expect(() => fPtr[0][2] = 0.0, throwsRangeError);
      } finally {
        fftw_free(dPtr.cast());
        fftwf_free(fPtr.cast());
      }
    });

    test('fftw_alloc_real and fftwf_alloc_real return SIMD-aligned memory', () {
      final dPtr = fftw_alloc_real(16);
      final fPtr = fftwf_alloc_real(16);
      expect(dPtr, isNot(ffi.nullptr));
      expect(fPtr, isNot(ffi.nullptr));
      try {
        // FFTW reports alignment modulo 16 bytes when built with SIMD and
        // disables the alignment machinery (always 0) in scalar builds such
        // as Homebrew's or the Windows arm64 artifacts, so a one-byte offset
        // reads as either 1 or 0 depending on the build.
        expect(fftw_alignment_of(dPtr), 0);
        expect(
          fftw_alignment_of(ffi.Pointer.fromAddress(dPtr.address + 1)),
          anyOf(0, 1),
        );
        expect(fftwf_alignment_of(fPtr), 0);
        expect(
          fftwf_alignment_of(ffi.Pointer.fromAddress(fPtr.address + 1)),
          anyOf(0, 1),
        );
      } finally {
        fftw_free(dPtr.cast());
        fftwf_free(fPtr.cast());
      }
    });

    test('all FFTW_* macro and R2R kind constants match fftw3.h', () {
      expect(FFTW_FORWARD, -1);
      expect(FFTW_BACKWARD, 1);
      expect(FFTW_NO_TIMELIMIT, -1.0);
      expect(FFTW_MEASURE, 0);
      expect(FFTW_DESTROY_INPUT, 1);
      expect(FFTW_UNALIGNED, 2);
      expect(FFTW_CONSERVE_MEMORY, 4);
      expect(FFTW_EXHAUSTIVE, 8);
      expect(FFTW_PRESERVE_INPUT, 16);
      expect(FFTW_PATIENT, 32);
      expect(FFTW_ESTIMATE, 64);
      expect(FFTW_WISDOM_ONLY, 1 << 21);

      expect(FFTW_R2HC, 0);
      expect(FFTW_HC2R, 1);
      expect(FFTW_DHT, 2);
      expect(FFTW_REDFT00, 3);
      expect(FFTW_REDFT01, 4);
      expect(FFTW_REDFT10, 5);
      expect(FFTW_REDFT11, 6);
      expect(FFTW_RODFT00, 7);
      expect(FFTW_RODFT01, 8);
      expect(FFTW_RODFT10, 9);
      expect(FFTW_RODFT11, 10);
    });
  });

  group('Native.addressOf and NativeFinalizer readiness', () {
    test('constructs NativeFinalizers for free and destroy_plan', () {
      final freeDoubleAddr = ffi.Native.addressOf<ffi.NativeFinalizerFunction>(
        fftw_free,
      );
      final freeFloatAddr = ffi.Native.addressOf<ffi.NativeFinalizerFunction>(
        fftwf_free,
      );
      final destroyDoubleAddr =
          ffi.Native.addressOf<
                ffi.NativeFunction<ffi.Void Function(fftw_plan)>
              >(fftw_destroy_plan)
              .cast<ffi.NativeFinalizerFunction>();
      final destroyFloatAddr =
          ffi.Native.addressOf<
                ffi.NativeFunction<ffi.Void Function(fftwf_plan)>
              >(fftwf_destroy_plan)
              .cast<ffi.NativeFinalizerFunction>();

      expect(freeDoubleAddr, isNot(ffi.nullptr));
      expect(freeFloatAddr, isNot(ffi.nullptr));
      expect(destroyDoubleAddr, isNot(ffi.nullptr));
      expect(destroyFloatAddr, isNot(ffi.nullptr));

      expect(ffi.NativeFinalizer(freeDoubleAddr), isA<ffi.NativeFinalizer>());
      expect(ffi.NativeFinalizer(freeFloatAddr), isA<ffi.NativeFinalizer>());
      expect(
        ffi.NativeFinalizer(destroyDoubleAddr),
        isA<ffi.NativeFinalizer>(),
      );
      expect(ffi.NativeFinalizer(destroyFloatAddr), isA<ffi.NativeFinalizer>());
    });

    test('the recorded address getters match Native.addressOf', () {
      expect(
        fftwAddresses.fftw_free.address,
        ffi.Native.addressOf<ffi.NativeFinalizerFunction>(fftw_free).address,
      );
      expect(
        fftwfAddresses.fftwf_free.address,
        ffi.Native.addressOf<ffi.NativeFinalizerFunction>(fftwf_free).address,
      );
      expect(
        fftwAddresses.fftw_destroy_plan.address,
        ffi.Native.addressOf<ffi.NativeFunction<ffi.Void Function(fftw_plan)>>(
          fftw_destroy_plan,
        ).address,
      );
      expect(
        fftwfAddresses.fftwf_destroy_plan.address,
        ffi.Native.addressOf<ffi.NativeFunction<ffi.Void Function(fftwf_plan)>>(
          fftwf_destroy_plan,
        ).address,
      );
    });
  });

  group('Double precision (fftw_*) raw FFI transforms', () {
    test('1D C2C impulse via fftw_malloc/fftw_free', () {
      const n = 4;
      final inPtr = fftw_malloc(
        n * ffi.sizeOf<fftw_complex>(),
      ).cast<fftw_complex>();
      final outPtr = fftw_malloc(
        n * ffi.sizeOf<fftw_complex>(),
      ).cast<fftw_complex>();
      expect(inPtr, isNot(ffi.nullptr));
      expect(outPtr, isNot(ffi.nullptr));

      fftw_plan plan = ffi.nullptr;
      try {
        plan = fftw_plan_dft_1d(n, inPtr, outPtr, FFTW_FORWARD, FFTW_ESTIMATE);
        expect(plan, isNot(ffi.nullptr));

        for (var i = 0; i < n; i++) {
          inPtr[i].real = i == 0 ? 1.0 : 0.0;
          inPtr[i].imag = 0.0;
        }
        fftw_execute_dft(plan, inPtr, outPtr);

        for (var i = 0; i < n; i++) {
          expect(outPtr[i].real, closeTo(1.0, 1e-12));
          expect(outPtr[i].imag, closeTo(0.0, 1e-12));
        }
      } finally {
        if (plan != ffi.nullptr) fftw_destroy_plan(plan);
        fftw_free(inPtr.cast());
        fftw_free(outPtr.cast());
      }
    });

    test('1D C2C constant and ramp verify .real/.imag, [0]/[1], TypedList', () {
      const n = 4;
      final inPtr = fftw_alloc_complex(n);
      final outPtr = fftw_alloc_complex(n);
      expect(inPtr, isNot(ffi.nullptr));
      expect(outPtr, isNot(ffi.nullptr));

      fftw_plan plan = ffi.nullptr;
      try {
        plan = fftw_plan_dft_1d(n, inPtr, outPtr, FFTW_FORWARD, FFTW_ESTIMATE);
        expect(plan, isNot(ffi.nullptr));

        // Constant [1, 1, 1, 1] -> [4, 0, 0, 0, 0, 0, 0, 0]
        for (var i = 0; i < n; i++) {
          inPtr[i][0] = 1.0;
          inPtr[i][1] = 0.0;
        }
        fftw_execute_dft(plan, inPtr, outPtr);
        final outView = outPtr.cast<ffi.Double>().asTypedList(2 * n);
        expect(outView[0], closeTo(4.0, 1e-12));
        for (var i = 1; i < 2 * n; i++) {
          expect(outView[i], closeTo(0.0, 1e-12));
        }

        // Ramp [1, 2, 3, 4] -> [10+0i, -2+2i, -2+0i, -2-2i]
        final inView = inPtr.cast<ffi.Double>().asTypedList(2 * n);
        inView.setAll(0, <double>[1, 0, 2, 0, 3, 0, 4, 0]);
        fftw_execute_dft(plan, inPtr, outPtr);

        final expected = <double>[10, 0, -2, 2, -2, 0, -2, -2];
        for (var i = 0; i < n; i++) {
          expect(outPtr[i].real, closeTo(expected[2 * i], 1e-12));
          expect(outPtr[i].imag, closeTo(expected[2 * i + 1], 1e-12));
          expect(outPtr[i][0], closeTo(expected[2 * i], 1e-12));
          expect(outPtr[i][1], closeTo(expected[2 * i + 1], 1e-12));
          expect(outView[2 * i], closeTo(expected[2 * i], 1e-12));
          expect(outView[2 * i + 1], closeTo(expected[2 * i + 1], 1e-12));
        }
      } finally {
        if (plan != ffi.nullptr) fftw_destroy_plan(plan);
        fftw_free(inPtr.cast());
        fftw_free(outPtr.cast());
      }
    });

    test('1D R2C and C2R round-trip matches analytical spectrum and input', () {
      const n = 4;
      const complexLen = n ~/ 2 + 1;
      final realIn = fftw_alloc_real(n);
      final spec = fftw_alloc_complex(complexLen);
      final realOut = fftw_alloc_real(n);
      expect(realIn, isNot(ffi.nullptr));
      expect(spec, isNot(ffi.nullptr));
      expect(realOut, isNot(ffi.nullptr));

      fftw_plan r2cPlan = ffi.nullptr;
      fftw_plan c2rPlan = ffi.nullptr;
      try {
        r2cPlan = fftw_plan_dft_r2c_1d(n, realIn, spec, FFTW_ESTIMATE);
        c2rPlan = fftw_plan_dft_c2r_1d(n, spec, realOut, FFTW_ESTIMATE);
        expect(r2cPlan, isNot(ffi.nullptr));
        expect(c2rPlan, isNot(ffi.nullptr));

        final input = <double>[1.0, 2.0, 3.0, 4.0];
        realIn.asTypedList(n).setAll(0, input);
        fftw_execute_dft_r2c(r2cPlan, realIn, spec);

        expect(spec[0].real, closeTo(10.0, 1e-12));
        expect(spec[0].imag, closeTo(0.0, 1e-12));
        expect(spec[1].real, closeTo(-2.0, 1e-12));
        expect(spec[1].imag, closeTo(2.0, 1e-12));
        expect(spec[2].real, closeTo(-2.0, 1e-12));
        expect(spec[2].imag, closeTo(0.0, 1e-12));

        fftw_execute_dft_c2r(c2rPlan, spec, realOut);
        final roundTrip = realOut.asTypedList(n);
        for (var i = 0; i < n; i++) {
          expect(roundTrip[i] / n, closeTo(input[i], 1e-12));
        }
      } finally {
        if (r2cPlan != ffi.nullptr) fftw_destroy_plan(r2cPlan);
        if (c2rPlan != ffi.nullptr) fftw_destroy_plan(c2rPlan);
        fftw_free(realIn.cast());
        fftw_free(spec.cast());
        fftw_free(realOut.cast());
      }
    });

    test(
      'R2R 1D and ND (FFTW_REDFT10 / FFTW_REDFT01) match analytical DCT',
      () {
        const n = 4;
        final inBuf = fftw_alloc_real(n);
        final out1d = fftw_alloc_real(n);
        final outNd = fftw_alloc_real(n);
        final invBuf = fftw_alloc_real(n);
        final dims = calloc<ffi.Int>(1);
        final kinds = calloc<fftw_r2r_kind>(1);

        fftw_plan plan1d = ffi.nullptr;
        fftw_plan planNd = ffi.nullptr;
        fftw_plan planInv = ffi.nullptr;
        try {
          dims[0] = n;
          kinds[0] = FFTW_REDFT10;

          plan1d = fftw_plan_r2r_1d(
            n,
            inBuf,
            out1d,
            FFTW_REDFT10,
            FFTW_ESTIMATE,
          );
          planNd = fftw_plan_r2r(1, dims, inBuf, outNd, kinds, FFTW_ESTIMATE);
          planInv = fftw_plan_r2r_1d(
            n,
            out1d,
            invBuf,
            FFTW_REDFT01,
            FFTW_ESTIMATE,
          );
          expect(plan1d, isNot(ffi.nullptr));
          expect(planNd, isNot(ffi.nullptr));
          expect(planInv, isNot(ffi.nullptr));

          final input = <double>[1.0, 2.0, 3.0, 4.0];
          inBuf.asTypedList(n).setAll(0, input);
          fftw_execute_r2r(plan1d, inBuf, out1d);
          fftw_execute_r2r(planNd, inBuf, outNd);

          final view1d = out1d.asTypedList(n);
          final viewNd = outNd.asTypedList(n);
          for (var k = 0; k < n; k++) {
            var expected = 0.0;
            for (var j = 0; j < n; j++) {
              expected +=
                  2.0 * input[j] * math.cos(math.pi * (j + 0.5) * k / n);
            }
            expect(view1d[k], closeTo(expected, 1e-12));
            expect(viewNd[k], closeTo(expected, 1e-12));
          }

          fftw_execute_r2r(planInv, out1d, invBuf);
          final invView = invBuf.asTypedList(n);
          for (var i = 0; i < n; i++) {
            expect(invView[i] / (2 * n), closeTo(input[i], 1e-12));
          }
        } finally {
          if (plan1d != ffi.nullptr) fftw_destroy_plan(plan1d);
          if (planNd != ffi.nullptr) fftw_destroy_plan(planNd);
          if (planInv != ffi.nullptr) fftw_destroy_plan(planInv);
          calloc.free(dims);
          calloc.free(kinds);
          fftw_free(inBuf.cast());
          fftw_free(out1d.cast());
          fftw_free(outNd.cast());
          fftw_free(invBuf.cast());
        }
      },
    );
  });

  group('Single precision (fftwf_*) raw FFI transforms', () {
    test('1D C2C impulse via fftwf_malloc/fftwf_free', () {
      const n = 4;
      final inPtr = fftwf_malloc(
        n * ffi.sizeOf<fftwf_complex>(),
      ).cast<fftwf_complex>();
      final outPtr = fftwf_malloc(
        n * ffi.sizeOf<fftwf_complex>(),
      ).cast<fftwf_complex>();
      expect(inPtr, isNot(ffi.nullptr));
      expect(outPtr, isNot(ffi.nullptr));

      fftwf_plan plan = ffi.nullptr;
      try {
        plan = fftwf_plan_dft_1d(n, inPtr, outPtr, FFTW_FORWARD, FFTW_ESTIMATE);
        expect(plan, isNot(ffi.nullptr));

        for (var i = 0; i < n; i++) {
          inPtr[i].real = i == 0 ? 1.0 : 0.0;
          inPtr[i].imag = 0.0;
        }
        fftwf_execute_dft(plan, inPtr, outPtr);

        for (var i = 0; i < n; i++) {
          expect(outPtr[i].real, closeTo(1.0, 1e-5));
          expect(outPtr[i].imag, closeTo(0.0, 1e-5));
        }
      } finally {
        if (plan != ffi.nullptr) fftwf_destroy_plan(plan);
        fftwf_free(inPtr.cast());
        fftwf_free(outPtr.cast());
      }
    });

    test('1D C2C constant and ramp verify .real/.imag, [0]/[1], TypedList', () {
      const n = 4;
      final inPtr = fftwf_alloc_complex(n);
      final outPtr = fftwf_alloc_complex(n);
      expect(inPtr, isNot(ffi.nullptr));
      expect(outPtr, isNot(ffi.nullptr));

      fftwf_plan plan = ffi.nullptr;
      try {
        plan = fftwf_plan_dft_1d(n, inPtr, outPtr, FFTW_FORWARD, FFTW_ESTIMATE);
        expect(plan, isNot(ffi.nullptr));

        for (var i = 0; i < n; i++) {
          inPtr[i][0] = 1.0;
          inPtr[i][1] = 0.0;
        }
        fftwf_execute_dft(plan, inPtr, outPtr);
        final outView = outPtr.cast<ffi.Float>().asTypedList(2 * n);
        expect(outView[0], closeTo(4.0, 1e-5));
        for (var i = 1; i < 2 * n; i++) {
          expect(outView[i], closeTo(0.0, 1e-5));
        }

        final inView = inPtr.cast<ffi.Float>().asTypedList(2 * n);
        inView.setAll(0, <double>[1, 0, 2, 0, 3, 0, 4, 0]);
        fftwf_execute_dft(plan, inPtr, outPtr);

        final expected = <double>[10, 0, -2, 2, -2, 0, -2, -2];
        for (var i = 0; i < n; i++) {
          expect(outPtr[i].real, closeTo(expected[2 * i], 1e-5));
          expect(outPtr[i].imag, closeTo(expected[2 * i + 1], 1e-5));
          expect(outPtr[i][0], closeTo(expected[2 * i], 1e-5));
          expect(outPtr[i][1], closeTo(expected[2 * i + 1], 1e-5));
          expect(outView[2 * i], closeTo(expected[2 * i], 1e-5));
          expect(outView[2 * i + 1], closeTo(expected[2 * i + 1], 1e-5));
        }
      } finally {
        if (plan != ffi.nullptr) fftwf_destroy_plan(plan);
        fftwf_free(inPtr.cast());
        fftwf_free(outPtr.cast());
      }
    });

    test('1D R2C and C2R round-trip matches analytical spectrum and input', () {
      const n = 4;
      const complexLen = n ~/ 2 + 1;
      final realIn = fftwf_alloc_real(n);
      final spec = fftwf_alloc_complex(complexLen);
      final realOut = fftwf_alloc_real(n);
      expect(realIn, isNot(ffi.nullptr));
      expect(spec, isNot(ffi.nullptr));
      expect(realOut, isNot(ffi.nullptr));

      fftwf_plan r2cPlan = ffi.nullptr;
      fftwf_plan c2rPlan = ffi.nullptr;
      try {
        r2cPlan = fftwf_plan_dft_r2c_1d(n, realIn, spec, FFTW_ESTIMATE);
        c2rPlan = fftwf_plan_dft_c2r_1d(n, spec, realOut, FFTW_ESTIMATE);
        expect(r2cPlan, isNot(ffi.nullptr));
        expect(c2rPlan, isNot(ffi.nullptr));

        final input = <double>[1.0, 2.0, 3.0, 4.0];
        realIn.asTypedList(n).setAll(0, input);
        fftwf_execute_dft_r2c(r2cPlan, realIn, spec);

        expect(spec[0].real, closeTo(10.0, 1e-5));
        expect(spec[0].imag, closeTo(0.0, 1e-5));
        expect(spec[1].real, closeTo(-2.0, 1e-5));
        expect(spec[1].imag, closeTo(2.0, 1e-5));
        expect(spec[2].real, closeTo(-2.0, 1e-5));
        expect(spec[2].imag, closeTo(0.0, 1e-5));

        fftwf_execute_dft_c2r(c2rPlan, spec, realOut);
        final roundTrip = realOut.asTypedList(n);
        for (var i = 0; i < n; i++) {
          expect(roundTrip[i] / n, closeTo(input[i], 1e-5));
        }
      } finally {
        if (r2cPlan != ffi.nullptr) fftwf_destroy_plan(r2cPlan);
        if (c2rPlan != ffi.nullptr) fftwf_destroy_plan(c2rPlan);
        fftwf_free(realIn.cast());
        fftwf_free(spec.cast());
        fftwf_free(realOut.cast());
      }
    });

    test(
      'R2R 1D and ND (FFTW_REDFT10 / FFTW_REDFT01) match analytical DCT',
      () {
        const n = 4;
        final inBuf = fftwf_alloc_real(n);
        final out1d = fftwf_alloc_real(n);
        final outNd = fftwf_alloc_real(n);
        final invBuf = fftwf_alloc_real(n);
        final dims = calloc<ffi.Int>(1);
        final kinds = calloc<fftwf_r2r_kind>(1);

        fftwf_plan plan1d = ffi.nullptr;
        fftwf_plan planNd = ffi.nullptr;
        fftwf_plan planInv = ffi.nullptr;
        try {
          dims[0] = n;
          kinds[0] = FFTW_REDFT10;

          plan1d = fftwf_plan_r2r_1d(
            n,
            inBuf,
            out1d,
            FFTW_REDFT10,
            FFTW_ESTIMATE,
          );
          planNd = fftwf_plan_r2r(1, dims, inBuf, outNd, kinds, FFTW_ESTIMATE);
          planInv = fftwf_plan_r2r_1d(
            n,
            out1d,
            invBuf,
            FFTW_REDFT01,
            FFTW_ESTIMATE,
          );
          expect(plan1d, isNot(ffi.nullptr));
          expect(planNd, isNot(ffi.nullptr));
          expect(planInv, isNot(ffi.nullptr));

          final input = <double>[1.0, 2.0, 3.0, 4.0];
          inBuf.asTypedList(n).setAll(0, input);
          fftwf_execute_r2r(plan1d, inBuf, out1d);
          fftwf_execute_r2r(planNd, inBuf, outNd);

          final view1d = out1d.asTypedList(n);
          final viewNd = outNd.asTypedList(n);
          for (var k = 0; k < n; k++) {
            var expected = 0.0;
            for (var j = 0; j < n; j++) {
              expected +=
                  2.0 * input[j] * math.cos(math.pi * (j + 0.5) * k / n);
            }
            expect(view1d[k], closeTo(expected, 1e-5));
            expect(viewNd[k], closeTo(expected, 1e-5));
          }

          fftwf_execute_r2r(planInv, out1d, invBuf);
          final invView = invBuf.asTypedList(n);
          for (var i = 0; i < n; i++) {
            expect(invView[i] / (2 * n), closeTo(input[i], 1e-5));
          }
        } finally {
          if (plan1d != ffi.nullptr) fftwf_destroy_plan(plan1d);
          if (planNd != ffi.nullptr) fftwf_destroy_plan(planNd);
          if (planInv != ffi.nullptr) fftwf_destroy_plan(planInv);
          calloc.free(dims);
          calloc.free(kinds);
          fftwf_free(inBuf.cast());
          fftwf_free(out1d.cast());
          fftwf_free(outNd.cast());
          fftwf_free(invBuf.cast());
        }
      },
    );
  });
}
