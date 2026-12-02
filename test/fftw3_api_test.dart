import 'dart:isolate';
import 'dart:typed_data';

import 'package:fftw3/fftw3.dart';
import 'package:test/test.dart';

void main() {
  group('AlignedBuffer lifecycle', () {
    test('AlignedBuffer and AlignedBufferF32 allocate SIMD-aligned memory', () {
      final b64 = AlignedBuffer.fromList(
        Float64List.fromList(<double>[1.0, -2.0, 3.5, 4.5]),
      );
      expect(b64.pointer.address % 16, equals(0));
      expect(b64.toList(), equals(<double>[1.0, -2.0, 3.5, 4.5]));
      b64.zero();
      expect(b64.toList(), equals(<double>[0.0, 0.0, 0.0, 0.0]));
      b64.dispose();
      b64.dispose();
      expect(b64.isDisposed, isTrue);
      expect(() => b64.pointer, throwsStateError);
      expect(b64.asTypedList, throwsStateError);

      final b32 = AlignedBufferF32.complex(4);
      expect(b32.length, equals(8));
      expect(b32.pointer.address % 16, equals(0));
      b32.dispose();
      expect(b32.isDisposed, isTrue);
    });
  });

  group('FftPlan and convenience transforms', () {
    test('1D/ND C2C, R2C/C2R, and R2R round-trips match analytical values', () {
      final c = Float64List.fromList(<double>[
        1.0,
        0.0,
        2.0,
        -1.0,
        -1.0,
        3.0,
        0.5,
        0.5,
      ]);
      final spec = fft1d(c);
      final back = ifft1d(spec);
      for (var i = 0; i < c.length; i++) {
        expect(back[i] / 4.0, closeTo(c[i], 1e-12));
      }

      final r = Float64List.fromList(<double>[1.0, 2.0, 3.0, 4.0, 5.0]);
      final rSpec = rfft1d(r);
      final rBack = irfft1d(rSpec, 5);
      for (var i = 0; i < r.length; i++) {
        expect(rBack[i] / 5.0, closeTo(r[i], 1e-12));
      }

      final dct = dct1d(
        Float64List.fromList(<double>[3.0, 1.0]),
        kind: R2rKind.dct1,
      );
      expect(dct[0], closeTo(4.0, 1e-12));
      expect(dct[1], closeTo(2.0, 1e-12));
      expect(
        () => dct1d(Float64List.fromList(<double>[3.0]), kind: R2rKind.dct1),
        throwsArgumentError,
      );
    });

    test('2D C2R preserveInput protects input spectrum', () {
      final r = Float64List.fromList(<double>[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
      final r2c = FftPlan.r2c2d(2, 3);
      final c2r = FftPlan.c2r2d(2, 3, preserveInput: true);
      final inBuf = AlignedBuffer.fromList(r);
      final specBuf = AlignedBuffer.complex(
        FftPlan.r2cComplexElementCount(<int>[2, 3]),
      );
      final outBuf = AlignedBuffer(6);
      try {
        r2c.execute(inBuf, specBuf);
        final snap = specBuf.toList();
        c2r.execute(specBuf, outBuf);
        expect(specBuf.toList(), equals(snap));
        for (var i = 0; i < 6; i++) {
          expect(outBuf.asTypedList()[i] / 6.0, closeTo(r[i], 1e-12));
        }
      } finally {
        r2c.dispose();
        c2r.dispose();
        inBuf.dispose();
        specBuf.dispose();
        outBuf.dispose();
      }
    });

    test('concurrent multi-isolate planning and f32 execution', () async {
      final results = await Future.wait<double>(<Future<double>>[
        for (var i = 0; i < 6; i++)
          Isolate.run(() {
            final p = FftPlanF32.c2c1d(16, flags: FFTW_MEASURE);
            try {
              final x = Float32List(32);
              x[0] = i + 1.0;
              final y = p.executeList(x);
              return y[0];
            } finally {
              p.dispose();
            }
          }),
      ]);
      for (var i = 0; i < 6; i++) {
        expect(results[i], closeTo(i + 1.0, 1e-5));
      }
    });
  });
}
