/// Benchmark cases: one closure bundle per (implementation, variant).
library;

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:complex/complex.dart' show Complex;
import 'package:ffi/ffi.dart' show malloc;
import 'package:fft/fft.dart' as fft_pkg;
import 'package:fftea/fftea.dart' as fftea;
import 'package:fftw3/ffi.dart' as raw;
import 'package:fftw3/fftw3.dart';
import 'package:pocketfft/pocketfft.dart' as pocket;

import 'workloads.dart';

/// Implementation labels used in the result tables.
abstract final class Impl {
  static const ours = 'fftw3 (ours)';
  static const pocketfft = 'pocketfft 0.2.0';
  static const fftea = 'fftea 1.5.0+1';
  static const fftPkg = 'fft 0.5.1';
}

/// A benchmark case for one workload.
///
/// [setUp] allocates/plans and loads the input, [run] is the timed operation,
/// [output] returns the result (at least `workload.outputLength` scalars, in
/// the interleaved FFTW layout), and [tearDown] releases resources.
class BenchCase {
  BenchCase({
    required this.impl,
    required this.variant,
    required this.precision,
    required this.setUp,
    required this.run,
    required this.output,
    this.tearDown,
    this.note,
    this.freshWisdom = false,
  });

  final String impl;
  final String variant;
  final String precision;
  final void Function() setUp;
  final void Function() run;
  final List<double> Function() output;
  final void Function()? tearDown;
  final String? note;

  /// Whether the runner must call `fftw_forget_wisdom` before [setUp].
  final bool freshWisdom;
}

const _flagNames = {raw.FFTW_ESTIMATE: 'ESTIMATE', raw.FFTW_MEASURE: 'MEASURE'};

/// Computes the trusted reference output with raw FFTW (double, ESTIMATE).
Float64List computeReference(Workload w, Float64List input) {
  final c = _rawCase(w, input, raw.FFTW_ESTIMATE);
  c.setUp();
  c.run();
  final out = Float64List.fromList(c.output().sublist(0, w.outputLength));
  c.tearDown!();
  return out;
}

/// All cases for [w], in table order.
List<BenchCase> casesFor(
  Workload w,
  Float64List input, {
  required int fftPackageMaxN,
}) {
  // FFTW_ESTIMATE planning silently uses accumulated wisdom, so every
  // ESTIMATE case (and the one-shot helper, which plans with ESTIMATE) starts
  // from empty wisdom ([BenchCase.freshWisdom]). They run first; the MEASURE
  // cases follow and may share wisdom with each other, which only skips
  // re-measuring and yields the same plan.
  final cases = <BenchCase>[
    _rawCase(w, input, raw.FFTW_ESTIMATE),
    _planExecuteCase(w, input, raw.FFTW_ESTIMATE),
    _planExecuteListCase(w, input, raw.FFTW_ESTIMATE),
    ?_oneShotCase(w, input),
    _planF32Case(w, input, raw.FFTW_ESTIMATE),
    _rawCase(w, input, raw.FFTW_MEASURE),
    if (w.kind == WorkloadKind.batchC2c) _rawLoopCase(w, input),
    _planExecuteCase(w, input, raw.FFTW_MEASURE),
    _planExecuteListCase(w, input, raw.FFTW_MEASURE),
    _planF32Case(w, input, raw.FFTW_MEASURE),
  ];
  cases.addAll(_pocketfftCases(w, input));
  final fe = _ffteaCase(w, input);
  if (fe != null) cases.add(fe);
  if (w.kind == WorkloadKind.r2c1d &&
      _isPow2(w.shape[0]) &&
      w.shape[0] <= fftPackageMaxN) {
    cases.add(_fftPackageCase(w, input));
  }
  return cases;
}

bool _isPow2(int n) => n > 0 && (n & (n - 1)) == 0;

// ---------------------------------------------------------------------------
// Ours: raw FFI
// ---------------------------------------------------------------------------

ffi.Pointer<ffi.Double> _allocReal(int scalars) => raw.fftw_alloc_real(scalars);

raw.fftw_plan _rawPlan(
  Workload w,
  ffi.Pointer<ffi.Double> inp,
  ffi.Pointer<ffi.Double> out,
  int flags,
) {
  final ci = inp.cast<raw.fftw_complex>();
  final co = out.cast<raw.fftw_complex>();
  final n0 = w.shape[0];
  switch (w.kind) {
    case WorkloadKind.c2c1d:
      return raw.fftw_plan_dft_1d(n0, ci, co, raw.FFTW_FORWARD, flags);
    case WorkloadKind.r2c1d:
      return raw.fftw_plan_dft_r2c_1d(n0, inp, co, flags);
    case WorkloadKind.c2c2d:
      return raw.fftw_plan_dft_2d(
        n0,
        w.shape[1],
        ci,
        co,
        raw.FFTW_FORWARD,
        flags,
      );
    case WorkloadKind.dct2:
      return raw.fftw_plan_r2r_1d(n0, inp, out, raw.FFTW_REDFT10, flags);
    case WorkloadKind.batchC2c:
      final nPtr = malloc<ffi.Int>(1)..value = n0;
      try {
        return raw.fftw_plan_many_dft(
          1,
          nPtr,
          w.howmany,
          ci,
          ffi.nullptr,
          1,
          n0,
          co,
          ffi.nullptr,
          1,
          n0,
          raw.FFTW_FORWARD,
          flags,
        );
      } finally {
        malloc.free(nPtr);
      }
  }
}

BenchCase _rawCase(Workload w, Float64List input, int flags) {
  late ffi.Pointer<ffi.Double> inp, out;
  late raw.fftw_plan plan;
  return BenchCase(
    impl: Impl.ours,
    variant:
        'raw FFI fftw_execute, ${_flagNames[flags]}'
        '${w.kind == WorkloadKind.batchC2c ? ' (plan_many)' : ''}',
    precision: 'f64',
    freshWisdom: flags == raw.FFTW_ESTIMATE,
    setUp: () {
      inp = _allocReal(w.inputLength);
      out = _allocReal(w.outputLength);
      plan = _rawPlan(w, inp, out, flags);
      if (plan == ffi.nullptr) throw StateError('raw plan failed');
      // Fill after planning: FFTW_MEASURE overwrites the arrays.
      inp.asTypedList(w.inputLength).setAll(0, input);
    },
    run: () => raw.fftw_execute(plan),
    output: () => out.asTypedList(w.outputLength),
    tearDown: () {
      raw.fftw_destroy_plan(plan);
      raw.fftw_free(inp.cast());
      raw.fftw_free(out.cast());
    },
  );
}

BenchCase _rawLoopCase(Workload w, Float64List input) {
  late ffi.Pointer<ffi.Double> inp, out;
  late raw.fftw_plan plan;
  final n = w.shape[0];
  return BenchCase(
    impl: Impl.ours,
    variant: 'raw FFI loop of fftw_execute_dft (1 plan, n=$n), MEASURE',
    precision: 'f64',
    setUp: () {
      inp = _allocReal(w.inputLength);
      out = _allocReal(w.outputLength);
      plan = raw.fftw_plan_dft_1d(
        n,
        inp.cast(),
        out.cast(),
        raw.FFTW_FORWARD,
        raw.FFTW_MEASURE,
      );
      inp.asTypedList(w.inputLength).setAll(0, input);
    },
    run: () {
      for (var r = 0; r < w.howmany; r++) {
        final off = 2 * n * r;
        raw.fftw_execute_dft(
          plan,
          (inp + off).cast<raw.fftw_complex>(),
          (out + off).cast<raw.fftw_complex>(),
        );
      }
    },
    output: () => out.asTypedList(w.outputLength),
    tearDown: () {
      raw.fftw_destroy_plan(plan);
      raw.fftw_free(inp.cast());
      raw.fftw_free(out.cast());
    },
  );
}

// ---------------------------------------------------------------------------
// Ours: high-level API
// ---------------------------------------------------------------------------

FftPlan _makePlan(Workload w, int flags) => switch (w.kind) {
  WorkloadKind.c2c1d => FftPlan.c2c1d(w.shape[0], flags: flags),
  WorkloadKind.r2c1d => FftPlan.r2c1d(w.shape[0], flags: flags),
  WorkloadKind.c2c2d => FftPlan.c2c2d(w.shape[0], w.shape[1], flags: flags),
  WorkloadKind.dct2 => FftPlan.r2r1d(w.shape[0], R2rKind.dct2, flags: flags),
  WorkloadKind.batchC2c => FftPlan.manyC2c(
    [w.shape[0]],
    w.howmany,
    flags: flags,
  ),
};

FftPlanF32 _makePlanF32(Workload w, int flags) => switch (w.kind) {
  WorkloadKind.c2c1d => FftPlanF32.c2c1d(w.shape[0], flags: flags),
  WorkloadKind.r2c1d => FftPlanF32.r2c1d(w.shape[0], flags: flags),
  WorkloadKind.c2c2d => FftPlanF32.c2c2d(w.shape[0], w.shape[1], flags: flags),
  WorkloadKind.dct2 => FftPlanF32.r2r1d(w.shape[0], R2rKind.dct2, flags: flags),
  WorkloadKind.batchC2c => FftPlanF32.manyC2c(
    [w.shape[0]],
    w.howmany,
    flags: flags,
  ),
};

/// Creates (and immediately disposes) a plan; used for planning-time stats.
void planOnce(Workload w, int flags, {required bool f32}) {
  if (f32) {
    _makePlanF32(w, flags).dispose();
  } else {
    _makePlan(w, flags).dispose();
  }
}

BenchCase _planExecuteCase(Workload w, Float64List input, int flags) {
  late FftPlan plan;
  late AlignedBuffer inBuf, outBuf;
  return BenchCase(
    impl: Impl.ours,
    variant: 'FftPlan.execute (AlignedBuffer, zero-copy), ${_flagNames[flags]}',
    precision: 'f64',
    freshWisdom: flags == raw.FFTW_ESTIMATE,
    setUp: () {
      plan = _makePlan(w, flags);
      inBuf = AlignedBuffer.fromList(input);
      outBuf = AlignedBuffer(w.outputLength);
    },
    run: () => plan.execute(inBuf, outBuf),
    output: () => outBuf.asTypedList(),
    tearDown: () {
      plan.dispose();
      inBuf.dispose();
      outBuf.dispose();
    },
  );
}

BenchCase _planExecuteListCase(Workload w, Float64List input, int flags) {
  late FftPlan plan;
  final inList = Float64List.fromList(input);
  final outList = Float64List(w.outputLength);
  return BenchCase(
    impl: Impl.ours,
    variant: 'FftPlan.executeList (Float64List, copies), ${_flagNames[flags]}',
    precision: 'f64',
    freshWisdom: flags == raw.FFTW_ESTIMATE,
    setUp: () => plan = _makePlan(w, flags),
    run: () => plan.executeList(inList, outList),
    output: () => outList,
    tearDown: () => plan.dispose(),
  );
}

BenchCase? _oneShotCase(Workload w, Float64List input) {
  final Float64List Function(Float64List) fn;
  final String name;
  switch (w.kind) {
    case WorkloadKind.c2c1d:
      fn = fft1d;
      name = 'fft1d';
    case WorkloadKind.r2c1d:
      fn = rfft1d;
      name = 'rfft1d';
    case WorkloadKind.c2c2d:
      fn = (x) => fftNd(x, w.shape);
      name = 'fftNd';
    case WorkloadKind.dct2:
      fn = dct1d;
      name = 'dct1d';
    case WorkloadKind.batchC2c:
      return null;
  }
  final inList = Float64List.fromList(input);
  var last = Float64List(0);
  return BenchCase(
    impl: Impl.ours,
    variant: '$name one-shot (plans ESTIMATE every call)',
    precision: 'f64',
    freshWisdom: true,
    setUp: () {},
    run: () => last = fn(inList),
    output: () => last,
  );
}

BenchCase _planF32Case(Workload w, Float64List input, int flags) {
  late FftPlanF32 plan;
  late AlignedBufferF32 inBuf, outBuf;
  return BenchCase(
    impl: Impl.ours,
    variant: 'FftPlanF32.execute (AlignedBufferF32), ${_flagNames[flags]}',
    precision: 'f32',
    freshWisdom: flags == raw.FFTW_ESTIMATE,
    setUp: () {
      plan = _makePlanF32(w, flags);
      inBuf = AlignedBufferF32.fromList(Float32List.fromList(input));
      outBuf = AlignedBufferF32(w.outputLength);
    },
    run: () => plan.execute(inBuf, outBuf),
    output: () => outBuf.asTypedList(),
    tearDown: () {
      plan.dispose();
      inBuf.dispose();
      outBuf.dispose();
    },
  );
}

// ---------------------------------------------------------------------------
// pocketfft (pub.dev, KissFFT-shaped C API over the pocketfft C++ header)
// ---------------------------------------------------------------------------

List<BenchCase> _pocketfftCases(Workload w, Float64List input) {
  ffi.Pointer<ffi.Double> allocD(int n) => malloc<ffi.Double>(n);
  switch (w.kind) {
    case WorkloadKind.c2c1d:
      final n = w.shape[0];
      late pocket.kiss_fft_cfg cfg;
      late ffi.Pointer<ffi.Double> inp, out;
      void alloc() {
        inp = allocD(2 * n)..asTypedList(2 * n).setAll(0, input);
        out = allocD(2 * n);
      }

      void free() {
        malloc.free(inp);
        malloc.free(out);
      }

      return [
        BenchCase(
          impl: Impl.pocketfft,
          variant: 'kiss_fft (planned cfg)',
          precision: 'f64',
          setUp: () {
            alloc();
            cfg = pocket.kiss_fft_alloc(n, 0, ffi.nullptr, ffi.nullptr);
          },
          run: () => pocket.kiss_fft(cfg, inp.cast(), out.cast()),
          output: () => out.asTypedList(2 * n),
          tearDown: () {
            pocket.free(cfg.cast());
            free();
          },
        ),
        BenchCase(
          impl: Impl.pocketfft,
          variant: 'one-shot kiss_fft_alloc + kiss_fft + free per call',
          precision: 'f64',
          setUp: alloc,
          run: () {
            final c = pocket.kiss_fft_alloc(n, 0, ffi.nullptr, ffi.nullptr);
            pocket.kiss_fft(c, inp.cast(), out.cast());
            pocket.free(c.cast());
          },
          output: () => out.asTypedList(2 * n),
          tearDown: free,
          note: 'twiddles are cached inside the native library',
        ),
      ];
    case WorkloadKind.r2c1d:
      final n = w.shape[0];
      late pocket.kiss_fftr_cfg cfg;
      late ffi.Pointer<ffi.Double> inp, out;
      return [
        BenchCase(
          impl: Impl.pocketfft,
          variant: 'kiss_fftr (planned cfg)',
          precision: 'f64',
          setUp: () {
            inp = allocD(n)..asTypedList(n).setAll(0, input);
            out = allocD(w.outputLength);
            cfg = pocket.kiss_fftr_alloc(n, 0, ffi.nullptr, ffi.nullptr);
          },
          run: () => pocket.kiss_fftr(cfg, inp, out.cast()),
          output: () => out.asTypedList(w.outputLength),
          tearDown: () {
            pocket.free(cfg.cast());
            malloc.free(inp);
            malloc.free(out);
          },
        ),
      ];
    case WorkloadKind.c2c2d:
      late pocket.kiss_fftnd_cfg cfg;
      late ffi.Pointer<ffi.Double> inp, out;
      return [
        BenchCase(
          impl: Impl.pocketfft,
          variant: 'kiss_fftnd (planned cfg)',
          precision: 'f64',
          setUp: () {
            inp = allocD(w.inputLength)
              ..asTypedList(w.inputLength).setAll(0, input);
            out = allocD(w.outputLength);
            final dims = malloc<ffi.Int64>(2)
              ..[0] = w.shape[0]
              ..[1] = w.shape[1];
            cfg = pocket.kiss_fftnd_alloc(dims, 2, 0, ffi.nullptr, ffi.nullptr);
            malloc.free(dims);
          },
          run: () => pocket.kiss_fftnd(cfg, inp.cast(), out.cast()),
          output: () => out.asTypedList(w.outputLength),
          tearDown: () {
            pocket.free(cfg.cast());
            malloc.free(inp);
            malloc.free(out);
          },
        ),
      ];
    case WorkloadKind.batchC2c:
      final n = w.shape[0];
      late pocket.kiss_fft_cfg cfg;
      late ffi.Pointer<ffi.Double> inp, out;
      return [
        BenchCase(
          impl: Impl.pocketfft,
          variant: 'loop of kiss_fft (1 cfg, n=$n)',
          precision: 'f64',
          setUp: () {
            inp = allocD(w.inputLength)
              ..asTypedList(w.inputLength).setAll(0, input);
            out = allocD(w.outputLength);
            cfg = pocket.kiss_fft_alloc(n, 0, ffi.nullptr, ffi.nullptr);
          },
          run: () {
            for (var r = 0; r < w.howmany; r++) {
              final off = 2 * n * r;
              pocket.kiss_fft(cfg, (inp + off).cast(), (out + off).cast());
            }
          },
          output: () => out.asTypedList(w.outputLength),
          tearDown: () {
            pocket.free(cfg.cast());
            malloc.free(inp);
            malloc.free(out);
          },
        ),
      ];
    case WorkloadKind.dct2:
      return const [];
  }
}

// ---------------------------------------------------------------------------
// fftea (pure Dart)
// ---------------------------------------------------------------------------

Float64x2List _toComplexArray(Float64List interleaved) =>
    Float64x2List.fromList([
      for (var i = 0; i < interleaved.length; i += 2)
        Float64x2(interleaved[i], interleaved[i + 1]),
    ]);

Float64List _asInterleaved(Float64x2List c) =>
    Float64List.view(c.buffer, c.offsetInBytes, 2 * c.length);

BenchCase? _ffteaCase(Workload w, Float64List input) {
  switch (w.kind) {
    case WorkloadKind.c2c1d:
      final n = w.shape[0];
      final fft = fftea.FFT(n);
      final src = _toComplexArray(input);
      final work = Float64x2List(n);
      return BenchCase(
        impl: Impl.fftea,
        variant: 'FFT.inPlaceFft (+ copy-in of input)',
        precision: 'f64',
        setUp: () {},
        run: () {
          work.setAll(0, src);
          fft.inPlaceFft(work);
        },
        output: () => _asInterleaved(work),
      );
    case WorkloadKind.r2c1d:
      final fft = fftea.FFT(w.shape[0]);
      final src = Float64List.fromList(input);
      var last = Float64x2List(0);
      return BenchCase(
        impl: Impl.fftea,
        variant: 'FFT.realFft (full complex FFT of real input, allocates)',
        precision: 'f64',
        setUp: () {},
        run: () => last = fft.realFft(src),
        output: () => _asInterleaved(last),
      );
    case WorkloadKind.c2c2d:
      final a = w.shape[0], b = w.shape[1];
      final rowFft = fftea.FFT(b);
      final colFft = fftea.FFT(a);
      final src = _toComplexArray(input);
      final work = Float64x2List(a * b);
      final rows = [
        for (var r = 0; r < a; r++)
          Float64x2List.sublistView(work, r * b, (r + 1) * b),
      ];
      final col = Float64x2List(a);
      return BenchCase(
        impl: Impl.fftea,
        variant: 'row-column loop of inPlaceFft (written in harness)',
        precision: 'f64',
        setUp: () {},
        run: () {
          work.setAll(0, src);
          for (final row in rows) {
            rowFft.inPlaceFft(row);
          }
          for (var c = 0; c < b; c++) {
            for (var r = 0; r < a; r++) {
              col[r] = work[r * b + c];
            }
            colFft.inPlaceFft(col);
            for (var r = 0; r < a; r++) {
              work[r * b + c] = col[r];
            }
          }
        },
        output: () => _asInterleaved(work),
        note: 'fftea has no multi-dimensional API',
      );
    case WorkloadKind.batchC2c:
      final n = w.shape[0];
      final fft = fftea.FFT(n);
      final src = _toComplexArray(input);
      final work = Float64x2List(n * w.howmany);
      final rows = [
        for (var r = 0; r < w.howmany; r++)
          Float64x2List.sublistView(work, r * n, (r + 1) * n),
      ];
      return BenchCase(
        impl: Impl.fftea,
        variant: 'loop of inPlaceFft (+ copy-in of input)',
        precision: 'f64',
        setUp: () {},
        run: () {
          work.setAll(0, src);
          for (final row in rows) {
            fft.inPlaceFft(row);
          }
        },
        output: () => _asInterleaved(work),
      );
    case WorkloadKind.dct2:
      return null;
  }
}

// ---------------------------------------------------------------------------
// fft 0.5.1 (pure Dart, power-of-two, real input only)
// ---------------------------------------------------------------------------

BenchCase _fftPackageCase(Workload w, Float64List input) {
  final src = List<double>.of(input);
  var last = <Complex>[];
  return BenchCase(
    impl: Impl.fftPkg,
    variant: 'FFT.Transform (full complex FFT of real input, List<Complex>)',
    precision: 'f64',
    setUp: () {},
    run: () => last = fft_pkg.FFT.Transform(src),
    output: () {
      final m = w.outputLength ~/ 2;
      final out = Float64List(2 * m);
      for (var k = 0; k < m; k++) {
        out[2 * k] = last[k].real;
        out[2 * k + 1] = last[k].imaginary;
      }
      return out;
    },
  );
}
