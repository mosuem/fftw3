// Benchmark runner comparing package:fftw3 with other Dart FFT packages.
//
// Usage (see ../run.sh, which builds this with `dart build cli` for AOT):
//
//   fft_bench --workloads ../workloads.json --out results/dart.json [--quick]
//             [--filter c2c1d/1024] [--no-planning]
import 'dart:convert';
import 'dart:ffi' as ffi;
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:fftw3_benchmark/src/cases.dart';
import 'package:fftw3_benchmark/src/harness.dart';
import 'package:fftw3_benchmark/src/workloads.dart';
import 'package:fftw3/fftw3.dart' show FFTW_ESTIMATE, FFTW_MEASURE;

const _tolerance = {'f64': 1e-9, 'f32': 5e-5};

void main(List<String> args) {
  String? workloadsPath, outPath, filter;
  var quick = false;
  var planning = true;
  for (var i = 0; i < args.length; i++) {
    switch (args[i]) {
      case '--workloads':
        workloadsPath = args[++i];
      case '--out':
        outPath = args[++i];
      case '--filter':
        filter = args[++i];
      case '--quick':
        quick = true;
      case '--no-planning':
        planning = false;
      default:
        stderr.writeln('Unknown argument: ${args[i]}');
        exit(64);
    }
  }
  if (workloadsPath == null || outPath == null) {
    stderr.writeln('Usage: fft_bench --workloads <json> --out <json>');
    exit(64);
  }

  final spec =
      jsonDecode(File(workloadsPath).readAsStringSync())
          as Map<String, Object?>;
  var timing = TimingConfig.fromJson(spec['timing'] as Map<String, Object?>);
  if (quick) timing = timing.quick;
  final fftPackageMaxN = spec['fft_package_max_n'] as int;
  final workloads = parseWorkloads(
    spec,
  ).where((w) => filter == null || w.id.contains(filter)).toList();

  final native = _NativeInfo.load();
  final results = <Map<String, Object?>>[];
  final planningResults = <Map<String, Object?>>[];
  final signatures = <String, Object?>{};
  var failures = 0;

  for (final w in workloads) {
    final input = w.makeInput();
    final reference = computeReference(w, input);
    w.checkAgainstDirectSum(input, reference);
    signatures[w.id] = w.signature(reference);
    stderr.writeln('== ${w.id} (reference verified against direct DFT)');

    for (final c in casesFor(w, input, fftPackageMaxN: fftPackageMaxN)) {
      final record = <String, Object?>{
        'workload': w.id,
        'kind': w.kind.name,
        'shape': w.shape,
        'howmany': w.howmany,
        'impl': c.impl,
        'variant': c.variant,
        'precision': c.precision,
        'nominal_flops': w.nominalFlops,
        if (c.note != null) 'note': c.note,
        'fresh_wisdom': c.freshWisdom && native.canForgetWisdom,
      };
      try {
        if (c.freshWisdom) native.forgetWisdom();
        c.setUp();
        c.run();
        final err = relativeError(c.output(), reference);
        record['rel_l2_error'] = err;
        if (!(err <= _tolerance[c.precision]!)) {
          record['status'] = 'mismatch';
          failures++;
          stderr.writeln('  MISMATCH ${c.impl} | ${c.variant}: err=$err');
        } else {
          final stats = measure(c.run, timing);
          record['status'] = 'ok';
          record.addAll(stats.toJson());
          stderr.writeln(
            '  ${(stats.median / 1000).toStringAsFixed(2).padLeft(12)} us  '
            '${c.impl} | ${c.variant} | ${c.precision} (err ${err.toStringAsExponential(1)})',
          );
        }
      } catch (e) {
        record['status'] = 'error';
        record['error'] = '$e';
        failures++;
        stderr.writeln('  ERROR ${c.impl} | ${c.variant}: $e');
      } finally {
        try {
          c.tearDown?.call();
        } catch (_) {}
      }
      results.add(record);
    }

    // Planning cost of the high-level API, starting from empty wisdom.
    for (final f32 in planning ? [false, true] : const <bool>[]) {
      for (final flags in [FFTW_ESTIMATE, FFTW_MEASURE]) {
        final measureFlag = flags == FFTW_MEASURE;
        final stats = measureOnce(
          () => planOnce(w, flags, f32: f32),
          reps: quick ? 1 : (measureFlag ? 5 : 9),
          budgetSeconds: quick ? 0.1 : (measureFlag ? 8 : 2),
          before: native.forgetWisdom,
        );
        planningResults.add({
          'workload': w.id,
          'precision': f32 ? 'f32' : 'f64',
          'flags': measureFlag ? 'MEASURE' : 'ESTIMATE',
          'wisdom_reset': native.canForgetWisdom,
          ...stats.toJson(),
        });
        stderr.writeln(
          '  plan ${f32 ? 'f32' : 'f64'} ${measureFlag ? 'MEASURE ' : 'ESTIMATE'}: '
          '${(stats.median / 1000).toStringAsFixed(1)} us',
        );
      }
    }
  }

  final doc = {
    'generated_by': 'benchmark/dart/bin/fft_bench.dart',
    'mode': quick ? 'quick' : 'full',
    'dart_version': Platform.version,
    'fftw_version': native.version,
    'fftwf_version': native.versionF,
    'timing': {
      'warmup_ms': timing.warmupMs,
      'min_sample_ms': timing.minSampleMs,
      'samples': timing.samples,
      'min_samples': timing.minSamples,
      'max_seconds_per_case': timing.maxSecondsPerCase,
    },
    'results': results,
    'planning': planningResults,
    'signatures': signatures,
  };
  File(outPath)
    ..createSync(recursive: true)
    ..writeAsStringSync(const JsonEncoder.withIndent(' ').convert(doc));
  stderr.writeln('Wrote $outPath ($failures failing cases).');
  if (failures > 0) exitCode = 1;
}

/// Version strings and wisdom control looked up from the same system FFTW
/// libraries that `package:fftw3` loads in `buildMode: system`.
class _NativeInfo {
  _NativeInfo(this._d, this._f);

  static _NativeInfo load() {
    ffi.DynamicLibrary? open(String name) {
      try {
        return ffi.DynamicLibrary.open(name);
      } catch (_) {
        return null;
      }
    }

    return _NativeInfo(
      open('libfftw3_threads.so.3'),
      open('libfftw3f_threads.so.3'),
    );
  }

  final ffi.DynamicLibrary? _d;
  final ffi.DynamicLibrary? _f;

  String? _string(ffi.DynamicLibrary? lib, String symbol) {
    try {
      return lib?.lookup<Utf8>(symbol).toDartString();
    } catch (_) {
      return null;
    }
  }

  String? get version => _string(_d, 'fftw_version');
  String? get versionF => _string(_f, 'fftwf_version');

  late final void Function()? _forgetD = _fn(_d, 'fftw_forget_wisdom');
  late final void Function()? _forgetF = _fn(_f, 'fftwf_forget_wisdom');

  void Function()? _fn(ffi.DynamicLibrary? lib, String symbol) {
    try {
      return lib?.lookupFunction<ffi.Void Function(), void Function()>(symbol);
    } catch (_) {
      return null;
    }
  }

  bool get canForgetWisdom => _forgetD != null && _forgetF != null;

  void forgetWisdom() {
    _forgetD?.call();
    _forgetF?.call();
  }
}
