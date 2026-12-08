// Benchmark runner comparing package:fftw3 with other Dart FFT packages.
//
// Usage (see ../run.sh, which builds this with `dart build cli` for AOT):
//
//   fft_bench --workloads ../workloads.json --out results/dart.json [--quick]
//             [--filter c2c1d/1024] [--no-planning]
import 'dart:convert';
import 'dart:io';

import 'package:fftw3_benchmark/src/cases.dart';
import 'package:fftw3_benchmark/src/harness.dart';
import 'package:fftw3_benchmark/src/workloads.dart';
import 'package:fftw3/fftw3.dart'
    show FFTW_ESTIMATE, FFTW_MEASURE, FftPlan, FftPlanF32;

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
        'fresh_wisdom': c.freshWisdom,
      };
      try {
        if (c.freshWisdom) _forgetWisdom();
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
          before: _forgetWisdom,
        );
        planningResults.add({
          'workload': w.id,
          'precision': f32 ? 'f32' : 'f64',
          'flags': measureFlag ? 'MEASURE' : 'ESTIMATE',
          'wisdom_reset': true,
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

/// Forgets the accumulated wisdom of both precisions, so that ESTIMATE plans
/// and planning times do not depend on the cases that ran before.
void _forgetWisdom() {
  FftPlan.forgetWisdom();
  FftPlanF32.forgetWisdom();
}
