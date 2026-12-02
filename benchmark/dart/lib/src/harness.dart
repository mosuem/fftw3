/// Timing and statistics helpers shared by all benchmark cases.
library;

import 'dart:math' as math;

/// Timing parameters, loaded from `workloads.json` (`timing`).
class TimingConfig {
  const TimingConfig({
    this.warmupMs = 100,
    this.minSampleMs = 20,
    this.samples = 15,
    this.minSamples = 5,
    this.maxSecondsPerCase = 4.0,
  });

  factory TimingConfig.fromJson(Map<String, Object?> json) => TimingConfig(
    warmupMs: (json['warmup_ms'] as num?)?.toDouble() ?? 100,
    minSampleMs: (json['min_sample_ms'] as num?)?.toDouble() ?? 20,
    samples: (json['samples'] as num?)?.toInt() ?? 15,
    minSamples: (json['min_samples'] as num?)?.toInt() ?? 5,
    maxSecondsPerCase:
        (json['max_seconds_per_case'] as num?)?.toDouble() ?? 4.0,
  );

  /// Minimum wall time spent warming up a case before timing it.
  final double warmupMs;

  /// Each sample repeats the operation until at least this much time passed.
  final double minSampleMs;

  /// Target number of samples per case.
  final int samples;

  /// Samples always collected, even if [maxSecondsPerCase] is exceeded.
  final int minSamples;

  /// Soft per-case time budget for the sampling phase.
  final double maxSecondsPerCase;

  /// A much cheaper configuration for smoke runs (`--quick`).
  TimingConfig get quick => const TimingConfig(
    warmupMs: 5,
    minSampleMs: 2,
    samples: 3,
    minSamples: 1,
    maxSecondsPerCase: 0.3,
  );
}

/// Per-operation timing statistics in nanoseconds.
class Stats {
  Stats(List<double> perOpNs, this.itersPerSample)
    : samples = perOpNs.length,
      median = _quantile(perOpNs, 0.5),
      min = perOpNs.reduce(math.min),
      max = perOpNs.reduce(math.max),
      p25 = _quantile(perOpNs, 0.25),
      p75 = _quantile(perOpNs, 0.75);

  final int samples;
  final int itersPerSample;
  final double median;
  final double min;
  final double max;
  final double p25;
  final double p75;

  Map<String, Object?> toJson() => {
    'median_ns': median,
    'min_ns': min,
    'max_ns': max,
    'p25_ns': p25,
    'p75_ns': p75,
    'samples': samples,
    'iters_per_sample': itersPerSample,
  };
}

double _quantile(List<double> values, double q) {
  final sorted = [...values]..sort();
  final pos = (sorted.length - 1) * q;
  final lo = pos.floor();
  final hi = pos.ceil();
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/// Times [op] with a warmup phase followed by repeated samples.
///
/// Each sample runs [op] `iters` times back to back, where `iters` is
/// calibrated during warmup so that a sample lasts at least
/// [TimingConfig.minSampleMs]. Returns per-operation statistics.
Stats measure(void Function() op, TimingConfig cfg) {
  final sw = Stopwatch()..start();
  var warmCalls = 0;
  while (warmCalls < 3 || sw.elapsedMicroseconds < cfg.warmupMs * 1000) {
    op();
    warmCalls++;
  }
  final estNs = sw.elapsedMicroseconds * 1000.0 / warmCalls;
  final iters = math.max(1, (cfg.minSampleMs * 1e6 / estNs).ceil());

  final perOp = <double>[];
  final budget = Stopwatch()..start();
  final sample = Stopwatch();
  while (perOp.length < cfg.samples) {
    sample
      ..reset()
      ..start();
    for (var i = 0; i < iters; i++) {
      op();
    }
    sample.stop();
    perOp.add(sample.elapsedMicroseconds * 1000.0 / iters);
    if (perOp.length >= cfg.minSamples &&
        budget.elapsedMicroseconds > cfg.maxSecondsPerCase * 1e6) {
      break;
    }
  }
  return Stats(perOp, iters);
}

/// Times one-off operations (e.g. planning) [reps] times, each preceded by
/// [before] (untimed) and followed by [after] (untimed).
///
/// Stops early once [budgetSeconds] is exceeded, keeping at least one sample.
Stats measureOnce(
  void Function() op, {
  required int reps,
  required double budgetSeconds,
  void Function()? before,
  void Function()? after,
}) {
  final perOp = <double>[];
  final budget = Stopwatch()..start();
  final sw = Stopwatch();
  for (var i = 0; i < reps; i++) {
    before?.call();
    sw
      ..reset()
      ..start();
    op();
    sw.stop();
    after?.call();
    perOp.add(sw.elapsedMicroseconds * 1000.0);
    if (budget.elapsedMicroseconds > budgetSeconds * 1e6) {
      break;
    }
  }
  return Stats(perOp, 1);
}
