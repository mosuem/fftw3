/// Workload definitions, deterministic inputs, and correctness checks.
library;

import 'dart:math' as math;
import 'dart:typed_data';

/// Workload kinds, mirrored in `benchmark/scipy_bench.py`.
enum WorkloadKind { c2c1d, r2c1d, c2c2d, dct2, batchC2c }

/// One benchmark problem (transform type + size).
class Workload {
  Workload(this.kind, this.shape, {this.howmany = 1});

  final WorkloadKind kind;

  /// Logical transform shape (1 entry for 1D, 2 for 2D).
  final List<int> shape;

  /// Number of independent transforms (only for [WorkloadKind.batchC2c]).
  final int howmany;

  /// Stable identifier shared with the SciPy script.
  String get id => switch (kind) {
    WorkloadKind.c2c1d => 'c2c1d/${shape[0]}',
    WorkloadKind.r2c1d => 'r2c1d/${shape[0]}',
    WorkloadKind.c2c2d => 'c2c2d/${shape[0]}x${shape[1]}',
    WorkloadKind.dct2 => 'dct2/${shape[0]}',
    WorkloadKind.batchC2c => 'batch_c2c/${howmany}x${shape[0]}',
  };

  /// Elements per transform.
  int get n => shape.fold(1, (a, b) => a * b);

  bool get complexInput =>
      kind == WorkloadKind.c2c1d ||
      kind == WorkloadKind.c2c2d ||
      kind == WorkloadKind.batchC2c;

  /// Number of input scalars (`double`s).
  int get inputLength => (complexInput ? 2 : 1) * n * howmany;

  /// Number of output scalars (`double`s) compared between implementations.
  int get outputLength => switch (kind) {
    WorkloadKind.r2c1d => 2 * (shape[0] ~/ 2 + 1),
    WorkloadKind.dct2 => shape[0],
    _ => 2 * n * howmany,
  };

  /// Nominal floating point operation count used for "mflops", following the
  /// benchFFT convention: `5 N log2 N` for complex and `2.5 N log2 N` for real
  /// transforms (N = total elements per transform), times [howmany].
  double get nominalFlops {
    final perTransform = n * math.log(n) / math.ln2;
    final factor = complexInput ? 5.0 : 2.5;
    return factor * perTransform * howmany;
  }

  /// Deterministic input, identical to `make_input` in `scipy_bench.py`.
  ///
  /// Element `j` (flattened, row-major) has
  /// `re = sin(0.37 j + 0.1) + 0.5 cos(1.31 j)` and, for complex inputs,
  /// `im = 0.25 cos(0.73 j) - 0.1 sin(2.11 j)`, interleaved `[re, im]`.
  Float64List makeInput() {
    final count = n * howmany;
    if (complexInput) {
      final out = Float64List(2 * count);
      for (var j = 0; j < count; j++) {
        out[2 * j] = _re(j);
        out[2 * j + 1] = 0.25 * math.cos(0.73 * j) - 0.1 * math.sin(2.11 * j);
      }
      return out;
    }
    final out = Float64List(count);
    for (var j = 0; j < count; j++) {
      out[j] = _re(j);
    }
    return out;
  }

  static double _re(int j) =>
      math.sin(0.37 * j + 0.1) + 0.5 * math.cos(1.31 * j);

  /// Validates [reference] against a direct O(N) evaluation of a handful of
  /// output bins. Throws [StateError] on mismatch.
  void checkAgainstDirectSum(Float64List input, Float64List reference) {
    var l1 = 0.0;
    for (final v in input) {
      l1 += v.abs();
    }
    final tol = 1e-11 * l1 + 1e-12;
    void expectBin(String label, double re, double im, int outIndex) {
      final dr = re - reference[outIndex];
      final di =
          im - (kind == WorkloadKind.dct2 ? 0.0 : reference[outIndex + 1]);
      final err = math.sqrt(dr * dr + di * di);
      if (!(err <= tol)) {
        throw StateError(
          '$id: reference bin $label differs from direct DFT by $err '
          '(tolerance $tol).',
        );
      }
    }

    switch (kind) {
      case WorkloadKind.c2c1d:
      case WorkloadKind.r2c1d:
        final len = shape[0];
        final bins = kind == WorkloadKind.c2c1d ? len : len ~/ 2 + 1;
        for (final k in _pickBins(bins)) {
          final (re, im) = _dft1d(input, 0, len, k, complexInput);
          expectBin('k=$k', re, im, 2 * k);
        }
      case WorkloadKind.dct2:
        final len = shape[0];
        for (final k in _pickBins(len)) {
          var s = 0.0;
          for (var j = 0; j < len; j++) {
            final m = ((2 * j + 1) * k) % (4 * len);
            s += input[j] * math.cos(math.pi * m / (2 * len));
          }
          expectBin('k=$k', 2 * s, 0, k);
        }
      case WorkloadKind.c2c2d:
        final a = shape[0], b = shape[1];
        final pairs = <(int, int)>{
          (0, 0),
          (1, 0),
          (0, 1),
          (a ~/ 3, b ~/ 2),
          (a - 1, b - 1),
        };
        for (final (k1, k2) in pairs) {
          var sr = 0.0, si = 0.0;
          for (var j1 = 0; j1 < a; j1++) {
            for (var j2 = 0; j2 < b; j2++) {
              final idx = 2 * (j1 * b + j2);
              final phase =
                  -2 * math.pi * (((j1 * k1) % a) / a + ((j2 * k2) % b) / b);
              final c = math.cos(phase), s = math.sin(phase);
              sr += input[idx] * c - input[idx + 1] * s;
              si += input[idx] * s + input[idx + 1] * c;
            }
          }
          expectBin('($k1,$k2)', sr, si, 2 * (k1 * b + k2));
        }
      case WorkloadKind.batchC2c:
        final len = shape[0];
        for (final row in {0, howmany ~/ 2, howmany - 1}) {
          for (final k in _pickBins(len)) {
            final (re, im) = _dft1d(input, row * len, len, k, true);
            expectBin('row=$row,k=$k', re, im, 2 * (row * len + k));
          }
        }
    }
  }

  static Iterable<int> _pickBins(int m) =>
      {0, 1, 2, m ~/ 3, m ~/ 2, m - 1}.where((k) => k >= 0 && k < m);

  static (double, double) _dft1d(
    Float64List x,
    int offset,
    int n,
    int k,
    bool complex,
  ) {
    var sr = 0.0, si = 0.0;
    for (var j = 0; j < n; j++) {
      final phase = -2 * math.pi * ((j * k) % n) / n;
      final c = math.cos(phase), s = math.sin(phase);
      final xr = complex ? x[2 * (offset + j)] : x[offset + j];
      final xi = complex ? x[2 * (offset + j) + 1] : 0.0;
      sr += xr * c - xi * s;
      si += xr * s + xi * c;
    }
    return (sr, si);
  }

  /// Compact signature of an output, compared against SciPy in the report:
  /// a few scalars plus the energy `sum(y^2)`.
  Map<String, Object?> signature(Float64List out) {
    var energy = 0.0;
    for (final v in out) {
      energy += v * v;
    }
    final m = out.length;
    final idx = {0, 1, 2, 3, m ~/ 3, m ~/ 2, m - 2, m - 1}.toList()..sort();
    return {
      'energy': energy,
      'indices': idx,
      'values': [for (final i in idx) out[i]],
    };
  }
}

/// Relative L2 error `||y - ref|| / ||ref||` over `ref.length` scalars.
double relativeError(List<double> y, Float64List ref) {
  var num = 0.0, den = 0.0;
  for (var i = 0; i < ref.length; i++) {
    final d = y[i] - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return math.sqrt(num / den);
}

/// Parses the workload lists from `workloads.json`.
List<Workload> parseWorkloads(Map<String, Object?> json) {
  final out = <Workload>[];
  for (final n in json['c2c1d'] as List) {
    out.add(Workload(WorkloadKind.c2c1d, [n as int]));
  }
  for (final n in json['r2c1d'] as List) {
    out.add(Workload(WorkloadKind.r2c1d, [n as int]));
  }
  for (final s in json['c2c2d'] as List) {
    out.add(
      Workload(WorkloadKind.c2c2d, [for (final d in s as List) d as int]),
    );
  }
  for (final n in json['dct2'] as List) {
    out.add(Workload(WorkloadKind.dct2, [n as int]));
  }
  for (final b in json['batch_c2c'] as List) {
    final m = b as Map;
    out.add(
      Workload(WorkloadKind.batchC2c, [
        m['n'] as int,
      ], howmany: m['howmany'] as int),
    );
  }
  return out;
}
