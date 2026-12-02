#!/usr/bin/env bash
# Reproduces benchmark/RESULTS.md: builds the Dart runner ahead of time, runs
# the Dart and SciPy/NumPy benchmarks, and renders the report.
#
# Usage (from anywhere):
#   PYTHON=/path/to/python-with-numpy-scipy benchmark/run.sh          # full run
#   PYTHON=... benchmark/run.sh --quick   # smoke run, writes to $TMPDIR only
#   ROUNDS=5 PYTHON=... benchmark/run.sh  # more rounds (default 3)
#
# Requirements: Dart SDK >= 3.10 on PATH, system FFTW 3 double + single
# precision libraries with the threads API (e.g. Debian/Ubuntu
# libfftw3-double3 + libfftw3-single3), network access on first build (to fetch
# pub packages and pocketfft's prebuilt library), and Python 3 with numpy and
# scipy (set PYTHON if it is not `python3`).
#
# Timed sections are serialized with `flock "$BENCH_LOCK"` (default
# /tmp/dart_scientific_bench.lock) so that concurrent benchmark runs on the
# same machine never overlap.
set -euo pipefail

here="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python="${PYTHON:-python3}"
lock="${BENCH_LOCK:-/tmp/dart_scientific_bench.lock}"
rounds="${ROUNDS:-3}"

quick=()
if [[ "${1:-}" == "--quick" ]]; then
  quick=(--quick)
  rounds=1
  out="${TMPDIR:-/tmp}/fftw3_benchmark_quick"
  report="$out/RESULTS.md"
else
  out="$here/results"
  report="$here/RESULTS.md"
fi
mkdir -p "$out"

locked() {
  if command -v flock >/dev/null 2>&1; then
    flock "$lock" "$@"
  else
    echo "warning: flock not found, running without the benchmark lock" >&2
    "$@"
  fi
}

"$python" -c 'import numpy, scipy' || {
  echo "error: $python cannot import numpy and scipy (set PYTHON)" >&2
  exit 1
}

echo "== Building the Dart runner (AOT, dart build cli)" >&2
(
  cd "$here/dart"
  dart pub get >/dev/null
  dart build cli --target=bin/fft_bench.dart --output=build/fft_bench >/dev/null
)
exe="$here/dart/build/fft_bench/bundle/bin/fft_bench"

"$python" "$here/report.py" machine --out "$out/machine.json"

# Each round is a separate process and takes the lock separately, so other
# benchmark users can interleave between rounds but never overlap with us.
rm -f "$out"/dart-*.json "$out"/scipy-*.json
for ((i = 1; i <= rounds; i++)); do
  planning=()
  if ((i > 1)); then planning=(--no-planning); fi
  echo "== Dart benchmarks, round $i/$rounds (waiting for $lock)" >&2
  locked "$exe" --workloads "$here/workloads.json" --out "$out/dart-$i.json" \
    "${quick[@]}" "${planning[@]}"
  echo "== SciPy / NumPy benchmarks, round $i/$rounds (waiting for $lock)" >&2
  locked "$python" "$here/scipy_bench.py" --workloads "$here/workloads.json" \
    --out "$out/scipy-$i.json" "${quick[@]}"
done

"$python" "$here/report.py" render --dart "$out"/dart-*.json \
  --scipy "$out"/scipy-*.json --machine "$out/machine.json" \
  --notes "$here/interpretation.md" --out "$report"
echo "== Done: $report" >&2
