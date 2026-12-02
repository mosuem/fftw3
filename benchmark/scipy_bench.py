#!/usr/bin/env python3
"""SciPy / NumPy reference timings for the workloads in workloads.json.

Uses the same deterministic inputs and timing scheme as the Dart runner
(benchmark/dart). Writes a JSON file consumed by report.py.

    python scipy_bench.py --workloads workloads.json --out results/scipy.json
"""

import argparse
import json
import math
import platform
import statistics
import sys
import time

import numpy as np
import scipy
import scipy.fft


def make_input(n_total, complex_input):
    j = np.arange(n_total, dtype=np.float64)
    re = np.sin(0.37 * j + 0.1) + 0.5 * np.cos(1.31 * j)
    if not complex_input:
        return re
    im = 0.25 * np.cos(0.73 * j) - 0.1 * np.sin(2.11 * j)
    return re + 1j * im


def interleave(y):
    y = np.asarray(y).ravel()
    if np.iscomplexobj(y):
        return np.column_stack([y.real, y.imag]).ravel()
    return y.astype(np.float64)


def signature(flat):
    m = flat.size
    idx = sorted({0, 1, 2, 3, m // 3, m // 2, m - 2, m - 1})
    return {
        "energy": float(np.dot(flat, flat)),
        "indices": idx,
        "values": [float(flat[i]) for i in idx],
    }


def quantile(values, q):
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def measure(op, cfg):
    t0 = time.perf_counter_ns()
    calls = 0
    while calls < 3 or time.perf_counter_ns() - t0 < cfg["warmup_ms"] * 1e6:
        op()
        calls += 1
    est = (time.perf_counter_ns() - t0) / calls
    iters = max(1, math.ceil(cfg["min_sample_ms"] * 1e6 / est))
    per_op = []
    budget = time.perf_counter_ns()
    while len(per_op) < cfg["samples"]:
        s = time.perf_counter_ns()
        for _ in range(iters):
            op()
        per_op.append((time.perf_counter_ns() - s) / iters)
        if (len(per_op) >= cfg["min_samples"]
                and time.perf_counter_ns() - budget > cfg["max_seconds_per_case"] * 1e9):
            break
    return {
        "median_ns": statistics.median(per_op),
        "min_ns": min(per_op),
        "max_ns": max(per_op),
        "p25_ns": quantile(per_op, 0.25),
        "p75_ns": quantile(per_op, 0.75),
        "samples": len(per_op),
        "iters_per_sample": iters,
    }


def workloads(spec):
    for n in spec["c2c1d"]:
        yield ("c2c1d/%d" % n, "c2c1d", [n], 1)
    for n in spec["r2c1d"]:
        yield ("r2c1d/%d" % n, "r2c1d", [n], 1)
    for s in spec["c2c2d"]:
        yield ("c2c2d/%dx%d" % tuple(s), "c2c2d", list(s), 1)
    for n in spec["dct2"]:
        yield ("dct2/%d" % n, "dct2", [n], 1)
    for b in spec["batch_c2c"]:
        yield ("batch_c2c/%dx%d" % (b["howmany"], b["n"]), "batchC2c", [b["n"]], b["howmany"])


def nominal_flops(kind, shape, howmany):
    n = math.prod(shape)
    factor = 2.5 if kind in ("r2c1d", "dct2") else 5.0
    return factor * n * math.log2(n) * howmany


def cases(kind, shape, howmany, x):
    """Returns (impl, variant, fn) tuples; fn() returns the transform."""
    if kind == "c2c1d":
        return [
            ("scipy.fft", "fft (workers=1)", lambda: scipy.fft.fft(x)),
            ("numpy.fft", "fft", lambda: np.fft.fft(x)),
        ]
    if kind == "r2c1d":
        return [
            ("scipy.fft", "rfft (workers=1)", lambda: scipy.fft.rfft(x)),
            ("numpy.fft", "rfft", lambda: np.fft.rfft(x)),
        ]
    if kind == "c2c2d":
        x2 = x.reshape(shape)
        return [
            ("scipy.fft", "fft2 (workers=1)", lambda: scipy.fft.fft2(x2)),
            ("numpy.fft", "fft2", lambda: np.fft.fft2(x2)),
        ]
    if kind == "dct2":
        return [
            ("scipy.fft", "dct type=2, norm=None (workers=1)",
             lambda: scipy.fft.dct(x, type=2)),
        ]
    if kind == "batchC2c":
        x2 = x.reshape(howmany, shape[0])
        return [
            ("scipy.fft", "fft(axis=-1) on %dx%d array (workers=1)" % (howmany, shape[0]),
             lambda: scipy.fft.fft(x2, axis=-1)),
            ("numpy.fft", "fft(axis=-1) on %dx%d array" % (howmany, shape[0]),
             lambda: np.fft.fft(x2, axis=-1)),
        ]
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--filter")
    args = ap.parse_args()

    with open(args.workloads) as f:
        spec = json.load(f)
    cfg = dict(spec["timing"])
    if args.quick:
        cfg = {"warmup_ms": 5, "min_sample_ms": 2, "samples": 3,
               "min_samples": 1, "max_seconds_per_case": 0.3}

    results, signatures = [], {}
    failures = 0
    for wid, kind, shape, howmany in workloads(spec):
        if args.filter and args.filter not in wid:
            continue
        n_total = math.prod(shape) * howmany
        x = make_input(n_total, kind in ("c2c1d", "c2c2d", "batchC2c"))
        print("== " + wid, file=sys.stderr)
        outputs = []
        for impl, variant, fn in cases(kind, shape, howmany, x):
            flat = interleave(fn())
            outputs.append(flat)
            # All Python implementations must agree with the first one; the
            # cross-language check against the Dart reference is in report.py.
            err = float(np.linalg.norm(flat - outputs[0]) / np.linalg.norm(outputs[0]))
            rec = {
                "workload": wid, "kind": kind, "shape": shape, "howmany": howmany,
                "impl": impl, "variant": variant, "precision": "f64",
                "nominal_flops": nominal_flops(kind, shape, howmany),
                "rel_l2_error_vs_first": err,
            }
            if err > 1e-9:
                rec["status"] = "mismatch"
                failures += 1
            else:
                rec["status"] = "ok"
                rec.update(measure(fn, cfg))
                print("  %12.2f us  %s | %s" % (rec["median_ns"] / 1e3, impl, variant),
                      file=sys.stderr)
            results.append(rec)
        signatures[wid] = signature(outputs[0])

    doc = {
        "generated_by": "benchmark/scipy_bench.py",
        "mode": "quick" if args.quick else "full",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "timing": cfg,
        "results": results,
        "signatures": signatures,
    }
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1)
    print("Wrote %s (%d failing cases)." % (args.out, failures), file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
