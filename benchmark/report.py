#!/usr/bin/env python3
"""Collects machine info and renders benchmark/RESULTS.md.

    python report.py machine --out results/machine.json
    python report.py render --dart results/dart.json --scipy results/scipy.json \
        --machine results/machine.json --notes interpretation.md --out RESULTS.md

Standard library only.
"""

import argparse
import datetime
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False,
                              timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prebuilt_info():
    """Tag and x64 SIMD flags of the prebuilt FFTW libraries (`buildMode: fetch`)."""
    info = {}
    try:
        with open(os.path.join(REPO, "lib", "src", "hook_helpers", "hashes.dart")) as f:
            m = re.search(r"const String version = '([^']+)';", f.read())
        if m:
            info["tag"] = m.group(1)
    except OSError:
        pass
    try:
        with open(os.path.join(REPO, ".github", "workflows", "artifacts-build.yml")) as f:
            text = f.read()
        # The Linux x64 matrix entry of the shared library build.
        m = re.search(r"- arch: x64\n(?:\s+\w+: .*\n)*?\s+simd_flags: (.*)\n", text)
        if m:
            info["x64_simd_flags"] = m.group(1).strip()
    except OSError:
        pass
    return info


def collect_machine(out):
    lscpu = _run(["lscpu"])
    fields = {}
    for line in lscpu.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    flags = set(fields.get("Flags", "").split())
    simd = [f for f in ("sse2", "avx", "avx2", "fma", "avx512f") if f in flags]
    os_name = ""
    if os.path.exists("/etc/os-release"):
        with open("/etc/os-release") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    os_name = line.split("=", 1)[1].strip().strip('"')
    prebuilt = prebuilt_info()
    info = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "cpu": fields.get("Model name", platform.processor()),
        "cpus": fields.get("CPU(s)", ""),
        "threads_per_core": fields.get("Thread(s) per core", ""),
        "hypervisor": fields.get("Hypervisor vendor", ""),
        "l1d": fields.get("L1d cache", ""),
        "l2": fields.get("L2 cache", ""),
        "l3": fields.get("L3 cache", ""),
        "cpu_simd_flags": simd,
        "os": os_name,
        "kernel": platform.release(),
        "dart": _run(["dart", "--version"]),
        "fftw_prebuilt": prebuilt,
        "load_average_at_start": open("/proc/loadavg").read().split()[:3]
        if os.path.exists("/proc/loadavg") else [],
    }
    with open(out, "w") as f:
        json.dump(info, f, indent=1)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

OURS = "fftw3 (ours)"
BASELINE_VARIANT = "FftPlan.execute (AlignedBuffer, zero-copy), MEASURE"

GROUPS = [
    ("c2c1d", "Complex 1D forward (C2C)"),
    ("r2c1d", "Real 1D forward (R2C)"),
    ("c2c2d", "Complex 2D forward (C2C)"),
    ("dct2", "DCT-II (FFTW `REDFT10`, unnormalized)"),
    ("batch_c2c", "Batched small complex 1D (C2C)"),
]


def fmt_time(ns):
    if ns is None:
        return "-"
    if ns < 1e3:
        return "%.0f ns" % ns
    if ns < 1e6:
        return ("%.2f µs" if ns < 1e4 else "%.1f µs" if ns < 1e5 else "%.0f µs") % (ns / 1e3)
    if ns < 1e9:
        return ("%.2f ms" if ns < 1e7 else "%.1f ms" if ns < 1e8 else "%.0f ms") % (ns / 1e6)
    return "%.2f s" % (ns / 1e9)


def spread(r):
    """Half the range of the per-round medians, relative to the median."""
    meds = r.get("round_medians_ns") or [r["median_ns"]]
    return "±%.1f%%" % (100.0 * (max(meds) - min(meds)) / 2 / r["median_ns"])


def iqr(r):
    return "±%.1f%%" % (100.0 * r["within_round_iqr"] / 2)


def mflops(r):
    return "%.0f" % (r["nominal_flops"] / (r["median_ns"] / 1e3))


def check_signatures(dart_sig, py_sig):
    """Max abs difference of sampled outputs, relative to the RMS output."""
    out = {}
    for wid, d in dart_sig.items():
        p = py_sig.get(wid)
        if p is None or d["indices"] != p["indices"]:
            out[wid] = None
            continue
        m = d["indices"][-1] + 1
        rms = math.sqrt(d["energy"] / m)
        diff = max(abs(a - b) for a, b in zip(d["values"], p["values"])) / rms
        ediff = abs(d["energy"] - p["energy"]) / d["energy"]
        out[wid] = max(diff, ediff)
    return out


def load_rounds(paths):
    """Merges several runs of the same benchmark into one document.

    Per case: median = median of the per-round medians, min = overall min,
    and the per-round medians are kept for the across-round spread.
    """
    docs = []
    for p in paths:
        with open(p) as f:
            docs.append(json.load(f))
    merged = dict(docs[0])
    merged["rounds"] = len(docs)
    cases = {}
    for d in docs:
        for r in d["results"]:
            key = (r["workload"], r["impl"], r["variant"], r["precision"])
            cases.setdefault(key, []).append(r)
    results = []
    for rs in cases.values():
        r = dict(rs[0])
        if len(rs) != len(docs) or any(x.get("status") != "ok" for x in rs):
            bad = next((x for x in rs if x.get("status") != "ok"), rs[0])
            r["status"] = bad.get("status", "missing")
            if bad.get("error"):
                r["error"] = bad["error"]
            results.append(r)
            continue
        meds = [x["median_ns"] for x in rs]
        r["round_medians_ns"] = meds
        r["median_ns"] = statistics.median(meds)
        r["min_ns"] = min(x["min_ns"] for x in rs)
        r["within_round_iqr"] = max(
            (x["p75_ns"] - x["p25_ns"]) / x["median_ns"] for x in rs)
        results.append(r)
    merged["results"] = results
    merged["planning"] = [p for d in docs for p in d.get("planning", [])]
    return merged


def group_key(wid):
    return wid.split("/", 1)[0]


def render(args):
    dart = load_rounds(args.dart)
    py = load_rounds(args.scipy)
    with open(args.machine) as f:
        machine = json.load(f)
    notes = ""
    if args.notes and os.path.exists(args.notes):
        with open(args.notes) as f:
            notes = f.read().strip()

    rows = dart["results"] + py["results"]
    by_wl = {}
    for r in rows:
        by_wl.setdefault(r["workload"], []).append(r)
    order = list(dict.fromkeys(r["workload"] for r in dart["results"]))
    sig = check_signatures(dart["signatures"], py["signatures"])
    bad = [r for r in rows if r.get("status") != "ok"]

    L = []
    w = L.append
    w("# fftw3 benchmark results")
    w("")
    w("Generated by `benchmark/run.sh` on %s (%s run). Please do not edit this "
      "file by hand, but rerun the script instead. The interpretation section "
      "comes from `benchmark/interpretation.md`." % (machine["date_utc"], dart["mode"]))
    w("")
    w("## Summary (median time per transform, lower is better)")
    w("")
    w("\"Ours\" is `FftPlan.execute` on `AlignedBuffer` with an `FFTW_MEASURE` "
      "plan (f64), and `FftPlanF32.execute` (f32). The competitors use their "
      "fastest planned or reusable API. Everything is single-threaded.")
    w("")
    head_cols = [
        ("ours f64", lambda r: r["impl"] == OURS and r["variant"] == BASELINE_VARIANT),
        ("ours f32", lambda r: r["impl"] == OURS and r["variant"].startswith("FftPlanF32") and r["variant"].endswith("MEASURE")),
        ("ours one-shot f64", lambda r: r["impl"] == OURS and "one-shot" in r["variant"]),
        ("pocketfft 0.2.0", lambda r: r["impl"].startswith("pocketfft") and "one-shot" not in r["variant"]),
        ("fftea 1.5.0+1", lambda r: r["impl"].startswith("fftea")),
        ("fft 0.5.1", lambda r: r["impl"].startswith("fft 0.5.1")),
        ("scipy.fft", lambda r: r["impl"] == "scipy.fft"),
        ("numpy.fft", lambda r: r["impl"] == "numpy.fft"),
    ]
    w("| workload | " + " | ".join(c for c, _ in head_cols) + " |")
    w("|---|" + "---:|" * len(head_cols))
    for wid in order:
        cells = []
        base = next((r for r in by_wl[wid] if head_cols[0][1](r) and r.get("status") == "ok"), None)
        for _, pred in head_cols:
            r = next((r for r in by_wl[wid] if pred(r) and r.get("status") == "ok"), None)
            if r is None:
                cells.append("-")
            elif base is None or r is base:
                cells.append(fmt_time(r["median_ns"]))
            else:
                cells.append("%s (%.2g×)" % (fmt_time(r["median_ns"]), r["median_ns"] / base["median_ns"]))
        w("| `%s` | %s |" % (wid, " | ".join(cells)))
    w("")
    w("(×) is the time relative to ours f64, so > 1 means slower than ours.")
    w("")

    w("## Machine and versions")
    w("")
    w("| | |")
    w("|---|---|")
    w("| CPU | %s (%s logical CPUs, %s threads/core%s) |" % (
        machine["cpu"], machine["cpus"], machine["threads_per_core"],
        ", %s VM" % machine["hypervisor"] if machine.get("hypervisor") else ""))
    w("| Caches | L1d %s, L2 %s, L3 %s |" % (machine["l1d"], machine["l2"], machine["l3"]))
    w("| CPU SIMD flags | %s |" % ", ".join(machine["cpu_simd_flags"]))
    w("| OS / kernel | %s / %s |" % (machine["os"], machine["kernel"]))
    w("| Load average at start | %s |" % " ".join(machine["load_average_at_start"]))
    w("| Dart | %s |" % dart["dart_version"])
    pre = machine.get("fftw_prebuilt", {})
    w("| FFTW (prebuilt, default `buildMode: fetch`) | `%s`, x64 configured with `%s`, tree-shaken by `dart build cli` |" % (
        pre.get("tag", "unknown"), pre.get("x64_simd_flags", "unknown")))
    w("| pocketfft (pub.dev) | 0.2.0, default `buildMode: fetch` (prebuilt linux-x64 library from the package's GitHub release) |")
    w("| fftea / fft (pub.dev) | 1.5.0+1 / 0.5.1 (pure Dart) |")
    w("| Python / NumPy / SciPy | %s / %s / %s |" % (py["python_version"], py["numpy_version"], py["scipy_version"]))
    w("")

    t = dart["timing"]
    w("## Methodology")
    w("")
    w("- The Dart runner (`benchmark/dart`) is compiled ahead of time with "
      "`dart build cli`, the successor of `dart compile exe` (which refuses "
      "packages with build hooks). SciPy/NumPy run in CPython, and their "
      "interpreter overhead per call (~1-3 µs) is included.")
    w("- For timing, each case warms up for ≥ %g ms, then calibrates an inner "
      "repeat count so that one sample lasts ≥ %g ms, then takes %d samples "
      "(≥ %d, ~%g s budget) and uses their median. The whole suite runs %d "
      "times in separate processes, so FFTW_MEASURE plans are selected again "
      "in each round. The reported median is the median of the round medians, "
      "\"across rounds\" is half the range of the round medians, \"within "
      "round\" is the worst half-IQR of the samples inside one round, and min "
      "is the fastest sample seen. Dart uses `Stopwatch`, Python uses "
      "`time.perf_counter_ns`." % (
          t["warmup_ms"], t["min_sample_ms"], t["samples"], t["min_samples"],
          t["max_seconds_per_case"], dart["rounds"]))
    w("- \"MFLOPS\" follows the benchFFT convention: `5 N log2 N / t[µs]` for "
      "complex and `2.5 N log2 N / t[µs]` for real transforms (R2C, DCT-II), "
      "where N is the number of elements per transform (the product of the "
      "dims for 2D), times the batch count. It is a normalized speed, not an "
      "actual flop count.")
    w("- Everything is single-threaded. FFTW plans use 1 thread by default, "
      "`scipy.fft` defaults to `workers=1`, NumPy and pocketfft are "
      "single-threaded, and fftea/fft are pure Dart on one isolate.")
    w("- Everything is f64, except the rows labelled f32 (`FftPlanF32`). No "
      "competitor offers f32.")
    w("- Inputs are deterministic. For element `j` (row-major): "
      "`re = sin(0.37 j + 0.1) + 0.5 cos(1.31 j)`, "
      "`im = 0.25 cos(0.73 j) - 0.1 sin(2.11 j)` (complex inputs only).")
    w("- Before any timing, every case has to pass a correctness check. The "
      "reference is computed with raw FFTW (f64, ESTIMATE) and checked against "
      "a direct O(N) DFT evaluation of several output bins. Every case is then "
      "compared with the reference (relative L2 error ≤ 1e-9 for f64, ≤ 5e-5 "
      "for f32), and is not timed if it fails. The Python implementations are "
      "compared with each other, and the SciPy output is cross-checked against "
      "the Dart reference through sampled outputs plus total energy. All "
      "transforms are forward and unnormalized with the `e^{-2πi jk/n}` sign "
      "convention, so nothing had to be rescaled. For implementations which "
      "return the full spectrum of a real input (fftea, fft), only the first "
      "`n/2+1` bins are compared.")
    w("- `FFTW_ESTIMATE` planning silently reuses accumulated FFTW wisdom, so "
      "every ESTIMATE case (and the one-shot helpers) starts with "
      "`fftw_forget_wisdom()`. The MEASURE cases share wisdom with each other, "
      "which gives the same plan. The planning times below are measured from "
      "empty wisdom, with each repetition preceded by "
      "`fftw_forget_wisdom`/`fftwf_forget_wisdom`.")
    w("- Timed runs are serialized with "
      "`flock /tmp/dart_scientific_bench.lock`. The machine is a shared VM "
      "with other work running though, so expect a few percent of noise. "
      "Compare orders of magnitude and consistent trends, not 5% differences.")
    w("")

    w("### Correctness summary")
    w("")
    ok = sum(1 for r in rows if r.get("status") == "ok")
    w("- %d of %d cases passed the correctness check and were timed." % (ok, len(rows)))
    for r in bad:
        w("- Not timed: `%s` %s / %s: %s %s" % (r["workload"], r["impl"], r["variant"],
                                                r.get("status"), r.get("error", "")))
    worst = max((v for v in sig.values() if v is not None), default=float("nan"))
    missing = [k for k, v in sig.items() if v is None]
    w("- SciPy vs Dart reference (sampled outputs + energy, relative to RMS "
      "output): worst %.1e over %d workloads%s." % (
          worst, len(sig), "; missing: %s" % ", ".join(missing) if missing else ""))
    errs = [r["rel_l2_error"] for r in dart["results"] if "rel_l2_error" in r]
    f64e = [r["rel_l2_error"] for r in dart["results"] if r.get("precision") == "f64" and "rel_l2_error" in r]
    f32e = [r["rel_l2_error"] for r in dart["results"] if r.get("precision") == "f32" and "rel_l2_error" in r]
    if errs:
        w("- Worst relative L2 error vs reference: f64 %.1e, f32 %.1e." % (max(f64e), max(f32e)))
    w("")

    if notes:
        w("## Interpretation")
        w("")
        w(notes)
        w("")

    w("## Detailed results")
    w("")
    w("\"vs ours\" is the median time divided by ours f64 `FftPlan.execute` "
      "MEASURE (> 1 is slower).")
    w("")
    for g, title in GROUPS:
        wids = [x for x in order if group_key(x) == g]
        if not wids:
            continue
        w("### %s" % title)
        w("")
        for wid in wids:
            rs = by_wl[wid]
            base = next((r for r in rs if r["impl"] == OURS and r["variant"] == BASELINE_VARIANT and r.get("status") == "ok"), None)
            w("#### `%s`" % wid)
            w("")
            w("| implementation | variant | prec | median | across rounds | within round | min | MFLOPS | vs ours |")
            w("|---|---|---|---:|---:|---:|---:|---:|---:|")
            for r in rs:
                if r.get("status") != "ok":
                    w("| %s | %s | %s | not timed (%s) | | | | | |" % (r["impl"], r["variant"], r["precision"], r.get("status")))
                    continue
                rel = "%.2f" % (r["median_ns"] / base["median_ns"]) if base else "-"
                w("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    r["impl"], r["variant"], r["precision"], fmt_time(r["median_ns"]),
                    spread(r), iqr(r), fmt_time(r["min_ns"]), mflops(r), rel))
            w("")

    w("## Planning cost (high-level API, from empty wisdom)")
    w("")
    w("Median time to create a `FftPlan`/`FftPlanF32`, including the scratch "
      "`AlignedBuffer` which the constructor allocates. `n` is the number of "
      "repetitions (fewer when a single plan takes seconds). \"MEASURE pays "
      "off after\" is the MEASURE planning time / (ESTIMATE − MEASURE "
      "execution time), using the f64 `FftPlan.execute` rows above.")
    w("")
    w("| workload | f64 ESTIMATE | f64 MEASURE | f32 ESTIMATE | f32 MEASURE | MEASURE pays off after (f64) |")
    w("|---|---:|---:|---:|---:|---:|")
    plan = {}
    for p in dart["planning"]:
        plan[(p["workload"], p["precision"], p["flags"])] = p
    for wid in order:
        cells = []
        for prec in ("f64", "f32"):
            for fl in ("ESTIMATE", "MEASURE"):
                p = plan.get((wid, prec, fl))
                cells.append("%s (n=%d)" % (fmt_time(p["median_ns"]), p["samples"]) if p else "-")
        ex = {r["variant"]: r for r in by_wl[wid] if r["impl"] == OURS and r.get("status") == "ok"}
        e = ex.get("FftPlan.execute (AlignedBuffer, zero-copy), ESTIMATE")
        m = ex.get(BASELINE_VARIANT)
        pm = plan.get((wid, "f64", "MEASURE"))
        payoff = "-"
        if e and m and pm:
            gain = e["median_ns"] - m["median_ns"]
            if gain > 0.03 * e["median_ns"]:
                payoff = "%s calls" % format(int(math.ceil(pm["median_ns"] / gain)), ",")
            else:
                payoff = "never (no measurable gain)"
        w("| `%s` | %s | %s |" % (wid, " | ".join(cells), payoff))
    w("")

    w("## Not benchmarked")
    w("")
    w("- `pocketfft` 0.2.0 does not export a DCT entry point (only "
      "`kiss_fft`, `kiss_fftr`/`kiss_fftri`, `kiss_fftnd`), so it is missing "
      "from the DCT-II tables. It has no batched API either, so the batched "
      "case loops over `kiss_fft`. Its `PocketFFTPlanCache` was not timed "
      "separately, as it is only a map lookup on the Dart side in front of the "
      "same `kiss_*_alloc` calls, and the library already caches their native "
      "twiddle tables (see the one-shot row).")
    w("- `fftea` 1.5.0+1 has no DCT, no multi-dimensional and no batched API "
      "(the 2D row is a row-column loop written in the harness, the batched row "
      "is a loop), and no fast path for real input (`realFft` is a full complex "
      "FFT).")
    w("- `fft` 0.5.1 only supports real input and power-of-two sizes, returns "
      "`List<Complex>`, and rebuilds its twiddles on every call. It is only "
      "benchmarked for R2C sizes ≤ 65536, as 2^20 takes several seconds per "
      "call and does not tell us much.")
    w("- SciPy/NumPy multi-threading (`workers=-1`) and FFTW threads were "
      "not used on purpose, to keep the comparison single-threaded.")
    w("")

    text = "\n".join(L) + "\n"
    # License isolation: the repository must never mention this library.
    if ("open" + "blas") in text.lower():
        sys.exit("refusing to write report: forbidden string found")
    with open(args.out, "w") as f:
        f.write(text)
    print("Wrote %s" % args.out, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("machine")
    m.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("--dart", required=True, nargs="+")
    r.add_argument("--scipy", required=True, nargs="+")
    r.add_argument("--machine", required=True)
    r.add_argument("--notes")
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "machine":
        collect_machine(args.out)
    else:
        render(args)


if __name__ == "__main__":
    main()
