#!/usr/bin/env python3
"""Differential numerical reference oracle for the conformance tests.

Computes unnormalized reference outputs with SciPy (`scipy.fft`) for the 8
transform families exercised by `test/conformance/`:
  fft_c2c, fft_r2c, fft_c2r, fft_r2r,
  fft_many_c2c, fft_many_r2c, fft_many_c2r, fft_many_r2r

CLI modes:
  - Stdin JSON (single request `{...}` or batch `{"batch": [...]}`) -> stdout JSON
  - `--input <path>` / `-i <path>`: read JSON request from file -> stdout JSON
  - `-h` / `--help`: print CLI help (does not require numpy/scipy)

Exit codes:
  0: Success
  1: JSON/payload/validation/math/non-finite failure
  2: CLI argument error or missing/unreadable `--input` file
  3: Missing required scientific dependency (`numpy` or `scipy`)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any
import warnings

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_MISSING_DEP = 3

REAL_DTYPES = frozenset({"f32", "f64"})
COMPLEX_DTYPES = frozenset({"c64", "c128"})
ALL_DTYPES = REAL_DTYPES | COMPLEX_DTYPES
VALID_LAYOUTS = frozenset({"row", "col"})
VALID_TRANS = frozenset({"N", "T", "C"})
VALID_UPLO = frozenset({"U", "L"})
VALID_DIAG = frozenset({"N", "U"})
VALID_SIDE = frozenset({"L", "R"})
VALID_FFT_DIRECTIONS = frozenset({"forward", "backward"})
VALID_R2R_KINDS = frozenset({
    "dct1",
    "dct2",
    "dct3",
    "dct4",
    "dst1",
    "dst2",
    "dst3",
    "dst4",
    "r2hc",
    "hc2r",
    "dht",
})

_MISSING = object()
_DEPS: tuple[Any, Any, Any] | None = None


# ---------------------------------------------------------------------------
# Exceptions & Error Contract
# ---------------------------------------------------------------------------


class OracleError(Exception):
    """Structured error emitted as single-line JSON on stderr with empty stdout."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORACLE_ERROR",
        exit_code: int = EXIT_ERROR,
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.exit_code = exit_code
        self.op = op
        self.batch_index = batch_index

    def to_json_line(self) -> str:
        payload = {
            "error": self.message,
            "code": self.code,
            "op": self.op,
            "batch_index": self.batch_index,
        }
        return json.dumps(payload, allow_nan=False)


class OracleValidationError(OracleError):
    """Raised when request schema, dtype, dimension, or argument validation fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "VALIDATION_ERROR",
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            exit_code=EXIT_ERROR,
            op=op,
            batch_index=batch_index,
        )


class OracleComputationError(OracleError):
    """Raised on mathematical, linear-algebra, or non-finite-output failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "COMPUTATION_ERROR",
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            exit_code=EXIT_ERROR,
            op=op,
            batch_index=batch_index,
        )


class OracleDependencyError(OracleError):
    """Raised when numpy or scipy is unavailable in the active Python runtime."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="MISSING_DEPENDENCY",
            exit_code=EXIT_MISSING_DEP,
        )


def _load_deps() -> tuple[Any, Any, Any]:
    """Lazily import numpy, scipy.linalg, and scipy.fft (cached singleton)."""
    global _DEPS
    if _DEPS is not None:
        return _DEPS
    try:
        import numpy as np  # type: ignore[import-not-found]
        import scipy.fft as scipy_fft  # type: ignore[import-not-found]
        import scipy.linalg as scipy_linalg  # type: ignore[import-not-found]
    except ImportError as exc:
        project_root = Path(__file__).resolve().parent.parent.parent
        venv_py = project_root / ".venv" / "bin" / "python3"
        raise OracleDependencyError(
            f"Required scientific package unavailable in interpreter "
            f"'{sys.executable}': {exc}. Source tools/env.sh or invoke with "
            f"ORACLE_PYTHON={venv_py}."
        ) from exc
    _DEPS = (np, scipy_linalg, scipy_fft)
    return _DEPS


# ---------------------------------------------------------------------------
# Strict Input Validators & Quantization / Serialization Helpers
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _require_key(req: dict[str, Any], key: str) -> Any:
    if key not in req:
        raise OracleValidationError(f"Missing required field '{key}'")
    return req[key]


def _require_int(
    req: dict[str, Any],
    key: str,
    *,
    min_value: int | None = None,
    nonzero: bool = False,
    default: Any = _MISSING,
) -> int:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required integer field '{key}'")
        val = default
    else:
        val = req[key]
    if not _is_strict_int(val):
        raise OracleValidationError(
            f"Field '{key}' must be an integer, got {type(val).__name__}: {val!r}"
        )
    if min_value is not None and val < min_value:
        raise OracleValidationError(
            f"Field '{key}' must be >= {min_value}, got {val}"
        )
    if nonzero and val == 0:
        raise OracleValidationError(f"Field '{key}' must be non-zero, got 0")
    return int(val)


def _optional_int(
    req: dict[str, Any],
    key: str,
    *,
    min_value: int | None = None,
    nonzero: bool = False,
) -> int | None:
    if key not in req or req[key] is None:
        return None
    return _require_int(req, key, min_value=min_value, nonzero=nonzero)


def _require_bool(req: dict[str, Any], key: str, *, default: Any = _MISSING) -> bool:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required boolean field '{key}'")
        return bool(default)
    val = req[key]
    if not isinstance(val, bool):
        raise OracleValidationError(
            f"Field '{key}' must be a boolean, got {type(val).__name__}: {val!r}"
        )
    return val


def _require_real(req: dict[str, Any], key: str, *, default: Any = _MISSING) -> float:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required numeric field '{key}'")
        val = default
    else:
        val = req[key]
    if not _is_finite_real(val):
        raise OracleValidationError(
            f"Field '{key}' must be a finite real number, got {val!r}"
        )
    return float(val)


def _require_enum(
    req: dict[str, Any],
    key: str,
    allowed: frozenset[str],
    *,
    default: Any = _MISSING,
) -> str:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required field '{key}'")
        val = default
    else:
        val = req[key]
    if not isinstance(val, str) or val not in allowed:
        raise OracleValidationError(
            f"Field '{key}' must be one of {sorted(allowed)}, got {val!r}"
        )
    return val


def _require_dtype(req: dict[str, Any], allowed: frozenset[str] = ALL_DTYPES) -> str:
    if "dtype" not in req or req["dtype"] is None:
        raise OracleValidationError(
            "Missing required field 'dtype'",
            code="INVALID_DTYPE",
        )
    val = req["dtype"]
    if not isinstance(val, str) or val not in allowed:
        raise OracleValidationError(
            f"Invalid dtype {val!r}; expected one of {sorted(allowed)}",
            code="INVALID_DTYPE",
        )
    return val


def _require_list(req: dict[str, Any], key: str) -> list[Any]:
    val = _require_key(req, key)
    if not isinstance(val, list):
        raise OracleValidationError(
            f"Field '{key}' must be a list, got {type(val).__name__}"
        )
    return val


def _require_shape(req: dict[str, Any], key: str = "shape") -> list[int]:
    raw = _require_list(req, key)
    if not raw:
        raise OracleValidationError(f"Field '{key}' must be a non-empty list of positive integers")
    out: list[int] = []
    for i, dim in enumerate(raw):
        if not _is_strict_int(dim) or dim < 1:
            raise OracleValidationError(
                f"Field '{key}[{i}]' must be an integer >= 1, got {dim!r}"
            )
        out.append(int(dim))
    return out


def _optional_embed(req: dict[str, Any], key: str, rank: int) -> list[int] | None:
    if key not in req or req[key] is None:
        return None
    raw = req[key]
    if not isinstance(raw, list) or len(raw) != rank:
        raise OracleValidationError(
            f"Field '{key}' must be a list of {rank} positive integers"
        )
    out: list[int] = []
    for i, dim in enumerate(raw):
        if not _is_strict_int(dim) or dim < 1:
            raise OracleValidationError(
                f"Field '{key}[{i}]' must be an integer >= 1, got {dim!r}"
            )
        out.append(int(dim))
    return out


def _is_complex_dtype(dtype: str) -> bool:
    return dtype in COMPLEX_DTYPES


def _quant_np_dtype(dtype: str, np: Any) -> Any:
    return {
        "f32": np.float32,
        "f64": np.float64,
        "c64": np.complex64,
        "c128": np.complex128,
    }[dtype]


def _work_np_dtype(dtype: str, np: Any) -> Any:
    return np.complex128 if _is_complex_dtype(dtype) else np.float64


def _clean_float(val: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise OracleComputationError(
            f"Non-finite output value encountered: {f!r}",
            code="NON_FINITE_OUTPUT",
        )
    return 0.0 if f == 0.0 else f


def _to_flat_json(arr: Any, complex_out: bool, np: Any) -> list[float]:
    flat = np.asarray(arr).ravel()
    if complex_out:
        c = flat.astype(np.complex128)
        out: list[float] = []
        for z in c:
            out.append(_clean_float(z.real))
            out.append(_clean_float(z.imag))
        return out
    return [_clean_float(v) for v in flat.astype(np.float64)]


def _decode_1d(raw: Any, dtype: str, field_name: str, np: Any) -> Any:
    """Validate and quantize a flat JSON numeric list to target dtype, then upcast."""
    if not isinstance(raw, list):
        raise OracleValidationError(
            f"Field '{field_name}' must be a list of numbers, got {type(raw).__name__}"
        )
    for i, item in enumerate(raw):
        if not _is_finite_real(item):
            raise OracleValidationError(
                f"Field '{field_name}[{i}]' must be a finite real number, got "
                f"{type(item).__name__}: {item!r}"
            )
    qdt = _quant_np_dtype(dtype, np)
    wdt = _work_np_dtype(dtype, np)
    if _is_complex_dtype(dtype):
        if len(raw) % 2 != 0:
            raise OracleValidationError(
                f"Complex array '{field_name}' must have even length, got {len(raw)}"
            )
        if not raw:
            return np.empty(0, dtype=wdt)
        f_dt = np.float32 if dtype == "c64" else np.float64
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            re_im = np.asarray(raw, dtype=f_dt)
            if not bool(np.all(np.isfinite(re_im))):
                raise OracleValidationError(
                    f"Field '{field_name}' contains value(s) that overflow dtype={dtype!r}"
                )
            z = (re_im[0::2] + 1j * re_im[1::2]).astype(qdt)
        if not bool(np.all(np.isfinite(z))):
            raise OracleValidationError(
                f"Field '{field_name}' contains value(s) that overflow dtype={dtype!r}"
            )
        return z.astype(wdt)
    if not raw:
        return np.empty(0, dtype=wdt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        quantized = np.asarray(raw, dtype=qdt)
    if not bool(np.all(np.isfinite(quantized))):
        raise OracleValidationError(
            f"Field '{field_name}' contains value(s) that overflow dtype={dtype!r}"
        )
    return quantized.astype(wdt)


def _parse_scalar(
    req: dict[str, Any],
    key: str,
    dtype: str,
    np: Any,
    *,
    force_real: bool = False,
) -> float | complex:
    """Parse real float or complex [re, im] scalar, quantized to target dtype."""
    val = _require_key(req, key)
    if force_real or not _is_complex_dtype(dtype):
        if isinstance(val, (list, tuple)) or not _is_finite_real(val):
            raise OracleValidationError(
                f"Field '{key}' must be a finite real scalar for dtype={dtype!r}, "
                f"got {val!r}"
            )
        q_real = np.float32 if dtype in ("f32", "c64") else np.float64
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q_val = float(q_real(val))
        if not math.isfinite(q_val):
            raise OracleValidationError(
                f"Field '{key}' overflows dtype={dtype!r}: {val!r}"
            )
        return q_val
    f_dt = np.float32 if dtype == "c64" else np.float64
    if isinstance(val, list):
        if len(val) != 2 or not (_is_finite_real(val[0]) and _is_finite_real(val[1])):
            raise OracleValidationError(
                f"Complex scalar '{key}' must be [re, im] of finite numbers, got {val!r}"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            re = float(f_dt(val[0]))
            im = float(f_dt(val[1]))
        if not (math.isfinite(re) and math.isfinite(im)):
            raise OracleValidationError(
                f"Complex scalar '{key}' overflows dtype={dtype!r}: {val!r}"
            )
    elif _is_finite_real(val):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            re = float(f_dt(val))
        if not math.isfinite(re):
            raise OracleValidationError(
                f"Complex scalar '{key}' overflows dtype={dtype!r}: {val!r}"
            )
        im = 0.0
    else:
        raise OracleValidationError(
            f"Complex scalar '{key}' must be a finite number or [re, im], got {val!r}"
        )
    return complex(re, im)


# ---------------------------------------------------------------------------
# Strided Vector & Matrix Layout Primitives
# ---------------------------------------------------------------------------


def _vector_indices(
    n: int,
    inc: int,
    buf_len: int,
    field_name: str,
    np: Any,
    *,
    allow_zero_inc: bool = False,
) -> Any:
    if n < 0:
        raise OracleValidationError(f"Vector length n must be >= 0, got {n}")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if inc == 0:
        if not allow_zero_inc:
            raise OracleValidationError(
                f"Vector stride for '{field_name}' must be non-zero"
            )
        if buf_len < 1:
            raise OracleValidationError(
                f"Vector '{field_name}' must have at least 1 element when inc == 0"
            )
        return np.zeros(n, dtype=np.int64)
    need = 1 + (n - 1) * abs(inc)
    if buf_len < need:
        raise OracleValidationError(
            f"Vector '{field_name}' too short: need >= {need} elements "
            f"(n={n}, inc={inc}), got {buf_len}"
        )
    start = (-n + 1) * inc if inc < 0 else 0
    return start + np.arange(n, dtype=np.int64) * inc


def _extract_vector(
    req: dict[str, Any],
    key: str,
    dtype: str,
    n: int,
    inc: int,
    np: Any,
    *,
    allow_zero_inc: bool = False,
) -> tuple[Any, Any, Any]:
    raw = _require_list(req, key)
    buf = _decode_1d(raw, dtype, key, np)
    idx = _vector_indices(n, inc, len(buf), key, np, allow_zero_inc=allow_zero_inc)
    return buf, idx, buf[idx].copy()


def _writeback_vector(
    buf: Any,
    idx: Any,
    values: Any,
    dtype: str,
    np: Any,
) -> list[float]:
    out = buf.copy()
    if len(idx) > 0:
        out[idx] = values
    return _to_flat_json(out, _is_complex_dtype(dtype), np)


def _unpack_matrix(
    req: dict[str, Any],
    key: str,
    dtype: str,
    layout: str,
    rows: int,
    cols: int,
    ld: int | None,
    np: Any,
) -> tuple[Any, int, Any]:
    raw = _require_list(req, key)
    buf = _decode_1d(raw, dtype, key, np)
    wdt = _work_np_dtype(dtype, np)
    min_ld = cols if layout == "row" else rows
    eff_ld = min_ld if ld is None else ld
    if rows > 0 and cols > 0 and eff_ld < max(1, min_ld):
        raise OracleValidationError(
            f"Leading dimension for '{key}' ({eff_ld}) must be >= {max(1, min_ld)} "
            f"for layout={layout!r} and shape=({rows}, {cols})"
        )
    if ld is not None and ld < 0:
        raise OracleValidationError(
            f"Leading dimension for '{key}' must be >= 0, got {ld}"
        )
    if rows == 0 or cols == 0:
        return buf, eff_ld, np.empty((rows, cols), dtype=wdt)
    if layout == "row":
        need = (rows - 1) * eff_ld + cols
        if len(buf) < need:
            raise OracleValidationError(
                f"Row-major matrix '{key}' too short: need >= {need} elements "
                f"(shape=({rows},{cols}), ld={eff_ld}), got {len(buf)}"
            )
        mat = np.empty((rows, cols), dtype=wdt)
        for i in range(rows):
            mat[i, :] = buf[i * eff_ld : i * eff_ld + cols]
    else:
        need = (cols - 1) * eff_ld + rows
        if len(buf) < need:
            raise OracleValidationError(
                f"Col-major matrix '{key}' too short: need >= {need} elements "
                f"(shape=({rows},{cols}), ld={eff_ld}), got {len(buf)}"
            )
        mat = np.empty((rows, cols), dtype=wdt)
        for j in range(cols):
            mat[:, j] = buf[j * eff_ld : j * eff_ld + rows]
    return buf, eff_ld, mat


def _writeback_matrix(
    buf: Any,
    layout: str,
    eff_ld: int,
    mat: Any,
    dtype: str,
    np: Any,
) -> list[float]:
    out = buf.copy()
    rows, cols = mat.shape
    if rows > 0 and cols > 0:
        if layout == "row":
            for i in range(rows):
                out[i * eff_ld : i * eff_ld + cols] = mat[i, :]
        else:
            for j in range(cols):
                out[j * eff_ld : j * eff_ld + rows] = mat[:, j]
    return _to_flat_json(out, _is_complex_dtype(dtype), np)


def _pack_compact_matrix(mat: Any, layout: str, complex_out: bool, np: Any) -> list[float]:
    order = "C" if layout == "row" else "F"
    return _to_flat_json(np.ravel(mat, order=order), complex_out, np)


# ---------------------------------------------------------------------------
# Shared Linear Algebra Helpers
# ---------------------------------------------------------------------------


def _apply_op(mat: Any, trans: str) -> Any:
    if trans == "N":
        return mat
    if trans == "T":
        return mat.T
    if trans == "C":
        return mat.conj().T
    raise OracleValidationError(f"Invalid trans value: {trans!r}")


def _clean_triangular(mat: Any, uplo: str, diag: str, np: Any) -> Any:
    tri = np.triu(mat) if uplo == "U" else np.tril(mat)
    if diag == "U":
        tri = tri.copy()
        np.fill_diagonal(tri, 1.0)
    return tri


def _symmetrize(mat: Any, uplo: str, hermitian: bool, np: Any) -> Any:
    strict = np.triu(mat, 1) if uplo == "U" else np.tril(mat, -1)
    diag = np.real(np.diag(mat)) if hermitian else np.diag(mat)
    other = strict.conj().T if hermitian else strict.T
    return strict + other + np.diag(diag)


def _sort_eigvals(w: Any, tol: float, np: Any) -> Any:
    """Perturbation-stable deterministic sort of complex eigenvalues by (re, im)."""
    w = np.asarray(w, dtype=np.complex128)
    if len(w) <= 1:
        return w.copy()
    ws = w[np.argsort(w.real, kind="mergesort")]
    scale = max(1.0, float(np.max(np.abs(ws))))
    eff_tol = tol * scale
    clusters: list[Any] = []
    i = 0
    n = len(ws)
    while i < n:
        j = i + 1
        while j < n and abs(ws[j].real - ws[i].real) <= eff_tol:
            j += 1
        c = ws[i:j]
        clusters.append(c[np.lexsort((c.real, c.imag))])
        i = j
    return np.concatenate(clusters)


# ---------------------------------------------------------------------------
# Transform Operations (8 — ALL UNNORMALIZED)
# ---------------------------------------------------------------------------


def _fftw_complex_dtype(real_dtype: str) -> str:
    return "c64" if real_dtype == "f32" else "c128"


def _validate_r2r_kinds(req: dict[str, Any], shape: list[int]) -> list[str]:
    raw = _require_list(req, "kinds")
    if len(raw) != len(shape):
        raise OracleValidationError(
            f"Field 'kinds' length ({len(raw)}) must match 'shape' rank ({len(shape)})"
        )
    kinds: list[str] = []
    for i, kind in enumerate(raw):
        if not isinstance(kind, str) or kind not in VALID_R2R_KINDS:
            raise OracleValidationError(
                f"Invalid r2r kind at kinds[{i}]: {kind!r}; expected one of "
                f"{sorted(VALID_R2R_KINDS)}"
            )
        if kind == "dct1" and shape[i] < 2:
            raise OracleValidationError(
                f"DCT-I (REDFT00) requires axis length >= 2, got shape[{i}]={shape[i]}"
            )
        kinds.append(kind)
    return kinds


def _apply_r2r_1d(arr: Any, kind: str, axis: int, np: Any, scipy_fft: Any) -> Any:
    n = arr.shape[axis]
    if kind == "dct1":
        if n < 2:
            raise OracleValidationError("DCT-I (REDFT00) requires axis length >= 2")
        return scipy_fft.dct(arr, type=1, axis=axis, norm=None)
    # Intercept n == 1 before SciPy (FFTW3 supports all non-dct1 kinds for n == 1).
    if n == 1:
        if kind in ("dct2", "dst1", "dst2"):
            return 2.0 * arr
        if kind in ("dct3", "dst3", "r2hc", "hc2r", "dht"):
            return arr.copy()
        if kind in ("dct4", "dst4"):
            return math.sqrt(2.0) * arr
        raise OracleValidationError(f"Unknown r2r kind: {kind!r}")
    dct_map = {"dct2": 2, "dct3": 3, "dct4": 4}
    dst_map = {"dst1": 1, "dst2": 2, "dst3": 3, "dst4": 4}
    if kind in dct_map:
        return scipy_fft.dct(arr, type=dct_map[kind], axis=axis, norm=None)
    if kind in dst_map:
        return scipy_fft.dst(arr, type=dst_map[kind], axis=axis, norm=None)
    if kind == "r2hc":
        y = scipy_fft.rfft(arr, axis=axis)
        n_im = (n - 1) // 2
        if n_im == 0:
            return y.real.copy()
        im_part = np.flip(np.take(y.imag, range(1, 1 + n_im), axis=axis), axis=axis)
        return np.concatenate([y.real, im_part], axis=axis)
    if kind == "hc2r":
        n_re = n // 2 + 1
        n_im = (n - 1) // 2
        re_part = np.take(arr, range(0, n_re), axis=axis)
        im_full = np.zeros_like(re_part)
        if n_im > 0:
            sl: list[Any] = [slice(None)] * arr.ndim
            sl[axis] = slice(1, 1 + n_im)
            im_full[tuple(sl)] = np.flip(
                np.take(arr, range(n_re, n), axis=axis), axis=axis
            )
        return scipy_fft.irfft(re_part + 1j * im_full, n=n, axis=axis, norm="forward")
    if kind == "dht":
        f = scipy_fft.fft(arr, axis=axis)
        return f.real - f.imag
    raise OracleValidationError(f"Unknown r2r kind: {kind!r}")


def _apply_r2r_nd(arr: Any, kinds: list[str], np: Any, scipy_fft: Any) -> Any:
    cur = arr
    for axis, kind in enumerate(kinds):
        cur = _apply_r2r_1d(cur, kind, axis, np, scipy_fft)
    return cur


def _op_fft_c2c(req: dict[str, Any]) -> dict[str, Any]:
    np, _, scipy_fft = _load_deps()
    dtype = _require_dtype(req, REAL_DTYPES)
    shape = _require_shape(req)
    direction = _require_enum(req, "direction", VALID_FFT_DIRECTIONS)
    raw = _require_list(req, "data")
    buf = _decode_1d(raw, _fftw_complex_dtype(dtype), "data", np)
    expected = math.prod(shape)
    if len(buf) != expected:
        raise OracleValidationError(
            f"fft_c2c expects {expected} complex elements ({2 * expected} floats) "
            f"for shape={shape}, got {len(buf)}"
        )
    arr = buf.reshape(shape)
    out = (
        scipy_fft.fftn(arr)
        if direction == "forward"
        else scipy_fft.ifftn(arr, norm="forward")
    )
    return {"output": _to_flat_json(out, True, np)}


def _op_fft_r2c(req: dict[str, Any]) -> dict[str, Any]:
    np, _, scipy_fft = _load_deps()
    dtype = _require_dtype(req, REAL_DTYPES)
    shape = _require_shape(req)
    raw = _require_list(req, "data")
    buf = _decode_1d(raw, dtype, "data", np)
    expected = math.prod(shape)
    if len(buf) != expected:
        raise OracleValidationError(
            f"fft_r2c expects {expected} real elements for shape={shape}, got {len(buf)}"
        )
    arr = buf.reshape(shape)
    out = scipy_fft.rfftn(arr)
    out_shape = [*shape[:-1], shape[-1] // 2 + 1]
    return {
        "output": _to_flat_json(out, True, np),
        "out_shape": out_shape,
    }


def _op_fft_c2r(req: dict[str, Any]) -> dict[str, Any]:
    np, _, scipy_fft = _load_deps()
    dtype = _require_dtype(req, REAL_DTYPES)
    shape = _require_shape(req)
    in_shape = [*shape[:-1], shape[-1] // 2 + 1]
    raw = _require_list(req, "data")
    buf = _decode_1d(raw, _fftw_complex_dtype(dtype), "data", np)
    expected = math.prod(in_shape)
    if len(buf) != expected:
        raise OracleValidationError(
            f"fft_c2r expects {expected} complex elements ({2 * expected} floats) "
            f"for half-spectrum shape={in_shape}, got {len(buf)}"
        )
    arr = buf.reshape(in_shape)
    # s=shape is mandatory for odd last-axis lengths.
    out = scipy_fft.irfftn(arr, s=shape, norm="forward")
    return {"output": _to_flat_json(out, False, np)}


def _op_fft_r2r(req: dict[str, Any]) -> dict[str, Any]:
    np, _, scipy_fft = _load_deps()
    dtype = _require_dtype(req, REAL_DTYPES)
    shape = _require_shape(req)
    kinds = _validate_r2r_kinds(req, shape)
    raw = _require_list(req, "data")
    buf = _decode_1d(raw, dtype, "data", np)
    expected = math.prod(shape)
    if len(buf) != expected:
        raise OracleValidationError(
            f"fft_r2r expects {expected} real elements for shape={shape}, got {len(buf)}"
        )
    arr = buf.reshape(shape)
    out = _apply_r2r_nd(arr, kinds, np, scipy_fft)
    return {"output": _to_flat_json(out, False, np)}


def _rowmajor_strides(embed: list[int], base_stride: int) -> list[int]:
    """Compute FFTW3 mktensor_rowmajor strides (embed[0] is ignored)."""
    rank = len(embed)
    strides = [0] * rank
    strides[rank - 1] = base_stride
    for i in range(rank - 1, 0, -1):
        strides[i - 1] = strides[i] * embed[i]
    return strides


def _nd_offset_grid(logical: list[int], strides: list[int], np: Any) -> Any:
    rank = len(logical)
    grid = np.zeros(tuple(logical), dtype=np.int64)
    for axis, (dim, stride) in enumerate(zip(logical, strides)):
        shape_1d = [1] * rank
        shape_1d[axis] = dim
        grid = grid + (np.arange(dim, dtype=np.int64) * stride).reshape(shape_1d)
    return grid


def _run_fft_many(req: dict[str, Any], *, mode: str) -> dict[str, Any]:
    np, _, scipy_fft = _load_deps()
    dtype = _require_dtype(req, REAL_DTYPES)
    shape = _require_shape(req)
    rank = len(shape)
    howmany = _require_int(req, "howmany", min_value=0)
    istride = _require_int(req, "istride", min_value=1, default=1)
    ostride = _require_int(req, "ostride", min_value=1, default=1)
    inembed = _optional_embed(req, "inembed", rank)
    onembed = _optional_embed(req, "onembed", rank)
    idist = _optional_int(req, "idist", min_value=0)
    odist = _optional_int(req, "odist", min_value=0)
    output_len = _optional_int(req, "output_len", min_value=0)
    in_place = _require_bool(req, "in_place", default=False)

    direction: str | None = None
    kinds: list[str] | None = None
    if mode == "c2c":
        direction = _require_enum(req, "direction", VALID_FFT_DIRECTIONS)
    elif mode == "r2r":
        kinds = _validate_r2r_kinds(req, shape)

    in_is_complex = mode in ("c2c", "c2r")
    out_is_complex = mode in ("c2c", "r2c")
    in_decode_dtype = _fftw_complex_dtype(dtype) if in_is_complex else dtype
    out_wdt = np.complex128 if out_is_complex else np.float64

    raw_data = _require_list(req, "data")
    in_buf = _decode_1d(raw_data, in_decode_dtype, "data", np)

    if howmany == 0:
        if output_len is not None:
            return {
                "output": _to_flat_json(
                    np.zeros(output_len, dtype=out_wdt), out_is_complex, np
                )
            }
        return {"output": []}

    half_shape = [*shape[:-1], shape[-1] // 2 + 1]
    padded_real_shape = [*shape[:-1], 2 * (shape[-1] // 2 + 1)]

    if mode == "c2c":
        in_logical = shape
        out_logical = shape
        eff_inembed = inembed if inembed is not None else shape
        eff_onembed = onembed if onembed is not None else shape
    elif mode == "r2c":
        in_logical = shape
        out_logical = half_shape
        eff_inembed = (
            inembed
            if inembed is not None
            else (padded_real_shape if in_place else shape)
        )
        eff_onembed = onembed if onembed is not None else out_logical
    elif mode == "c2r":
        in_logical = half_shape
        out_logical = shape
        eff_inembed = inembed if inembed is not None else in_logical
        eff_onembed = (
            onembed
            if onembed is not None
            else (padded_real_shape if in_place else shape)
        )
    else:  # r2r
        in_logical = shape
        out_logical = shape
        eff_inembed = inembed if inembed is not None else shape
        eff_onembed = onembed if onembed is not None else shape

    if rank == 1:
        in_span = 2 * (shape[0] // 2 + 1) if (in_place and mode == "r2c") else in_logical[0]
        out_span = 2 * (shape[0] // 2 + 1) if (in_place and mode == "c2r") else out_logical[0]
    else:
        in_span = in_logical[0] * math.prod(eff_inembed[1:])
        out_span = out_logical[0] * math.prod(eff_onembed[1:])

    in_strides = _rowmajor_strides(eff_inembed, istride)
    out_strides = _rowmajor_strides(eff_onembed, ostride)
    eff_idist = in_span * istride if idist is None else idist
    eff_odist = out_span * ostride if odist is None else odist

    max_r = (howmany - 1) * eff_idist + sum(
        (in_logical[k] - 1) * in_strides[k] for k in range(rank)
    )
    if len(in_buf) <= max_r:
        raise OracleValidationError(
            f"Input buffer 'data' too short for fft_many_{mode}: need >= {max_r + 1} "
            f"elements, got {len(in_buf)}"
        )

    max_w = (howmany - 1) * eff_odist + sum(
        (out_logical[k] - 1) * out_strides[k] for k in range(rank)
    )
    if output_len is not None:
        if output_len < max_w + 1:
            raise OracleValidationError(
                f"output_len={output_len} is smaller than required minimum {max_w + 1}"
            )
        out_n = output_len
    elif howmany == 1:
        pad_1 = out_span if (in_place and ostride == 1) else 0
        out_n = max(max_w + 1, pad_1)
    else:
        out_n = max(max_w + 1, howmany * eff_odist)

    out_buf = np.zeros(out_n, dtype=out_wdt)
    base_in_offsets = _nd_offset_grid(in_logical, in_strides, np)
    base_out_offsets = _nd_offset_grid(out_logical, out_strides, np)

    for b in range(howmany):
        sub = in_buf[b * eff_idist + base_in_offsets]
        if mode == "c2c":
            res = (
                scipy_fft.fftn(sub)
                if direction == "forward"
                else scipy_fft.ifftn(sub, norm="forward")
            )
        elif mode == "r2c":
            res = scipy_fft.rfftn(sub)
        elif mode == "c2r":
            res = scipy_fft.irfftn(sub, s=shape, norm="forward")
        else:
            assert kinds is not None
            res = _apply_r2r_nd(sub, kinds, np, scipy_fft)
        out_buf[b * eff_odist + base_out_offsets] = res

    return {"output": _to_flat_json(out_buf, out_is_complex, np)}


def _op_fft_many_c2c(req: dict[str, Any]) -> dict[str, Any]:
    return _run_fft_many(req, mode="c2c")


def _op_fft_many_r2c(req: dict[str, Any]) -> dict[str, Any]:
    return _run_fft_many(req, mode="r2c")


def _op_fft_many_c2r(req: dict[str, Any]) -> dict[str, Any]:
    return _run_fft_many(req, mode="c2r")


def _op_fft_many_r2r(req: dict[str, Any]) -> dict[str, Any]:
    return _run_fft_many(req, mode="r2r")


# ---------------------------------------------------------------------------
# Operation Registry
# ---------------------------------------------------------------------------

OP_REGISTRY: dict[str, Any] = {
    "fft_c2c": _op_fft_c2c,
    "fft_r2c": _op_fft_r2c,
    "fft_c2r": _op_fft_c2r,
    "fft_r2r": _op_fft_r2r,
    "fft_many_c2c": _op_fft_many_c2c,
    "fft_many_r2c": _op_fft_many_r2c,
    "fft_many_c2r": _op_fft_many_c2r,
    "fft_many_r2r": _op_fft_many_r2r,
}


# ---------------------------------------------------------------------------
# Request & Batch Dispatch
# ---------------------------------------------------------------------------


def dispatch_request(req: Any) -> dict[str, Any]:
    """Validate and execute a single oracle request dictionary."""
    np, scipy_linalg, _ = _load_deps()
    if not isinstance(req, dict):
        raise OracleValidationError(
            f"Request must be a JSON object, got {type(req).__name__}",
            code="INVALID_PAYLOAD",
        )
    op = req.get("op")
    if not isinstance(op, str) or not op:
        raise OracleValidationError(
            "Missing or invalid 'op' field",
            code="UNKNOWN_OP",
        )
    handler = OP_REGISTRY.get(op)
    if handler is None:
        raise OracleValidationError(
            f"Unknown op: {op!r}",
            code="UNKNOWN_OP",
            op=op,
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return handler(req)
    except OracleError as err:
        if err.op is None:
            err.op = op
        raise
    except (np.linalg.LinAlgError, scipy_linalg.LinAlgError) as exc:
        raise OracleComputationError(
            f"Linear algebra failure in '{op}': {exc}",
            code="LINALG_ERROR",
            op=op,
        ) from exc
    except ValueError as exc:
        raise OracleValidationError(
            f"Invalid input for '{op}': {exc}",
            code="VALIDATION_ERROR",
            op=op,
        ) from exc


def process_payload(payload: Any) -> dict[str, Any]:
    """Process either a single request `{...}` or batch `{"batch": [...]}`."""
    if not isinstance(payload, dict):
        raise OracleValidationError(
            f"Top-level JSON payload must be an object, got {type(payload).__name__}",
            code="INVALID_PAYLOAD",
        )
    if "batch" in payload:
        items = payload["batch"]
        if not isinstance(items, list):
            raise OracleValidationError(
                f"Field 'batch' must be a list, got {type(items).__name__}",
                code="INVALID_PAYLOAD",
            )
        results: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            try:
                results.append(dispatch_request(item))
            except OracleError as err:
                err.batch_index = idx
                if err.op is None and isinstance(item, dict) and isinstance(item.get("op"), str):
                    err.op = item["op"]
                raise
        return {"results": results}
    return dispatch_request(payload)


def _reject_nonstandard_json_const(token: str) -> Any:
    raise OracleValidationError(
        f"Non-standard JSON constant not allowed: {token}",
        code="INVALID_JSON",
    )


def parse_json_text(raw_text: str) -> Any:
    """Strictly parse RFC 8259 JSON (rejecting empty input and bare NaN/Infinity)."""
    if not raw_text.strip():
        raise OracleValidationError("Empty JSON input", code="INVALID_JSON")
    try:
        return json.loads(raw_text, parse_constant=_reject_nonstandard_json_const)
    except OracleError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise OracleValidationError(
            f"Invalid JSON input: {exc}",
            code="INVALID_JSON",
        ) from exc


def serialize_response(response: dict[str, Any]) -> str:
    """Serialize response strictly as RFC 8259 JSON (forbidding NaN/Inf)."""
    try:
        return json.dumps(response, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise OracleComputationError(
            f"Failed to serialize response as strict JSON: {exc}",
            code="NON_FINITE_OUTPUT",
        ) from exc


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


class _OracleArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise OracleError(message, code="CLI_ERROR", exit_code=EXIT_USAGE)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _OracleArgumentParser(
        prog="oracle.py",
        description=(
            "Differential NumPy/SciPy numerical reference oracle for the "
            "conformance tests. Reads a single JSON request or batch envelope "
            '({"batch": [...]}) from stdin or --input, and writes the JSON '
            "response to stdout."
        ),
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-i",
        "--input",
        metavar="PATH",
        help="Read JSON request payload from PATH instead of stdin.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_arg_parser()
        args = parser.parse_args(argv)

        if args.input is not None:
            input_path = Path(args.input)
            try:
                raw_text = input_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                raise OracleError(
                    f"Cannot read input file '{args.input}': {exc}",
                    code="INPUT_FILE_ERROR",
                    exit_code=EXIT_USAGE,
                ) from exc
        else:
            try:
                raw_text = sys.stdin.read()
            except UnicodeDecodeError as exc:
                raise OracleValidationError(
                    f"Invalid UTF-8 input on stdin: {exc}",
                    code="INVALID_JSON",
                ) from exc

        payload = parse_json_text(raw_text)
        _load_deps()
        response = process_payload(payload)
        encoded = serialize_response(response)
        sys.stdout.write(encoded + "\n")
        return EXIT_OK

    except OracleError as err:
        sys.stderr.write(err.to_json_line() + "\n")
        return err.exit_code
    except Exception as exc:  # pragma: no cover - defensive catch-all
        err = OracleError(
            f"Unexpected internal oracle error: {type(exc).__name__}: {exc}",
            code="INTERNAL_ERROR",
            exit_code=EXIT_ERROR,
        )
        sys.stderr.write(err.to_json_line() + "\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
