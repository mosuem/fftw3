#!/usr/bin/env bash
# Cross-compiles double and single precision FFTW3 shared and static libraries
# with the upstream autotools build (used for macOS, iOS and Android; Linux
# builds natively in the workflow).
#
# Usage: build_fftw_autotools.sh <host-triple> <simd-flags> <double-out> \
#          <float-out> <so|dylib>
#
# CC (and for Android AR/RANLIB/NM/STRIP/LDFLAGS) must be exported by the
# caller. Output goes to ./artifacts/<double-out> and ./artifacts/<float-out>,
# and the static libraries to the same names with the extension `.a` (for
# example libfftw3-android-arm64.a), which hook/link.dart links into
# tree-shaken shared libraries.
set -euxo pipefail

host="$1"
simd_flags="$2"
double_out="$3"
float_out="$4"
kind="$5"

# Makes Apple's ar and ranlib write zero modification times, so that the same
# sources give the same static libraries.
export ZERO_AR_DATE=1

jobs="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)"
mkdir -p artifacts

# --with-pic compiles the objects once, position-independent, for both the
# shared and the static library, so that the latter can be linked into a
# shared library.
# shellcheck disable=SC2086
common=(--enable-shared --enable-static --with-pic
  --enable-threads --with-combined-threads
  --enable-portable-binary --disable-fortran
  --host="${host}" ${simd_flags})

build_one() {
  local dir="$1" lib="$2" out="$3"
  shift 3
  mkdir -p "${dir}"
  pushd "${dir}"
  ../fftw-src/configure "${common[@]}" "$@"
  make -j"${jobs}"
  cp -L ".libs/${lib}.${kind}" "../artifacts/${out}"
  cp -L ".libs/${lib}.a" "../artifacts/${out%.*}.a"
  popd
}

build_one build-f64 libfftw3 "${double_out}"
build_one build-f32 libfftw3f "${float_out}" --enable-float

case "${kind}" in
  dylib)
    for pair in "${double_out}:libfftw3.dylib" "${float_out}:libfftw3f.dylib"; do
      f="artifacts/${pair%%:*}"
      canonical="${pair##*:}"
      strip -x "${f}"
      # The fetch hook caches the library as <canonical>; give it a matching
      # relocatable install name.
      install_name_tool -id "@rpath/${canonical}" "${f}"
      codesign --force --sign - "${f}"
    done
    # Keep the symbols of the static libraries for linking.
    for f in "artifacts/${double_out%.*}.a" "artifacts/${float_out%.*}.a"; do
      strip -S "${f}"
      ranlib "${f}"
    done
    ;;
  so)
    "${STRIP:-strip}" --strip-unneeded "artifacts/${double_out}" "artifacts/${float_out}"
    "${STRIP:-strip}" --strip-debug "artifacts/${double_out%.*}.a" "artifacts/${float_out%.*}.a"
    ;;
esac
ls -la artifacts
