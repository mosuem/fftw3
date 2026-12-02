#!/usr/bin/env bash
# Verifies that a prebuilt FFTW3 shared library exports every C symbol used by
# the package's Dart FFI bindings (including the combined threads API).
#
# Usage: check_exports.sh <library> <double|float> <elf|macho|pe>
#
# Environment:
#   NM       nm-compatible tool for elf/macho (default: nm). For Android use
#            the NDK's llvm-nm.
#   DUMPBIN  dumpbin executable for pe (default: dumpbin).
set -euo pipefail

lib="$1"
precision="$2"
format="$3"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bindings="${here}/../../lib/src/bindings/fftw3_${precision}_bindings.g.dart"

required="$(grep -E '^external ' "${bindings}" \
  | grep -oE '\bfftwf?_[a-z0-9_]+\(' | tr -d '(' | sort -u)"
count="$(printf '%s\n' "${required}" | wc -l | tr -d ' ')"
if [ "${count}" -lt 30 ]; then
  echo "Only extracted ${count} symbols from ${bindings}; refusing to continue" >&2
  exit 1
fi

case "${format}" in
  elf)
    exported="$("${NM:-nm}" -D --defined-only "${lib}" | awk '{print $NF}')"
    ;;
  macho)
    exported="$("${NM:-nm}" -gU "${lib}" | awk '{print $NF}' | sed 's/^_//')"
    ;;
  pe)
    exported="$(MSYS_NO_PATHCONV=1 "${DUMPBIN:-dumpbin}" /exports "${lib}" \
      | tr -d '\r' | awk 'NF >= 4 && $1 ~ /^[0-9]+$/ {print $4}')"
    ;;
  *)
    echo "unknown format ${format}" >&2
    exit 64
    ;;
esac

missing=0
while IFS= read -r sym; do
  if ! grep -qx -- "${sym}" <<< "${exported}"; then
    echo "MISSING export: ${sym}" >&2
    missing=$((missing + 1))
  fi
done <<< "${required}"

if [ "${missing}" -ne 0 ]; then
  echo "${lib}: ${missing} of ${count} required symbols missing" >&2
  exit 1
fi
echo "${lib}: all ${count} required ${precision} symbols exported"
