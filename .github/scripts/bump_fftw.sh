#!/usr/bin/env bash
# Updates the upstream FFTW release that artifacts-build.yml builds from
# (FFTW_VERSION, FFTW_SHA256 and FFTW_MD5) to the latest stable release listed
# on https://www.fftw.org/download.html, or to the given version.
#
# The tarball is downloaded and verified against the md5sum that fftw.org
# publishes next to it; its SHA-256 is computed from the verified download.
#
# Usage: bump_fftw.sh [<version>]
#
# Writes `previous`, `version` and `changed` (true/false) to $GITHUB_OUTPUT
# when it is set. Set ALLOW_DOWNGRADE=1 to pin an older version.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
workflow=.github/workflows/artifacts-build.yml

fetch() {
  curl -fsSL --retry 5 --retry-delay 5 "$@"
}

output() {
  echo "$1=$2"
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "$1=$2" >>"$GITHUB_OUTPUT"
  fi
}

current="$(sed -nE "s/^  FFTW_VERSION: '([^']+)'$/\1/p" "$workflow")"
if [[ -z "$current" ]]; then
  echo "Could not find FFTW_VERSION in $workflow" >&2
  exit 1
fi

version="${1:-}"
if [[ -z "$version" ]]; then
  # Stable releases only: alpha/beta tarballs carry a suffix.
  version="$(fetch https://www.fftw.org/download.html |
    grep -oE 'fftw-3\.[0-9]+\.[0-9]+\.tar\.gz' |
    sed -E 's/^fftw-(.*)\.tar\.gz$/\1/' | sort -uV | tail -n1)"
fi
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Unexpected FFTW version '$version'" >&2
  exit 1
fi

output previous "$current"
output version "$version"

if [[ "$version" == "$current" ]]; then
  echo "FFTW is already at $current."
  output changed false
  exit 0
fi
newest="$(printf '%s\n%s\n' "$current" "$version" | sort -V | tail -n1)"
if [[ "$newest" != "$version" && "${ALLOW_DOWNGRADE:-0}" != 1 ]]; then
  echo "Refusing to downgrade FFTW from $current to $version." >&2
  exit 1
fi

tarball="fftw-${version}.tar.gz"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fetch -o "$tmp/$tarball" "https://www.fftw.org/${tarball}"
md5="$(fetch "https://www.fftw.org/${tarball}.md5sum" | awk -v f="$tarball" '$2 == f {print $1}')"
if [[ ! "$md5" =~ ^[0-9a-f]{32}$ ]]; then
  echo "Could not read the published md5sum of $tarball." >&2
  exit 1
fi
actual_md5="$(md5sum "$tmp/$tarball" | awk '{print $1}')"
if [[ "$actual_md5" != "$md5" ]]; then
  echo "md5 of $tarball ($actual_md5) does not match the published md5sum ($md5)." >&2
  exit 1
fi
sha256="$(sha256sum "$tmp/$tarball" | awk '{print $1}')"
echo "Verified $tarball against the published md5sum."

sed -i -E \
  -e "s/^  FFTW_VERSION: '[^']+'$/  FFTW_VERSION: '${version}'/" \
  -e "s/^  FFTW_SHA256: '[0-9a-f]+'$/  FFTW_SHA256: '${sha256}'/" \
  -e "s/^  FFTW_MD5: '[0-9a-f]+'$/  FFTW_MD5: '${md5}'/" \
  -e "s/fftw-[0-9]+\.[0-9]+\.[0-9]+\.tar\.gz/${tarball}/g" \
  "$workflow"
grep -qxF "  FFTW_VERSION: '${version}'" "$workflow"
grep -qxF "  FFTW_SHA256: '${sha256}'" "$workflow"
grep -qxF "  FFTW_MD5: '${md5}'" "$workflow"

echo "Updated FFTW from $current to $version (sha256 $sha256, md5 $md5)."
output changed true
