#!/usr/bin/env bash
# Downloads the pinned upstream FFTW release tarball, verifies it against the
# published checksums (FFTW_SHA256 / FFTW_MD5 from the workflow env), and
# extracts it to ./fftw-src.
set -euo pipefail

: "${FFTW_VERSION:?}" "${FFTW_SHA256:?}" "${FFTW_MD5:?}"
tarball="fftw-${FFTW_VERSION}.tar.gz"
urls=(
  "https://www.fftw.org/${tarball}"
  "https://fftw.org/pub/fftw/${tarball}"
  "http://www.fftw.org/pub/fftw/${tarball}"
)

for url in "${urls[@]}"; do
  if curl -fsSL --retry 5 --retry-delay 5 -o "${tarball}" "${url}"; then
    echo "Downloaded ${url}"
    break
  fi
  echo "Download failed from ${url}" >&2
  rm -f "${tarball}"
done
test -s "${tarball}"

if command -v sha256sum >/dev/null 2>&1; then
  actual_sha256="$(sha256sum "${tarball}" | awk '{print $1}')"
else
  actual_sha256="$(shasum -a 256 "${tarball}" | awk '{print $1}')"
fi
if command -v md5sum >/dev/null 2>&1; then
  actual_md5="$(md5sum "${tarball}" | awk '{print $1}')"
else
  actual_md5="$(md5 -q "${tarball}")"
fi

if [ "${actual_sha256}" != "${FFTW_SHA256}" ] || [ "${actual_md5}" != "${FFTW_MD5}" ]; then
  echo "Checksum mismatch for ${tarball}:" >&2
  echo "  sha256 ${actual_sha256} (expected ${FFTW_SHA256})" >&2
  echo "  md5    ${actual_md5} (expected ${FFTW_MD5})" >&2
  exit 1
fi
echo "Verified ${tarball}: sha256=${actual_sha256} md5=${actual_md5}"

rm -rf fftw-src
mkdir fftw-src
tar xzf "${tarball}" -C fftw-src --strip-components=1
