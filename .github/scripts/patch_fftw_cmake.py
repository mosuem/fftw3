"""Patches FFTW 3.3.10's CMakeLists.txt for portable SIMD builds with MSVC.

Upstream applies the SSE2/AVX/AVX2/FMA compiler flags to the whole fftw3
target. With MSVC that means /arch:AVX2 code generation in generic code, so
the DLL would crash on CPUs without AVX2. The autotools build instead compiles
only the SIMD codelets with those flags and relies on FFTW's runtime CPU
detection; this patch does the same for the CMake build.

It also lets MSVC x64 enable the SSE2 codelets: SSE2 is baseline on x64 and
MSVC rejects /arch:SSE2 there, which made upstream's flag probe disable SSE2.

Usage: python patch_fftw_cmake.py path/to/CMakeLists.txt
"""

import sys


def replace_once(text: str, old: str, new: str) -> str:
  count = text.count(old)
  if count != 1:
    raise SystemExit(f"expected exactly one occurrence of {old!r}, found {count}")
  return text.replace(old, new)


def main() -> None:
  path = sys.argv[1]
  with open(path, encoding="utf-8", newline="") as f:
    text = f.read()
  text = text.replace("\r\n", "\n")

  # MSVC x64: SSE2 is always available; accept a harmless define as the flag.
  text = replace_once(
      text,
      'foreach (FLAG "-msse2" "/arch:SSE2")',
      'foreach (FLAG "-msse2" "/arch:SSE2" "/DFFTW_MSVC_X64_SSE2")',
  )

  simd_sources = {
      "SSE2": "${fftw_dft_simd_sse2_SOURCE} ${fftw_rdft_simd_sse2_SOURCE}",
      "AVX": "${fftw_dft_simd_avx_SOURCE} ${fftw_rdft_simd_avx_SOURCE}",
      "AVX2": "${fftw_dft_simd_avx2_SOURCE} ${fftw_rdft_simd_avx2_SOURCE}",
      "FMA": "${fftw_dft_simd_avx2_SOURCE} ${fftw_rdft_simd_avx2_SOURCE}",
  }
  for name, sources in simd_sources.items():
    text = replace_once(
        text,
        f"if (HAVE_{name})\n"
        f"  target_compile_options (${{fftw3_lib}} PRIVATE ${{{name}_FLAG}})\n"
        "endif ()",
        f"if (HAVE_{name})\n"
        f"  set_property (SOURCE {sources} APPEND PROPERTY COMPILE_OPTIONS"
        f" ${{{name}_FLAG}})\n"
        "endif ()",
    )

  with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
  print(f"patched {path}")


if __name__ == "__main__":
  main()
