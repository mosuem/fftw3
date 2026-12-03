"""Patches FFTW's CMakeLists.txt for portable SIMD builds with MSVC.

FFTW 3.3.10 applies the SSE/SSE2/AVX/AVX2/FMA compiler flags to the whole
fftw3 target. With MSVC that means /arch:AVX2 code generation in generic code,
so the DLL would crash on CPUs without AVX2. FFTW 3.3.11 restricts the flags
to the SIMD codelet sources, but sets them with `set_source_files_properties
(... COMPILE_FLAGS ...)`, so the FMA flags replace the AVX2 ones (and SSE2
replaces SSE) on the shared sources.

Both layouts are rewritten to append each flag to the SIMD codelet sources
only, like the autotools build, relying on FFTW's runtime CPU detection.

It also lets MSVC x64 enable the SSE2 codelets: SSE2 is baseline on x64 and
MSVC rejects /arch:SSE2 there, which made upstream's flag probe disable SSE2.

Usage: python patch_fftw_cmake.py path/to/CMakeLists.txt
"""

import re
import sys


def replace_once(text: str, old: str, new: str) -> str:
  count = text.count(old)
  if count != 1:
    raise SystemExit(f"expected exactly one occurrence of {old!r}, found {count}")
  return text.replace(old, new)


def replace_flag_block(text: str, name: str, sources: str) -> str:
  """Replaces the `if (HAVE_<name>) ... endif ()` block that uses <name>_FLAG."""
  flag = "${" + name + "_FLAG}"
  pattern = re.compile(
      r"^if \(HAVE_" + name + r"\)\n(?:(?!^endif \(\)).*\n)*?endif \(\)",
      re.MULTILINE,
  )
  blocks = [m for m in pattern.finditer(text) if flag in m.group(0)]
  if len(blocks) != 1:
    raise SystemExit(
        f"expected exactly one 'if (HAVE_{name})' block using {flag}, "
        f"found {len(blocks)}"
    )
  block = blocks[0]
  new = (
      f"if (HAVE_{name})\n"
      f"  set_property (SOURCE {sources} APPEND PROPERTY COMPILE_OPTIONS {flag})\n"
      "endif ()"
  )
  return text[: block.start()] + new + text[block.end() :]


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

  sse2 = "${fftw_dft_simd_sse2_SOURCE} ${fftw_rdft_simd_sse2_SOURCE}"
  avx = "${fftw_dft_simd_avx_SOURCE} ${fftw_rdft_simd_avx_SOURCE}"
  avx2 = "${fftw_dft_simd_avx2_SOURCE} ${fftw_rdft_simd_avx2_SOURCE}"
  for name, sources in [
      ("SSE", sse2),
      ("SSE2", sse2),
      ("AVX", avx),
      ("AVX2", avx2),
      ("FMA", avx2),
  ]:
    text = replace_flag_block(text, name, sources)

  if re.search(
      r"(target_compile_options|COMPILE_FLAGS).*\$\{(SSE|SSE2|AVX|AVX2|FMA)_FLAG\}",
      text,
  ):
    raise SystemExit("a SIMD flag is still set outside the patched blocks")

  with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
  print(f"patched {path}")


if __name__ == "__main__":
  main()
