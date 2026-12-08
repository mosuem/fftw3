# fftw3

[![pub package](https://img.shields.io/pub/v/fftw3.svg)](https://pub.dev/packages/fftw3)
[![pub points](https://img.shields.io/pub/points/fftw3)](https://pub.dev/packages/fftw3/score)
[![CI](https://github.com/mosuem/fftw3/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mosuem/fftw3/actions/workflows/ci.yml)
[![Binaries](https://github.com/mosuem/fftw3/actions/workflows/artifacts-build.yml/badge.svg?branch=main)](https://github.com/mosuem/fftw3/actions/workflows/artifacts-build.yml)
[![Update FFTW](https://github.com/mosuem/fftw3/actions/workflows/upstream-update.yml/badge.svg)](https://github.com/mosuem/fftw3/actions/workflows/upstream-update.yml)
[![Publish](https://github.com/mosuem/fftw3/actions/workflows/publish.yaml/badge.svg)](https://github.com/mosuem/fftw3/actions/workflows/publish.yaml)

Fast Fourier transforms for Dart, backed by [FFTW](https://www.fftw.org/).
Prebuilt FFTW libraries for all platforms ship through Dart native assets, so
`dart pub add fftw3` is all it takes - no system install needed.

## Why fftw3?

- It is fast. In [the benchmarks](benchmark/RESULTS.md), it was 1.3-3.4x
  faster than `pocketfft`, 5.6-28x faster than `fftea`, and 1.1-2.8x faster
  than SciPy for large sizes.
- Complex, real, and real-to-real (DCT and DST) transforms in 1, 2, 3, or N
  dimensions, plus batched strided transforms, in double and single precision.
- One-shot helpers such as `fft1d` and `rfft1d`, and reusable plans with
  SIMD-aligned buffers for transforming many signals of the same size.
- Plans can be created from several isolates at once, and large transforms
  can use several threads.
- Wisdom export and import, to keep the results of `FFTW_MEASURE` planning
  across runs.
- Most of the FFTW API is available as raw bindings in
  `package:fftw3/ffi.dart`, all but the guru and split-array interfaces.
- A differential test suite checks the transforms against SciPy.

## Quick start

```bash
dart pub add fftw3
```

```dart
import 'dart:typed_data';
import 'package:fftw3/fftw3.dart';

void main() {
  final signal = Float64List.fromList([1.0, 2.0, 3.0, 4.0]);
  final spectrum = rfft1d(signal);
  final scaledBack = irfft1d(spectrum, signal.length);
  print(scaledBack.map((v) => v / signal.length).toList()); // [1, 2, 3, 4]
}
```

Like FFTW, the transforms are not normalized, hence the division by the length
above.

The one-shot helpers plan again on every call. To transform many signals of
the same size, create a plan once and reuse it:

```dart
final plan = FftPlan.r2c1d(1024);
for (final frame in frames) {
  final spectrum = plan.executeList(frame);
  // ...
}
plan.dispose();
```

`FFTW_MEASURE` plans are faster to execute, but take longer to create, as
FFTW times several algorithms. FFTW remembers the results as wisdom, which can
be stored and imported in the next run:

```dart
final plan = FftPlan.r2c1d(1024, flags: FFTW_MEASURE);
await File('fftw.wisdom').writeAsString(FftPlan.exportWisdom());
// In the next run:
FftPlan.importWisdom(await File('fftw.wisdom').readAsString());
```

For large transforms, of around 2^16 elements and more, plans can use several
threads with `FftPlan.plannerThreads = 4;` before creating them.

[`example/fftw3_example.dart`](example/fftw3_example.dart) has a longer tour,
and the [API reference](https://pub.dev/documentation/fftw3/latest/) covers
everything else.

## Platforms

The package ships prebuilt FFTW libraries for Android (arm64, x64), iOS
(arm64, arm64 and x64 simulators), Linux (arm64, x64), macOS (arm64, x64), and
Windows (arm64, x64). They are downloaded during the first build, checked
against pinned SHA-256 hashes, and cached.

To use an FFTW installed on the system instead, set the build mode in the
`pubspec.yaml` of your app:

```yaml
hooks:
  user_defines:
    fftw3:
      buildMode: system
      # Optional, library name or absolute path. The libraries must contain
      # the threads API (`fftw_make_planner_thread_safe`), which Homebrew
      # keeps in separate *_threads libraries:
      # doubleLibrary: /opt/homebrew/opt/fftw/lib/libfftw3_threads.dylib
      # floatLibrary: /opt/homebrew/opt/fftw/lib/libfftw3f_threads.dylib
```

`buildMode: local` bundles your own builds instead, from `localDoublePath` and
`localFloatPath`, or from a `localPath` directory.

## Tree-shaking

When linking is enabled (`dart build`, and Flutter profile and release builds),
the package links its own FFTW libraries with only the functions your app
uses. The library of a precision your app does not use at all is left out.
This is where most of the size goes, as FFTW's planner pulls in all of its
algorithms either way. For an app which only uses `rfft1d` and `irfft1d`, the
bundled libraries shrink from 6.5 MB to 3.0 MB on Linux x64.

- Linking needs a C toolchain for the target (Clang or GCC, Xcode, MSVC, or
  the Android NDK). Without one, for example when cross-compiling, the
  prebuilt libraries are bundled as is, with a warning.
- Without recorded uses, for example with `flutter config
  --no-enable-record-use`, all functions are kept.
- To pass the address of an FFTW function to a `NativeFinalizer`, use
  `fftwAddresses.fftw_free` (or `fftwfAddresses.fftwf_free`) from
  `package:fftw3/ffi.dart` rather than `Native.addressOf`, which is not
  recorded, so the function might be missing from the library.
- The `system` and `local` build modes bundle the libraries without
  tree-shaking.

## License

GPL-2.0-or-later, same as FFTW. This means that apps shipping this package
are covered by the GPL as well. [LICENSE](LICENSE) has the text of the GPL
version 2, and the copyright and license of the bundled FFTW headers are in
[third_party/headers/LICENSE](third_party/headers/LICENSE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for running the tests and benchmarks,
and [RELEASING.md](RELEASING.md) for how FFTW updates and releases are
automated.
