import 'package:code_assets/code_assets.dart';
import 'package:meta/meta.dart';

/// Code asset name for the double-precision (`fftw_*`) FFTW3 bindings library.
const String doubleAssetName = 'src/bindings/fftw3_double_bindings.g.dart';

/// Code asset name for the single-precision (`fftwf_*`) FFTW3 bindings library.
const String floatAssetName = 'src/bindings/fftw3_float_bindings.g.dart';

/// Target triple metadata for prebuilt FFTW3 GitHub Release artifacts.
@immutable
final class Fftw3Target {
  /// Creates an [Fftw3Target] descriptor.
  const Fftw3Target({
    required this.key,
    required this.os,
    required this.architecture,
    this.iosSdk,
    required this.doubleArtifactName,
    required this.floatArtifactName,
    required this.doubleCanonicalFileName,
    required this.floatCanonicalFileName,
  });

  /// Target identifier used in cache paths and release artifact names
  /// (for example `linux-x64` or `ios-arm64-sim`).
  final String key;

  /// Target operating system.
  final OS os;

  /// Target CPU architecture.
  final Architecture architecture;

  /// Target iOS SDK (`IOSSdk.iPhoneOS` or `IOSSdk.iPhoneSimulator`) when
  /// [os] is [OS.iOS]; otherwise `null`.
  final IOSSdk? iosSdk;

  /// Release asset filename for the double-precision FFTW3 library.
  final String doubleArtifactName;

  /// Release asset filename for the single-precision FFTW3 library.
  final String floatArtifactName;

  /// Canonical bundled filename for the double-precision FFTW3 library.
  final String doubleCanonicalFileName;

  /// Canonical bundled filename for the single-precision FFTW3 library.
  final String floatCanonicalFileName;

  /// Release asset filename for the static double-precision FFTW3 library,
  /// which hook/link.dart links into a tree-shaken dynamic library (for
  /// example `libfftw3-linux-x64.a` or `fftw3-windows-x64.lib`).
  String get doubleStaticArtifactName => os.staticlibFileName('fftw3-$key');

  /// Release asset filename for the static single-precision FFTW3 library
  /// (for example `libfftw3f-linux-x64.a` or `fftw3f-windows-x64.lib`).
  String get floatStaticArtifactName => os.staticlibFileName('fftw3f-$key');

  /// Resolves [code] to a supported [Fftw3Target], or returns `null` if the
  /// target combination is not in [supportedFftw3Targets].
  static Fftw3Target? tryFromCodeConfig(CodeConfig code) {
    final targetOs = code.targetOS;
    final targetArch = code.targetArchitecture;
    final targetIosSdk = targetOs == OS.iOS ? code.iOS.targetSdk : null;

    for (final target in supportedFftw3Targets) {
      if (target.os == targetOs &&
          target.architecture == targetArch &&
          target.iosSdk == targetIosSdk) {
        return target;
      }
    }
    return null;
  }

  /// Resolves [code] to a supported [Fftw3Target], throwing [UnsupportedError]
  /// if no prebuilt artifact target matches.
  static Fftw3Target fromCodeConfig(CodeConfig code) {
    final target = tryFromCodeConfig(code);
    if (target != null) {
      return target;
    }

    final iosDetail = code.targetOS == OS.iOS
        ? ', iosSdk=${code.iOS.targetSdk}'
        : '';
    final supportedKeys = supportedFftw3Targets.map((t) => t.key).join(', ');
    throw UnsupportedError(
      'Unsupported FFTW3 target: os=${code.targetOS}, '
      'arch=${code.targetArchitecture}$iosDetail. '
      'Supported targets: $supportedKeys.',
    );
  }
}

/// Complete list of 11 prebuilt FFTW3 release targets.
const List<Fftw3Target> supportedFftw3Targets = <Fftw3Target>[
  Fftw3Target(
    key: 'linux-x64',
    os: OS.linux,
    architecture: Architecture.x64,
    doubleArtifactName: 'libfftw3-linux-x64.so',
    floatArtifactName: 'libfftw3f-linux-x64.so',
    doubleCanonicalFileName: 'libfftw3.so',
    floatCanonicalFileName: 'libfftw3f.so',
  ),
  Fftw3Target(
    key: 'linux-arm64',
    os: OS.linux,
    architecture: Architecture.arm64,
    doubleArtifactName: 'libfftw3-linux-arm64.so',
    floatArtifactName: 'libfftw3f-linux-arm64.so',
    doubleCanonicalFileName: 'libfftw3.so',
    floatCanonicalFileName: 'libfftw3f.so',
  ),
  Fftw3Target(
    key: 'macos-arm64',
    os: OS.macOS,
    architecture: Architecture.arm64,
    doubleArtifactName: 'libfftw3-macos-arm64.dylib',
    floatArtifactName: 'libfftw3f-macos-arm64.dylib',
    doubleCanonicalFileName: 'libfftw3.dylib',
    floatCanonicalFileName: 'libfftw3f.dylib',
  ),
  Fftw3Target(
    key: 'macos-x64',
    os: OS.macOS,
    architecture: Architecture.x64,
    doubleArtifactName: 'libfftw3-macos-x64.dylib',
    floatArtifactName: 'libfftw3f-macos-x64.dylib',
    doubleCanonicalFileName: 'libfftw3.dylib',
    floatCanonicalFileName: 'libfftw3f.dylib',
  ),
  Fftw3Target(
    key: 'windows-x64',
    os: OS.windows,
    architecture: Architecture.x64,
    doubleArtifactName: 'fftw3-windows-x64.dll',
    floatArtifactName: 'fftw3f-windows-x64.dll',
    doubleCanonicalFileName: 'fftw3.dll',
    floatCanonicalFileName: 'fftw3f.dll',
  ),
  Fftw3Target(
    key: 'windows-arm64',
    os: OS.windows,
    architecture: Architecture.arm64,
    doubleArtifactName: 'fftw3-windows-arm64.dll',
    floatArtifactName: 'fftw3f-windows-arm64.dll',
    doubleCanonicalFileName: 'fftw3.dll',
    floatCanonicalFileName: 'fftw3f.dll',
  ),
  Fftw3Target(
    key: 'android-arm64',
    os: OS.android,
    architecture: Architecture.arm64,
    doubleArtifactName: 'libfftw3-android-arm64.so',
    floatArtifactName: 'libfftw3f-android-arm64.so',
    doubleCanonicalFileName: 'libfftw3.so',
    floatCanonicalFileName: 'libfftw3f.so',
  ),
  Fftw3Target(
    key: 'android-x64',
    os: OS.android,
    architecture: Architecture.x64,
    doubleArtifactName: 'libfftw3-android-x64.so',
    floatArtifactName: 'libfftw3f-android-x64.so',
    doubleCanonicalFileName: 'libfftw3.so',
    floatCanonicalFileName: 'libfftw3f.so',
  ),
  Fftw3Target(
    key: 'ios-arm64',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneOS,
    doubleArtifactName: 'libfftw3-ios-arm64.dylib',
    floatArtifactName: 'libfftw3f-ios-arm64.dylib',
    doubleCanonicalFileName: 'libfftw3.dylib',
    floatCanonicalFileName: 'libfftw3f.dylib',
  ),
  Fftw3Target(
    key: 'ios-arm64-sim',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneSimulator,
    doubleArtifactName: 'libfftw3-ios-arm64-sim.dylib',
    floatArtifactName: 'libfftw3f-ios-arm64-sim.dylib',
    doubleCanonicalFileName: 'libfftw3.dylib',
    floatCanonicalFileName: 'libfftw3f.dylib',
  ),
  Fftw3Target(
    key: 'ios-x64-sim',
    os: OS.iOS,
    architecture: Architecture.x64,
    iosSdk: IOSSdk.iPhoneSimulator,
    doubleArtifactName: 'libfftw3-ios-x64-sim.dylib',
    floatArtifactName: 'libfftw3f-ios-x64-sim.dylib',
    doubleCanonicalFileName: 'libfftw3.dylib',
    floatCanonicalFileName: 'libfftw3f.dylib',
  ),
];

/// Sorted list of the 22 prebuilt FFTW3 shared library release artifact
/// filenames, which the build hook bundles when linking is disabled.
final List<String> dynamicReleaseArtifacts = List<String>.unmodifiable(
  <String>[
    for (final target in supportedFftw3Targets) ...<String>[
      target.doubleArtifactName,
      target.floatArtifactName,
    ],
  ]..sort(),
);

/// Sorted list of the 22 prebuilt FFTW3 static library release artifact
/// filenames, which the link hook links into tree-shaken dynamic libraries.
final List<String> staticReleaseArtifacts = List<String>.unmodifiable(
  <String>[
    for (final target in supportedFftw3Targets) ...<String>[
      target.doubleStaticArtifactName,
      target.floatStaticArtifactName,
    ],
  ]..sort(),
);

/// Sorted list of all 44 expected prebuilt FFTW3 release artifact filenames.
final List<String> allReleaseArtifacts = List<String>.unmodifiable(
  <String>[...dynamicReleaseArtifacts, ...staticReleaseArtifacts]..sort(),
);
