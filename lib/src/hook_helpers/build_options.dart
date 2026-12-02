import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:meta/meta.dart';
import 'package:path/path.dart' as p;

import 'target.dart';

/// Default GitHub Releases base URL for prebuilt FFTW3 artifacts.
const String defaultReleaseBaseUrl =
    'https://github.com/mosuem/fftw3/releases/download';

/// Resolution mode configured under `hooks.user_defines.fftw3.buildMode`.
enum Fftw3BuildMode {
  /// Download target shared libraries from pinned GitHub Releases and verify
  /// their SHA-256 digests.
  fetch,

  /// Resolve shared libraries dynamically from the host system loader
  /// (`DynamicLoadingSystem`).
  system,

  /// Bundle user-supplied local shared libraries (`DynamicLoadingBundled`).
  local,
}

/// Validated build hook options parsed from `hooks.user_defines.fftw3`.
@immutable
final class Fftw3BuildOptions {
  /// Creates a validated [Fftw3BuildOptions] instance.
  const Fftw3BuildOptions({
    required this.buildMode,
    this.doubleLibrary,
    this.floatLibrary,
    this.localDoublePath,
    this.localFloatPath,
    this.localPath,
    this.releaseBaseUrl = defaultReleaseBaseUrl,
  });

  /// Parses and validates options from [defines].
  factory Fftw3BuildOptions.fromDefines(HookInputUserDefines defines) {
    return Fftw3BuildOptions(
      buildMode: _parseBuildMode(defines['buildMode']),
      doubleLibrary: _parseOptionalLibrary(defines, 'doubleLibrary'),
      floatLibrary: _parseOptionalLibrary(defines, 'floatLibrary'),
      localDoublePath: _parseOptionalPath(defines, 'localDoublePath'),
      localFloatPath: _parseOptionalPath(defines, 'localFloatPath'),
      localPath: _parseOptionalPath(defines, 'localPath'),
      releaseBaseUrl: _parseReleaseBaseUrl(defines['releaseBaseUrl']),
    );
  }

  /// Active native library resolution mode (defaults to [Fftw3BuildMode.fetch]).
  final Fftw3BuildMode buildMode;

  /// Optional system library override for `fftw3` double precision.
  final String? doubleLibrary;

  /// Optional system library override for `fftw3f` single precision.
  final String? floatLibrary;

  /// Optional explicit local path for the double-precision shared library.
  final Uri? localDoublePath;

  /// Optional explicit local path for the single-precision shared library.
  final Uri? localFloatPath;

  /// Optional directory containing local double- and single-precision shared
  /// libraries.
  final Uri? localPath;

  /// Base URL used in [Fftw3BuildMode.fetch] mode (without trailing slash).
  final String releaseBaseUrl;

  /// Resolves the system library URI for double precision on [targetOS].
  Uri resolveSystemDoubleLibrary(OS targetOS) {
    if (doubleLibrary != null) {
      return _libraryStringToUri(doubleLibrary!);
    }
    return switch (targetOS) {
      OS.linux => Uri.file('libfftw3_threads.so.3'),
      OS.macOS => Uri.file('libfftw3.dylib'),
      OS.windows => Uri.file('fftw3.dll'),
      OS.android => Uri.file('libfftw3.so'),
      OS.iOS => Uri.file('libfftw3.dylib'),
      _ => throw UnsupportedError(
        'No default system FFTW3 double library for OS $targetOS. '
        'Specify hooks.user_defines.fftw3.doubleLibrary to override.',
      ),
    };
  }

  /// Resolves the system library URI for single precision on [targetOS].
  Uri resolveSystemFloatLibrary(OS targetOS) {
    if (floatLibrary != null) {
      return _libraryStringToUri(floatLibrary!);
    }
    return switch (targetOS) {
      OS.linux => Uri.file('libfftw3f_threads.so.3'),
      OS.macOS => Uri.file('libfftw3f.dylib'),
      OS.windows => Uri.file('fftw3f.dll'),
      OS.android => Uri.file('libfftw3f.so'),
      OS.iOS => Uri.file('libfftw3f.dylib'),
      _ => throw UnsupportedError(
        'No default system FFTW3 float library for OS $targetOS. '
        'Specify hooks.user_defines.fftw3.floatLibrary to override.',
      ),
    };
  }

  /// Resolves local double- and single-precision library files for [codeConfig].
  ({File doubleFile, File floatFile}) resolveLocalLibraries(
    CodeConfig codeConfig,
  ) {
    if (localDoublePath == null && localPath == null) {
      throw ArgumentError(
        'buildMode=local requires localDoublePath or localPath to be set.',
      );
    }
    if (localFloatPath == null && localPath == null) {
      throw ArgumentError(
        'buildMode=local requires localFloatPath or localPath to be set.',
      );
    }

    String? localDirPath;
    if (localDoublePath == null || localFloatPath == null) {
      localDirPath = localPath!.toFilePath();
      if (!Directory(localDirPath).existsSync()) {
        throw FileSystemException(
          'Local FFTW3 library directory does not exist.',
          localDirPath,
        );
      }
    }

    final target = Fftw3Target.tryFromCodeConfig(codeConfig);
    final doubleFile = _resolveSingleLocalFile(
      explicitUri: localDoublePath,
      localDirPath: localDirPath,
      canonicalName: codeConfig.targetOS.dylibFileName('fftw3'),
      targetArtifactName: target?.doubleArtifactName,
      precisionLabel: 'double',
    );
    final floatFile = _resolveSingleLocalFile(
      explicitUri: localFloatPath,
      localDirPath: localDirPath,
      canonicalName: codeConfig.targetOS.dylibFileName('fftw3f'),
      targetArtifactName: target?.floatArtifactName,
      precisionLabel: 'float',
    );

    return (doubleFile: doubleFile, floatFile: floatFile);
  }

  static File _resolveSingleLocalFile({
    required Uri? explicitUri,
    required String? localDirPath,
    required String canonicalName,
    required String? targetArtifactName,
    required String precisionLabel,
  }) {
    if (explicitUri != null) {
      final file = File.fromUri(explicitUri);
      if (!file.existsSync()) {
        throw FileSystemException(
          'Local FFTW3 $precisionLabel library does not exist.',
          file.path,
        );
      }
      return file;
    }

    final dirPath = localDirPath!;
    final canonicalCandidate = File(p.join(dirPath, canonicalName));
    if (canonicalCandidate.existsSync()) {
      return canonicalCandidate;
    }

    if (targetArtifactName != null) {
      final targetCandidate = File(p.join(dirPath, targetArtifactName));
      if (targetCandidate.existsSync()) {
        return targetCandidate;
      }
    }

    final searchedNames = <String>[
      canonicalName,
      if (targetArtifactName != null && targetArtifactName != canonicalName)
        targetArtifactName,
    ].join(' or ');
    throw FileSystemException(
      'Local FFTW3 $precisionLabel library not found in directory '
      '(looked for $searchedNames).',
      canonicalCandidate.path,
    );
  }

  static Fftw3BuildMode _parseBuildMode(Object? raw) {
    if (raw == null) {
      return Fftw3BuildMode.fetch;
    }
    if (raw is! String) {
      throw ArgumentError.value(
        raw,
        'buildMode',
        'Expected a string: fetch, system, or local.',
      );
    }
    return switch (raw) {
      'fetch' => Fftw3BuildMode.fetch,
      'system' => Fftw3BuildMode.system,
      'local' => Fftw3BuildMode.local,
      _ => throw ArgumentError.value(
        raw,
        'buildMode',
        'Unsupported buildMode. Expected one of: fetch, system, local.',
      ),
    };
  }

  static String? _parseOptionalLibrary(
    HookInputUserDefines defines,
    String key,
  ) {
    final raw = defines[key];
    if (raw == null) {
      return null;
    }
    if (raw is! String) {
      throw ArgumentError.value(raw, key, 'Expected a non-empty string.');
    }
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      throw ArgumentError.value(raw, key, 'Expected a non-empty string.');
    }

    if (trimmed.contains('://')) {
      final parsed = Uri.tryParse(trimmed);
      if (parsed == null || parsed.scheme != 'file') {
        throw ArgumentError.value(
          raw,
          key,
          'System library URI must use the file:// scheme or be a library '
          'name/path.',
        );
      }
      try {
        final filePath = parsed.toFilePath();
        if (filePath.isEmpty ||
            filePath.endsWith('/') ||
            filePath.endsWith(r'\')) {
          throw ArgumentError.value(
            raw,
            key,
            'System library file:// URI must specify a library file path.',
          );
        }
      } on UnsupportedError catch (e) {
        throw ArgumentError.value(raw, key, 'Invalid file:// URI: $e');
      }
    } else {
      if (trimmed.endsWith('/') || trimmed.endsWith(r'\')) {
        throw ArgumentError.value(
          raw,
          key,
          'System library must be a library name or file path, not a '
          'directory.',
        );
      }
      try {
        Uri.file(trimmed).toFilePath();
      } on UnsupportedError catch (e) {
        throw ArgumentError.value(raw, key, 'Invalid library path: $e');
      }
    }

    return trimmed;
  }

  static Uri? _parseOptionalPath(HookInputUserDefines defines, String key) {
    final raw = defines[key];
    if (raw == null) {
      return null;
    }
    if (raw is! String) {
      throw ArgumentError.value(raw, key, 'Expected a non-empty path string.');
    }
    if (raw.trim().isEmpty) {
      throw ArgumentError.value(raw, key, 'Expected a non-empty path string.');
    }
    final resolved = defines.path(key);
    if (resolved == null) {
      throw ArgumentError.value(raw, key, 'Could not resolve local path.');
    }
    return resolved;
  }

  static String _parseReleaseBaseUrl(Object? raw) {
    if (raw == null) {
      return defaultReleaseBaseUrl;
    }
    if (raw is! String) {
      throw ArgumentError.value(
        raw,
        'releaseBaseUrl',
        'Expected an http or https URL string.',
      );
    }
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      throw ArgumentError.value(
        raw,
        'releaseBaseUrl',
        'Expected a non-empty http or https URL string.',
      );
    }
    final parsed = Uri.tryParse(trimmed);
    if (parsed == null ||
        (parsed.scheme != 'http' && parsed.scheme != 'https') ||
        parsed.host.isEmpty ||
        parsed.hasQuery ||
        parsed.hasFragment ||
        (parsed.hasPort && (parsed.port < 1 || parsed.port > 65535))) {
      throw ArgumentError.value(
        raw,
        'releaseBaseUrl',
        'Expected a valid http or https URL with a non-empty host and no '
            'query or fragment.',
      );
    }
    return trimmed.replaceAll(RegExp(r'/+$'), '');
  }

  static final RegExp _releaseTagPattern = RegExp(
    r'^[A-Za-z0-9][A-Za-z0-9._+-]*$',
  );

  /// Validates and trims a release version tag.
  static String validateReleaseVersion(String rawVersion) {
    final trimmed = rawVersion.trim();
    if (trimmed.isEmpty ||
        trimmed.contains('..') ||
        !_releaseTagPattern.hasMatch(trimmed)) {
      throw ArgumentError.value(
        rawVersion,
        'version',
        'Expected a valid release tag using [A-Za-z0-9._+-] without "..", '
            'slashes, whitespace, or control characters.',
      );
    }
    return trimmed;
  }

  static Uri _libraryStringToUri(String value) {
    if (value.contains('://')) {
      return Uri.parse(value);
    }
    return Uri.file(value);
  }
}
