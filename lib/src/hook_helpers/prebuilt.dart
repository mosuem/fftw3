import 'dart:io';

import 'package:hooks/hooks.dart';

import 'build_options.dart';
import 'fetcher.dart';
import 'hashes.dart';
import 'precision.dart';
import 'target.dart';

/// The prebuilt FFTW3 libraries of the pinned release for one target, as
/// used by the `fetch` build mode of hook/build.dart and the fallback of
/// hook/link.dart.
final class Fftw3PrebuiltLibraries {
  /// Creates the prebuilt libraries of [target] for [input].
  ///
  /// The overrides allow deterministic testing of the `fetch` build mode
  /// without modifying the checked-in release hashes.
  factory Fftw3PrebuiltLibraries({
    required HookInput input,
    required Fftw3BuildOptions options,
    required Fftw3Target target,
    Map<String, String>? fileHashesOverride,
    String? versionOverride,
    Duration? retryDelayOverride,
    int? maxAttemptsOverride,
  }) {
    final activeVersion = Fftw3BuildOptions.validateReleaseVersion(
      versionOverride ?? version,
    );
    return Fftw3PrebuiltLibraries._(
      target: target,
      hashes: fileHashesOverride ?? fileHashes,
      cacheDirectory: Directory.fromUri(
        input.outputDirectoryShared.resolve(
          'fftw3-$activeVersion/${target.key}/',
        ),
      ),
      fetcher: Fftw3Fetcher(
        releaseBaseUrl: options.releaseBaseUrl,
        releaseVersion: activeVersion,
        initialRetryDelay:
            retryDelayOverride ?? const Duration(milliseconds: 500),
        maxAttempts: maxAttemptsOverride ?? 3,
      ),
    );
  }

  Fftw3PrebuiltLibraries._({
    required this.target,
    required this.hashes,
    required this.cacheDirectory,
    required Fftw3Fetcher fetcher,
  }) : _fetcher = fetcher;

  /// The target of the libraries.
  final Fftw3Target target;

  /// The SHA-256 digests of the release artifacts by name.
  final Map<String, String> hashes;

  /// The directory the verified libraries are cached in.
  final Directory cacheDirectory;

  final Fftw3Fetcher _fetcher;

  /// The release tag the libraries are downloaded from.
  String get releaseVersion => _fetcher.releaseVersion;

  /// Whether the pinned release has the static libraries of [target].
  ///
  /// Releases published before the link hook only have dynamic libraries.
  bool get hasStaticLibraries =>
      hashes.containsKey(target.doubleStaticArtifactName) &&
      hashes.containsKey(target.floatStaticArtifactName);

  /// Returns the verified libraries of both precisions, downloading them if
  /// they are not cached.
  ///
  /// Checks that both hashes are pinned before downloading anything.
  Future<Map<Fftw3Precision, Uri>> fetchAll({required bool static}) async {
    for (final precision in Fftw3Precision.values) {
      _hash(precision.artifactName(target, static: static));
    }
    return {
      for (final precision in Fftw3Precision.values)
        precision: await fetch(precision, static: static),
    };
  }

  /// Returns the verified library of [precision], downloading it if it is not
  /// cached.
  Future<Uri> fetch(Fftw3Precision precision, {required bool static}) {
    final artifactName = precision.artifactName(target, static: static);
    return _fetcher.fetchVerified(
      cacheDirectory: cacheDirectory,
      canonicalFileName: precision.canonicalFileName(target, static: static),
      artifactName: artifactName,
      expectedSha256: _hash(artifactName),
    );
  }

  String _hash(String artifactName) {
    final hash = hashes[artifactName];
    if (hash == null) {
      throw StateError(
        'Missing SHA-256 hash for release artifact $artifactName in hashes '
        'manifest.',
      );
    }
    return hash;
  }
}
