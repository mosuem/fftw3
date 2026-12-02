import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:fftw3/src/hook_helpers/build_options.dart';
import 'package:fftw3/src/hook_helpers/fetcher.dart';
import 'package:fftw3/src/hook_helpers/hashes.dart';
import 'package:fftw3/src/hook_helpers/target.dart';
import 'package:hooks/hooks.dart';
import 'package:path/path.dart' as p;

/// Entrypoint invoked by the Dart native assets build hook runner.
Future<void> main(List<String> args) => runBuild(args);

/// Executes the `fftw3` native assets build hook.
///
/// Optional override parameters allow deterministic local testing of the
/// `fetch` resolution path without modifying checked-in release hashes.
Future<void> runBuild(
  List<String> args, {
  Map<String, String>? fileHashesOverride,
  String? versionOverride,
  Duration? retryDelayOverride,
  int? maxAttemptsOverride,
}) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }

    final codeConfig = input.config.code;
    if (codeConfig.linkModePreference == LinkModePreference.static) {
      throw UnsupportedError(
        'fftw3 provides dynamic libraries only; '
        'LinkModePreference.static is not supported.',
      );
    }

    final options = Fftw3BuildOptions.fromDefines(input.userDefines);
    switch (options.buildMode) {
      case Fftw3BuildMode.system:
        final doubleUri = options.resolveSystemDoubleLibrary(
          codeConfig.targetOS,
        );
        final floatUri = options.resolveSystemFloatLibrary(codeConfig.targetOS);
        output.assets.code.addAll(<CodeAsset>[
          CodeAsset(
            package: input.packageName,
            name: doubleAssetName,
            linkMode: DynamicLoadingSystem(doubleUri),
          ),
          CodeAsset(
            package: input.packageName,
            name: floatAssetName,
            linkMode: DynamicLoadingSystem(floatUri),
          ),
        ]);

      case Fftw3BuildMode.local:
        final (:doubleFile, :floatFile) = options.resolveLocalLibraries(
          codeConfig,
        );
        final outDir = Directory.fromUri(input.outputDirectory);
        await outDir.create(recursive: true);

        final doubleDest = File(
          p.join(outDir.path, codeConfig.targetOS.dylibFileName('fftw3')),
        );
        final floatDest = File(
          p.join(outDir.path, codeConfig.targetOS.dylibFileName('fftw3f')),
        );

        await _copyIfDifferent(doubleFile, doubleDest);
        await _copyIfDifferent(floatFile, floatDest);

        output.assets.code.addAll(<CodeAsset>[
          CodeAsset(
            package: input.packageName,
            name: doubleAssetName,
            linkMode: DynamicLoadingBundled(),
            file: doubleDest.uri,
          ),
          CodeAsset(
            package: input.packageName,
            name: floatAssetName,
            linkMode: DynamicLoadingBundled(),
            file: floatDest.uri,
          ),
        ]);
        output.dependencies.addAll(<Uri>{doubleFile.uri, floatFile.uri});

      case Fftw3BuildMode.fetch:
        final target = Fftw3Target.fromCodeConfig(codeConfig);
        final activeVersion = Fftw3BuildOptions.validateReleaseVersion(
          versionOverride ?? version,
        );
        final activeHashes = fileHashesOverride ?? fileHashes;

        final doubleHash = activeHashes[target.doubleArtifactName];
        if (doubleHash == null) {
          throw StateError(
            'Missing SHA-256 hash for release artifact '
            '${target.doubleArtifactName} in hashes manifest.',
          );
        }
        final floatHash = activeHashes[target.floatArtifactName];
        if (floatHash == null) {
          throw StateError(
            'Missing SHA-256 hash for release artifact '
            '${target.floatArtifactName} in hashes manifest.',
          );
        }

        final cacheDir = Directory.fromUri(
          input.outputDirectoryShared.resolve(
            'fftw3-$activeVersion/${target.key}/',
          ),
        );
        final fetcher = Fftw3Fetcher(
          releaseBaseUrl: options.releaseBaseUrl,
          releaseVersion: activeVersion,
          initialRetryDelay:
              retryDelayOverride ?? const Duration(milliseconds: 500),
          maxAttempts: maxAttemptsOverride ?? 3,
        );

        final doubleFileUri = await fetcher.fetchVerified(
          cacheDirectory: cacheDir,
          canonicalFileName: target.doubleCanonicalFileName,
          artifactName: target.doubleArtifactName,
          expectedSha256: doubleHash,
        );
        final floatFileUri = await fetcher.fetchVerified(
          cacheDirectory: cacheDir,
          canonicalFileName: target.floatCanonicalFileName,
          artifactName: target.floatArtifactName,
          expectedSha256: floatHash,
        );

        output.assets.code.addAll(<CodeAsset>[
          CodeAsset(
            package: input.packageName,
            name: doubleAssetName,
            linkMode: DynamicLoadingBundled(),
            file: doubleFileUri,
          ),
          CodeAsset(
            package: input.packageName,
            name: floatAssetName,
            linkMode: DynamicLoadingBundled(),
            file: floatFileUri,
          ),
        ]);
    }

    output.dependencies.add(input.packageRoot.resolve('pubspec.yaml'));
  });
}

Future<void> _copyIfDifferent(File source, File destination) async {
  final resolvedSource = await source.resolveSymbolicLinks();
  if (await destination.exists()) {
    final resolvedDest = await destination.resolveSymbolicLinks();
    if (resolvedSource == resolvedDest) {
      return;
    }
  }
  final tempDest = File(
    '${destination.path}.tmp.$pid.${DateTime.now().microsecondsSinceEpoch}',
  );
  var renamed = false;
  try {
    await File(resolvedSource).copy(tempDest.path);
    await tempDest.rename(destination.path);
    renamed = true;
  } finally {
    if (!renamed && await tempDest.exists()) {
      try {
        await tempDest.delete();
      } catch (_) {}
    }
  }
}
