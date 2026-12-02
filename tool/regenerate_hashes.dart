import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:fftw3/src/hook_helpers/build_options.dart';
import 'package:fftw3/src/hook_helpers/hashes.dart' as current_hashes;
import 'package:fftw3/src/hook_helpers/target.dart';
import 'package:path/path.dart' as p;

const String _defaultOutputPath = 'lib/src/hook_helpers/hashes.dart';

const String _usage =
    '''
Regenerates lib/src/hook_helpers/hashes.dart with SHA-256 digests for all 22
prebuilt FFTW3 release artifacts.

Usage:
  dart run tool/regenerate_hashes.dart [options]

Options:
  --version <tag>     Release tag to embed (defaults to current version: ${current_hashes.version}).
  --dir <path>        Compute hashes from a local directory containing all 22 artifacts.
  --base-url <url>    Download artifacts from <url>/<version>/<artifact>
                      (default: $defaultReleaseBaseUrl).
                      Mutually exclusive with --dir.
  --output <path>     Output Dart file path (default: $_defaultOutputPath).
  -h, --help          Show this usage information.
''';

Future<void> main(List<String> args) async {
  String releaseVersion = current_hashes.version;
  String? localDir;
  String? baseUrl;
  String outputPath = _defaultOutputPath;

  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg == '-h' || arg == '--help') {
      stdout.write(_usage);
      return;
    }

    String? readValue(String flag) {
      if (arg == flag) {
        if (i + 1 >= args.length) {
          stderr.writeln('Error: missing value for $flag.');
          stderr.write(_usage);
          exitCode = 64;
          return null;
        }
        return args[++i];
      }
      final prefix = '$flag=';
      if (arg.startsWith(prefix)) {
        return arg.substring(prefix.length);
      }
      return null;
    }

    if (arg == '--version' || arg.startsWith('--version=')) {
      final value = readValue('--version');
      if (value == null) return;
      releaseVersion = value.trim();
    } else if (arg == '--dir' || arg.startsWith('--dir=')) {
      final value = readValue('--dir');
      if (value == null) return;
      localDir = value.trim();
    } else if (arg == '--base-url' || arg.startsWith('--base-url=')) {
      final value = readValue('--base-url');
      if (value == null) return;
      baseUrl = value.trim();
    } else if (arg == '--output' || arg.startsWith('--output=')) {
      final value = readValue('--output');
      if (value == null) return;
      outputPath = value.trim();
    } else {
      stderr.writeln('Error: unknown argument "$arg".');
      stderr.write(_usage);
      exitCode = 64;
      return;
    }
  }

  try {
    releaseVersion = Fftw3BuildOptions.validateReleaseVersion(releaseVersion);
  } on ArgumentError {
    stderr.writeln('Error: --version must be a valid non-empty release tag.');
    exitCode = 64;
    return;
  }

  if (outputPath.isEmpty || Directory(outputPath).existsSync()) {
    stderr.writeln(
      'Error: --output must be a non-empty file path (not a directory).',
    );
    exitCode = 64;
    return;
  }

  if (localDir != null && baseUrl != null) {
    stderr.writeln('Error: --dir and --base-url are mutually exclusive.');
    exitCode = 64;
    return;
  }

  final Map<String, String> hashes;
  if (localDir != null) {
    if (localDir.isEmpty) {
      stderr.writeln('Error: --dir must be a non-empty directory path.');
      exitCode = 64;
      return;
    }
    final result = await _computeHashesFromDirectory(localDir);
    if (result == null) {
      exitCode = 1;
      return;
    }
    hashes = result;
  } else {
    final effectiveBaseUrl = (baseUrl ?? defaultReleaseBaseUrl).replaceAll(
      RegExp(r'/+$'),
      '',
    );
    final parsed = Uri.tryParse(effectiveBaseUrl);
    if (parsed == null ||
        (parsed.scheme != 'http' && parsed.scheme != 'https') ||
        parsed.host.isEmpty ||
        parsed.hasQuery ||
        parsed.hasFragment ||
        (parsed.hasPort && (parsed.port < 1 || parsed.port > 65535))) {
      stderr.writeln(
        'Error: --base-url must be a valid http or https URL with a host '
        'and no query or fragment.',
      );
      exitCode = 64;
      return;
    }
    final result = await _computeHashesFromRemote(
      baseUrl: effectiveBaseUrl,
      releaseVersion: releaseVersion,
    );
    if (result == null) {
      exitCode = 1;
      return;
    }
    hashes = result;
  }

  if (hashes.length != allReleaseArtifacts.length) {
    stderr.writeln(
      'Error: expected ${allReleaseArtifacts.length} hashes, '
      'computed ${hashes.length}.',
    );
    exitCode = 1;
    return;
  }

  final source = _formatHashesSource(
    releaseVersion: releaseVersion,
    hashes: hashes,
  );
  await _writeAtomically(File(outputPath), source);
  stdout.writeln(
    'Wrote ${hashes.length} SHA-256 digests for $releaseVersion to '
    '$outputPath.',
  );
}

Future<Map<String, String>?> _computeHashesFromDirectory(String dirPath) async {
  final dir = Directory(dirPath);
  if (!await dir.exists()) {
    stderr.writeln('Error: directory does not exist: $dirPath');
    return null;
  }

  final missing = <String>[];
  final hashes = <String, String>{};
  for (final artifact in allReleaseArtifacts) {
    final file = File(p.join(dir.path, artifact));
    if (!await file.exists()) {
      missing.add(artifact);
      continue;
    }
    final bytes = await file.readAsBytes();
    hashes[artifact] = sha256.convert(bytes).toString();
  }

  if (missing.isNotEmpty) {
    stderr.writeln(
      'Error: missing ${missing.length} of ${allReleaseArtifacts.length} '
      'required release artifacts in $dirPath:',
    );
    for (final artifact in missing) {
      stderr.writeln('  - $artifact');
    }
    return null;
  }

  return hashes;
}

Future<Map<String, String>?> _computeHashesFromRemote({
  required String baseUrl,
  required String releaseVersion,
}) async {
  final client = HttpClient();
  client.connectionTimeout = const Duration(seconds: 15);
  final failures = <String>[];
  final hashes = <String, String>{};

  try {
    for (final artifact in allReleaseArtifacts) {
      final uri = Uri.parse('$baseUrl/$releaseVersion/$artifact');
      try {
        final request = await client
            .getUrl(uri)
            .timeout(const Duration(seconds: 60));
        request.followRedirects = true;
        request.maxRedirects = 5;
        final response = await request.close().timeout(
          const Duration(seconds: 60),
        );

        if (response.statusCode != HttpStatus.ok) {
          final status = response.statusCode;
          try {
            await response.drain<void>().timeout(const Duration(seconds: 60));
          } catch (_) {}
          failures.add('$artifact ($uri -> HTTP $status)');
          continue;
        }

        final bytes = await _readResponseBytes(
          response,
        ).timeout(const Duration(seconds: 60));
        hashes[artifact] = sha256.convert(bytes).toString();
      } on Exception catch (e) {
        failures.add('$artifact ($uri -> $e)');
      }
    }
  } finally {
    client.close(force: true);
  }

  if (failures.isNotEmpty) {
    stderr.writeln(
      'Error: failed to fetch ${failures.length} of '
      '${allReleaseArtifacts.length} required release artifacts:',
    );
    for (final failure in failures) {
      stderr.writeln('  - $failure');
    }
    return null;
  }

  return hashes;
}

Future<Uint8List> _readResponseBytes(HttpClientResponse response) async {
  final builder = BytesBuilder(copy: false);
  await for (final chunk in response) {
    builder.add(chunk);
  }
  return builder.takeBytes();
}

String _formatHashesSource({
  required String releaseVersion,
  required Map<String, String> hashes,
}) {
  final escapedVersion = releaseVersion
      .replaceAll(r'\', r'\\')
      .replaceAll("'", r"\'")
      .replaceAll(r'$', r'\$');
  final sortedKeys = hashes.keys.toList()..sort();
  final buffer = StringBuffer()
    ..writeln(
      '// THIS FILE IS GENERATED BY `dart run tool/regenerate_hashes.dart`.',
    )
    ..writeln(
      '// DO NOT EDIT BY HAND EXCEPT THROUGH THE HASH REGENERATION TOOL.',
    )
    ..writeln('//')
    ..writeln('// ignore_for_file: public_member_api_docs')
    ..writeln()
    ..writeln("const String version = '$escapedVersion';")
    ..writeln()
    ..writeln('const Map<String, String> fileHashes = <String, String>{');

  for (final key in sortedKeys) {
    final digest = hashes[key]!;
    buffer
      ..writeln("  '$key':")
      ..writeln("      '$digest',");
  }

  buffer.writeln('};');
  return buffer.toString();
}

Future<void> _writeAtomically(File target, String content) async {
  await target.parent.create(recursive: true);
  final tempFile = File(
    '${target.path}.tmp.$pid.${DateTime.now().microsecondsSinceEpoch}',
  );
  try {
    await tempFile.writeAsString(content, flush: true);
    await tempFile.rename(target.path);
  } catch (_) {
    if (await tempFile.exists()) {
      try {
        await tempFile.delete();
      } catch (_) {}
    }
    rethrow;
  }
}
