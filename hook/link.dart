import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:fftw3/src/hook_helpers/build_options.dart';
import 'package:fftw3/src/hook_helpers/precision.dart';
import 'package:fftw3/src/hook_helpers/prebuilt.dart';
import 'package:fftw3/src/hook_helpers/target.dart';
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';

/// Entrypoint invoked by the Dart native assets link hook runner.
Future<void> main(List<String> args) => runLink(args);

/// Links the static libraries from hook/build.dart into dynamic libraries
/// with only the FFTW functions that the application uses.
///
/// Leaves out the library of a precision the application doesn't use at all.
/// If linking fails, falls back to the prebuilt dynamic library of the `fetch`
/// build mode.
///
/// The optional overrides are passed on to [Fftw3PrebuiltLibraries] for the
/// fallback, like `runBuild` of hook/build.dart does.
Future<void> runLink(
  List<String> args, {
  Map<String, String>? fileHashesOverride,
  String? versionOverride,
  Duration? retryDelayOverride,
  int? maxAttemptsOverride,
}) async {
  await link(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }
    final recordedUses = input.recordedUses;
    if (recordedUses == null) {
      // For example with `flutter config --no-enable-record-use`.
      stdout.writeln('fftw3: no recorded uses, keeping all functions.');
    }

    for (final precision in Fftw3Precision.values) {
      final staticLibrary = input.assets.code
          .where(
            (asset) =>
                asset.id ==
                'package:${input.packageName}/${precision.assetName}',
          )
          .firstOrNull;
      if (staticLibrary == null) {
        // hook/build.dart bundled a dynamic library instead.
        continue;
      }

      final symbols = recordedUses == null
          ? null
          : precision.usedSymbols(recordedUses);
      if (symbols != null && symbols.isEmpty) {
        stdout.writeln(
          'fftw3: the application uses no ${precision.label} functions, so '
          'the ${precision.libraryName} library is left out.',
        );
        continue;
      }
      if (symbols != null) {
        stdout.writeln(
          'fftw3: keeping the ${symbols.length} ${precision.label} functions '
          'the application uses:\n  ${symbols.join('\n  ')}',
        );
      }

      try {
        await _link(input, output, precision, staticLibrary.file!, symbols);
      } catch (e, s) {
        // Tree-shaking only makes the library smaller, so a missing or broken
        // C toolchain should not fail the build if there is an equivalent
        // prebuilt library. This also catches errors, as native_toolchain_c
        // throws a `ToolError`, which extends `Error`, if it finds no
        // toolchain.
        stdout.writeln(
          'fftw3: linking ${precision.libraryName} failed: $e\n$s',
        );
        final fellBack = await _fallBackToPrebuiltLibrary(
          input,
          output,
          precision,
          e,
          fileHashesOverride: fileHashesOverride,
          versionOverride: versionOverride,
          retryDelayOverride: retryDelayOverride,
          maxAttemptsOverride: maxAttemptsOverride,
        );
        if (!fellBack) rethrow;
      }
    }
  });
}

/// Links [staticLibrary] into the dynamic library of [precision], exporting
/// [symbols], or all bound functions if [symbols] is null.
Future<void> _link(
  LinkInput input,
  LinkOutputBuilder output,
  Fftw3Precision precision,
  Uri staticLibrary,
  List<String>? symbols,
) async {
  final targetOS = input.config.code.targetOS;
  await CLinker.library(
    name: precision.libraryName,
    packageName: input.packageName,
    assetName: precision.assetName,
    sources: [staticLibrary.toFilePath()],
    frameworks: const [],
    libraries: switch (targetOS) {
      // The threads API is combined into the static libraries.
      OS.linux => const ['m', 'pthread'],
      // Bionic has the threads in libc.
      OS.android => const ['m'],
      _ => const [],
    },
    linkerOptions: targetOS == OS.windows
        ? await _windowsLinkerOptions(input, precision, symbols)
        : LinkerOptions.treeshake(
            // Drops the symbol table, which lists every internal FFTW
            // function, like the prebuilt dynamic libraries are stripped.
            // GNU ld only applies the last of `--strip-all` and
            // `--strip-debug`, so the latter is turned off.
            flags: switch (targetOS) {
              OS.macOS || OS.iOS => const ['-x'],
              _ => const ['--strip-all'],
            },
            stripDebug: targetOS == OS.macOS || targetOS == OS.iOS,
            symbolsToKeep: symbols,
          ),
    linkModePreference: LinkModePreference.dynamic,
  ).run(
    input: input,
    output: output,
    logger: Logger('')
      ..level = Level.ALL
      ..onRecord.listen((record) => stdout.writeln(record.message)),
  );
}

/// The options for linking a DLL exporting [symbols], or all bound functions
/// of [precision] if [symbols] is null.
///
/// The static libraries are not compiled with `__declspec(dllexport)`, so a
/// module-definition file determines what the DLL exports, like the
/// `_windowsLinkerOptions` of package:boring's link hook. This is also needed
/// to keep all functions: `LinkerOptions.treeshake` without symbols links the
/// whole archive, but the DLL would not export anything.
Future<LinkerOptions> _windowsLinkerOptions(
  LinkInput input,
  Fftw3Precision precision,
  List<String>? symbols,
) async {
  final exports = symbols ?? precision.allSymbols;
  final moduleDefinition = input.outputDirectory.resolve(
    '${precision.libraryName}.def',
  );
  await File.fromUri(moduleDefinition).writeAsString(
    ['EXPORTS', for (final symbol in exports) '    $symbol', ''].join('\n'),
  );
  return LinkerOptions.manual(
    linkerScript: moduleDefinition,
    symbolsToKeep: exports,
  );
}

/// Bundles the prebuilt, not tree-shaken, dynamic library of [precision]
/// after linking the static library failed with [linkError].
///
/// Returns `false` if there is no equivalent prebuilt library to fall back
/// to.
Future<bool> _fallBackToPrebuiltLibrary(
  LinkInput input,
  LinkOutputBuilder output,
  Fftw3Precision precision,
  Object linkError, {
  Map<String, String>? fileHashesOverride,
  String? versionOverride,
  Duration? retryDelayOverride,
  int? maxAttemptsOverride,
}) async {
  final code = input.config.code;
  final options = Fftw3BuildOptions.fromDefines(input.userDefines);
  final target = Fftw3Target.tryFromCodeConfig(code);
  if (options.buildMode != Fftw3BuildMode.fetch || target == null) {
    // hook/build.dart only sends static libraries in the `fetch` build mode,
    // so this is not expected.
    stderr.writeln(
      'package:fftw3 could not link the ${precision.libraryName} library for '
      '${code.targetOS}-${code.targetArchitecture}. Install a C toolchain '
      '(compiler and linker) for the target.',
    );
    return false;
  }
  final prebuilt = Fftw3PrebuiltLibraries(
    input: input,
    options: options,
    target: target,
    fileHashesOverride: fileHashesOverride,
    versionOverride: versionOverride,
    retryDelayOverride: retryDelayOverride,
    maxAttemptsOverride: maxAttemptsOverride,
  );
  final library = await prebuilt.fetch(precision, static: false);
  final reason = switch (linkError) {
    // native_toolchain_c puts the whole linker command, which has an argument
    // for each used symbol, into the message.
    ProcessException(:final executable) =>
      'ProcessException: $executable failed',
    // The first line only, to keep the warning to one paragraph.
    _ => linkError.toString().split('\n').first,
  };
  stderr.writeln(
    'Warning: package:fftw3 could not tree-shake its ${precision.libraryName} '
    'library for ${target.key}, so it bundles the prebuilt dynamic library '
    'of release ${prebuilt.releaseVersion} instead, which is not tree-shaken '
    'and therefore larger. To enable tree-shaking, install a C toolchain '
    '(compiler and linker) for ${target.key}. Linking failed with: $reason',
  );
  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: precision.assetName,
      linkMode: DynamicLoadingBundled(),
      file: library,
    ),
  );
  return true;
}
