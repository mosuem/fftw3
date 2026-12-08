// Tests the routing of hook/build.dart when linking is enabled, the symbol
// selection, and hook/link.dart, which links small fake static libraries with
// the C toolchain of the host.
@TestOn('linux || mac-os')
library;

import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:crypto/crypto.dart';
import 'package:fftw3/src/hook_helpers/precision.dart';
import 'package:fftw3/src/hook_helpers/target.dart';
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;
import 'package:record_use/record_use.dart' as record_use;
import 'package:test/test.dart';

import '../hook/build.dart' as build_hook;
import '../hook/link.dart' as link_hook;

const _loadingUnit = record_use.LoadingUnit('1');

PackageUserDefines _userDefines(Map<String, Object?> defines) =>
    PackageUserDefines(
      workspacePubspec: PackageUserDefinesSource(
        defines: defines,
        basePath: Directory.current.uri,
      ),
    );

/// Recorded calls of the functions or address getters [names] of
/// [precision].
Map<record_use.DefinitionWithStaticCalls, List<record_use.CallReference>>
_calls(
  Fftw3Precision precision,
  List<String> names, {
  List<String> addressGetters = const [],
}) {
  final library = precision.bindingsLibrary;
  final addresses = record_use.ExtensionType(
    precision == Fftw3Precision.f64
        ? 'FftwSymbolAddresses'
        : 'FftwfSymbolAddresses',
    library,
  );
  return {
    for (final name in names)
      record_use.Method(name, library): [
        const record_use.CallTearoff(loadingUnit: _loadingUnit),
      ],
    for (final name in addressGetters)
      record_use.Getter(name, addresses, isInstanceMember: true): [
        const record_use.CallTearoff(loadingUnit: _loadingUnit),
      ],
  };
}

record_use.Recordings _recordings(
  Map<record_use.DefinitionWithStaticCalls, List<record_use.CallReference>>
  calls,
) => record_use.Recordings(calls: calls, instances: const {});

/// Serves [payloads] by artifact name under `/<version>/`, and records the
/// requested paths in [requested].
Future<String> _serve(
  String version,
  Map<String, List<int>> payloads,
  List<String> requested,
) async {
  final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
  addTearDown(() => server.close(force: true));
  server.listen((request) async {
    requested.add(request.uri.path);
    final prefix = '/$version/';
    final body = request.uri.path.startsWith(prefix)
        ? payloads[request.uri.path.substring(prefix.length)]
        : null;
    if (body == null) {
      request.response.statusCode = HttpStatus.notFound;
    } else {
      request.response.add(body);
    }
    await request.response.close();
  });
  return 'http://127.0.0.1:${server.port}';
}

/// Runs [mainMethod] of hook/link.dart with a link input for the host, like
/// `testCodeBuildHook` does for hook/build.dart.
Future<void> _testLinkHook({
  required FutureOr<void> Function(List<String> arguments) mainMethod,
  required List<CodeAsset> assets,
  required record_use.Recordings? recordedUses,
  required FutureOr<void> Function(LinkInput input, LinkOutput output) check,
  PackageUserDefines? userDefines,
  CCompilerConfig? cCompiler,
}) async {
  final tempDir = await Directory.systemTemp.createTemp('fftw3_link_test_');
  addTearDown(() => tempDir.delete(recursive: true));
  final tempUri = Directory(
    await tempDir.resolveSymbolicLinks(),
  ).uri.normalizePath();
  final outputDirectoryShared = tempUri.resolve('output_shared/');
  await Directory.fromUri(outputDirectoryShared).create();

  Uri? recordedUsesFile;
  if (recordedUses != null) {
    recordedUsesFile = tempUri.resolve('recorded_uses.json');
    await File.fromUri(
      recordedUsesFile,
    ).writeAsString(jsonEncode(recordedUses.toJson()));
  }

  final extension = CodeAssetExtension(
    linkModePreference: LinkModePreference.dynamic,
    targetArchitecture: Architecture.current,
    targetOS: OS.current,
    cCompiler: cCompiler,
    macOS: OS.current == OS.macOS
        ? MacOSCodeConfig(deploymentVersion: AppleVersion(13))
        : null,
  )..setupLogger(Logger.detached('testLinkHook'));
  final builder = LinkInputBuilder()
    ..setupShared(
      packageRoot: Directory.current.uri,
      packageName: 'fftw3',
      outputFile: tempUri.resolve('output.json'),
      outputDirectoryShared: outputDirectoryShared,
      userDefines: userDefines,
    )
    ..setupLink(
      assets: [for (final asset in assets) asset.encode()],
      assetsFromLinking: const [],
      recordedUsesFile: recordedUsesFile,
    )
    ..addExtension(extension);
  final input = builder.build();
  final inputErrors = [
    ...await ProtocolBase.validateLinkInput(input),
    ...await extension.validateLinkInput(input),
  ];
  expect(inputErrors, isEmpty);

  final inputFile = File.fromUri(tempUri.resolve('input.json'));
  await inputFile.writeAsString(jsonEncode(input.json));
  await mainMethod(['--config=${inputFile.path}']);

  final output = LinkOutput(
    jsonDecode(await File.fromUri(input.outputFile).readAsString())
        as Map<String, Object?>,
  );
  final outputErrors = [
    ...await ProtocolBase.validateLinkOutput(input, output),
    ...await extension.validateLinkOutput(input, output),
  ];
  expect(outputErrors, isEmpty);
  await check(input, output);
}

/// Whether the host has a C compiler and archiver to build fake static
/// libraries with.
final bool _hasCToolchain = () {
  try {
    return Process.runSync('cc', ['--version']).exitCode == 0 &&
        Process.runSync('which', ['ar']).exitCode == 0;
  } on ProcessException {
    return false;
  }
}();

/// Builds a static library defining a stub for every bound function of
/// [precision], each in its own section so that the linker can drop it.
Future<CodeAsset> _fakeStaticLibrary(
  Directory dir,
  Fftw3Precision precision,
) async {
  final source = File(p.join(dir.path, '${precision.libraryName}.c'));
  await source.writeAsString(
    [
      for (final (i, symbol) in precision.allSymbols.indexed)
        'int $symbol(void) { return $i; }',
      '',
    ].join('\n'),
  );
  final object = p.join(dir.path, '${precision.libraryName}.o');
  final library = p.join(
    dir.path,
    OS.current.staticlibFileName(precision.libraryName),
  );
  for (final (executable, arguments) in [
    ('cc', ['-c', '-fPIC', '-ffunction-sections', source.path, '-o', object]),
    ('ar', ['rcs', library, object]),
  ]) {
    final result = await Process.run(executable, arguments);
    expect(result.exitCode, 0, reason: '${result.stdout}\n${result.stderr}');
  }
  return CodeAsset(
    package: 'fftw3',
    name: precision.assetName,
    linkMode: StaticLinking(),
    file: File(library).uri,
  );
}

/// A C compiler which always fails, as a stand-in for a missing or broken
/// toolchain.
Future<Uri> _brokenToolchain() async {
  final dir = await Directory.systemTemp.createTemp('fftw3_broken_cc_');
  addTearDown(() => dir.delete(recursive: true));
  final script = File(p.join(dir.path, 'cc'));
  await script.writeAsString(
    '#!/bin/sh\necho "broken toolchain" >&2\nexit 1\n',
  );
  final chmod = await Process.run('chmod', ['+x', script.path]);
  expect(chmod.exitCode, 0);
  return script.uri;
}

void main() {
  group('Fftw3Precision.usedSymbols', () {
    test('maps the recorded functions and address getters to symbols', () {
      final recordings = _recordings({
        ..._calls(
          Fftw3Precision.f64,
          ['fftw_plan_dft_r2c_1d', 'fftw_execute_dft_r2c', 'fftw_free'],
          addressGetters: ['fftw_free', 'fftw_destroy_plan'],
        ),
        ..._calls(Fftw3Precision.f32, ['fftwf_execute']),
        // Uses of other libraries are ignored.
        record_use.Method(
          'fftw_plan_dft_1d',
          const record_use.Library('package:other/other.dart'),
        ): [
          const record_use.CallTearoff(loadingUnit: _loadingUnit),
        ],
      });
      expect(
        Fftw3Precision.f64.usedSymbols(recordings),
        equals([
          'fftw_destroy_plan',
          'fftw_execute_dft_r2c',
          'fftw_free',
          'fftw_plan_dft_r2c_1d',
        ]),
      );
      expect(
        Fftw3Precision.f32.usedSymbols(recordings),
        equals(['fftwf_execute']),
      );
    });

    test('is empty for a precision without recorded uses', () {
      final recordings = _recordings(
        _calls(Fftw3Precision.f64, ['fftw_plan_dft_1d']),
      );
      expect(Fftw3Precision.f32.usedSymbols(recordings), isEmpty);
    });

    test('maps every bound function of both precisions', () {
      expect(Fftw3Precision.f64.allSymbols, hasLength(49));
      expect(Fftw3Precision.f32.allSymbols, hasLength(49));
      expect(
        Fftw3Precision.f64.allSymbols,
        everyElement(allOf(startsWith('fftw_'), isNot(startsWith('fftwf_')))),
      );
      expect(Fftw3Precision.f32.allSymbols, everyElement(startsWith('fftwf_')));
      expect(
        Fftw3Precision.f64.allSymbols,
        containsAll(['fftw_make_planner_thread_safe', 'fftw_free']),
      );
    });
  });

  group('hook/build.dart with linking enabled', () {
    const testVersion = 'v0.1.0-static';
    final target = supportedFftw3Targets.firstWhere(
      (t) => t.key == 'linux-x64',
    );
    final payloads = <String, List<int>>{
      for (final artifact in [
        target.doubleArtifactName,
        target.floatArtifactName,
        target.doubleStaticArtifactName,
        target.floatStaticArtifactName,
      ])
        artifact: utf8.encode('synthetic-$artifact'),
    };
    final digests = {
      for (final MapEntry(:key, :value) in payloads.entries)
        key: sha256.convert(value).toString(),
    };

    test('routes the verified static libraries to the link hook', () async {
      final requested = <String>[];
      final baseUrl = await _serve(testVersion, payloads, requested);
      await testCodeBuildHook(
        mainMethod: (args) => build_hook.runBuild(
          args,
          fileHashesOverride: digests,
          versionOverride: testVersion,
        ),
        linkingEnabled: true,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines({'releaseBaseUrl': baseUrl}),
        check: (input, output) {
          expect(
            requested,
            equals([
              '/$testVersion/${target.doubleStaticArtifactName}',
              '/$testVersion/${target.floatStaticArtifactName}',
            ]),
          );
          expect(output.assets.code, isEmpty);
          final forLinking = [
            for (final asset in output.assets.encodedAssetsForLinking['fftw3']!)
              CodeAsset.fromEncoded(asset),
          ];
          expect(forLinking.map((a) => a.id), [
            'package:fftw3/$doubleAssetName',
            'package:fftw3/$floatAssetName',
          ]);
          for (final (asset, artifact, canonical) in [
            (forLinking[0], target.doubleStaticArtifactName, 'libfftw3.a'),
            (forLinking[1], target.floatStaticArtifactName, 'libfftw3f.a'),
          ]) {
            expect(asset.linkMode, StaticLinking());
            final file = File.fromUri(asset.file!);
            expect(p.basename(file.path), canonical);
            expect(file.readAsBytesSync(), payloads[artifact]);
          }
        },
      );
    });

    test(
      'bundles the dynamic libraries if the release has no static ones',
      () async {
        final requested = <String>[];
        final baseUrl = await _serve(testVersion, payloads, requested);
        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runBuild(
            args,
            fileHashesOverride: {
              for (final MapEntry(:key, :value) in digests.entries)
                if (dynamicReleaseArtifacts.contains(key)) key: value,
            },
            versionOverride: testVersion,
          ),
          linkingEnabled: true,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines({'releaseBaseUrl': baseUrl}),
          check: (input, output) {
            expect(
              requested,
              equals([
                '/$testVersion/${target.doubleArtifactName}',
                '/$testVersion/${target.floatArtifactName}',
              ]),
            );
            expect(output.assets.encodedAssetsForLinking, isEmpty);
            expect(output.assets.code, hasLength(2));
            for (final asset in output.assets.code) {
              expect(asset.linkMode, DynamicLoadingBundled());
            }
          },
        );
      },
    );

    test('bundles the dynamic libraries when linking is disabled', () async {
      final requested = <String>[];
      final baseUrl = await _serve(testVersion, payloads, requested);
      await testCodeBuildHook(
        mainMethod: (args) => build_hook.runBuild(
          args,
          fileHashesOverride: digests,
          versionOverride: testVersion,
        ),
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines({'releaseBaseUrl': baseUrl}),
        check: (input, output) {
          expect(
            requested,
            equals([
              '/$testVersion/${target.doubleArtifactName}',
              '/$testVersion/${target.floatArtifactName}',
            ]),
          );
          expect(output.assets.encodedAssetsForLinking, isEmpty);
          expect(output.assets.code, hasLength(2));
        },
      );
    });

    test('bundles system libraries without tree-shaking', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        linkingEnabled: true,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines({'buildMode': 'system'}),
        check: (input, output) {
          expect(output.assets.encodedAssetsForLinking, isEmpty);
          expect(output.assets.code, hasLength(2));
          for (final asset in output.assets.code) {
            expect(asset.linkMode, isA<DynamicLoadingSystem>());
          }
        },
      );
    });

    test('bundles local libraries without tree-shaking', () async {
      final dir = await Directory.systemTemp.createTemp('fftw3_local_');
      addTearDown(() => dir.delete(recursive: true));
      File(p.join(dir.path, 'libfftw3.so')).writeAsStringSync('double');
      File(p.join(dir.path, 'libfftw3f.so')).writeAsStringSync('float');
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        linkingEnabled: true,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines({
          'buildMode': 'local',
          'localPath': dir.path,
        }),
        check: (input, output) {
          expect(output.assets.encodedAssetsForLinking, isEmpty);
          expect(output.assets.code, hasLength(2));
          for (final asset in output.assets.code) {
            expect(asset.linkMode, DynamicLoadingBundled());
          }
        },
      );
    });
  });

  group('hook/link.dart', () {
    late Directory libraries;
    late CodeAsset doubleStatic;
    late CodeAsset floatStatic;

    setUpAll(() async {
      if (!_hasCToolchain) return;
      libraries = await Directory.systemTemp.createTemp('fftw3_static_');
      doubleStatic = await _fakeStaticLibrary(
        await Directory(p.join(libraries.path, 'f64')).create(),
        Fftw3Precision.f64,
      );
      floatStatic = await _fakeStaticLibrary(
        await Directory(p.join(libraries.path, 'f32')).create(),
        Fftw3Precision.f32,
      );
    });

    tearDownAll(() async {
      if (_hasCToolchain) await libraries.delete(recursive: true);
    });

    final skip = _hasCToolchain ? false : 'needs a C compiler and archiver';

    test(
      'links only the used functions and leaves out an unused precision',
      () async {
        const used = [
          'fftw_destroy_plan',
          'fftw_execute_dft_r2c',
          'fftw_free',
          'fftw_plan_dft_r2c_1d',
        ];
        await _testLinkHook(
          mainMethod: link_hook.main,
          assets: [doubleStatic, floatStatic],
          recordedUses: _recordings(
            _calls(
              Fftw3Precision.f64,
              ['fftw_plan_dft_r2c_1d', 'fftw_execute_dft_r2c'],
              addressGetters: ['fftw_free', 'fftw_destroy_plan'],
            ),
          ),
          check: (input, output) {
            final assets = output.assets.code;
            expect(assets.map((a) => a.id), ['package:fftw3/$doubleAssetName']);
            final asset = assets.single;
            expect(asset.linkMode, DynamicLoadingBundled());
            final library = DynamicLibrary.open(File.fromUri(asset.file!).path);
            addTearDown(library.close);
            for (final symbol in Fftw3Precision.f64.allSymbols) {
              expect(
                library.providesSymbol(symbol),
                used.contains(symbol),
                reason: symbol,
              );
            }
          },
        );
      },
      skip: skip,
    );

    test(
      'keeps all functions of both precisions without recorded uses',
      () async {
        await _testLinkHook(
          mainMethod: link_hook.main,
          assets: [doubleStatic, floatStatic],
          recordedUses: null,
          check: (input, output) {
            final assets = output.assets.code;
            expect(assets.map((a) => a.id), [
              'package:fftw3/$doubleAssetName',
              'package:fftw3/$floatAssetName',
            ]);
            for (final (asset, precision) in [
              (assets[0], Fftw3Precision.f64),
              (assets[1], Fftw3Precision.f32),
            ]) {
              final library = DynamicLibrary.open(
                File.fromUri(asset.file!).path,
              );
              addTearDown(library.close);
              for (final symbol in precision.allSymbols) {
                expect(library.providesSymbol(symbol), isTrue, reason: symbol);
              }
            }
          },
        );
      },
      skip: skip,
    );

    test('does nothing for dynamic libraries from hook/build.dart', () async {
      await _testLinkHook(
        mainMethod: link_hook.main,
        assets: const [],
        recordedUses: _recordings(
          _calls(Fftw3Precision.f64, ['fftw_plan_dft_1d']),
        ),
        check: (input, output) {
          expect(output.assets.code, isEmpty);
        },
      );
    });

    test(
      'falls back to the prebuilt dynamic library if linking fails',
      () async {
        final target = supportedFftw3Targets
            .where(
              (t) =>
                  t.os == OS.current &&
                  t.architecture == Architecture.current &&
                  t.iosSdk == null,
            )
            .firstOrNull;
        if (target == null) {
          markTestSkipped('No prebuilt libraries for the host.');
          return;
        }
        const testVersion = 'v0.1.0-fallback';
        final payload = utf8.encode('synthetic-${target.doubleArtifactName}');
        final requested = <String>[];
        final baseUrl = await _serve(testVersion, {
          target.doubleArtifactName: payload,
        }, requested);
        final broken = await _brokenToolchain();
        await _testLinkHook(
          mainMethod: (args) => link_hook.runLink(
            args,
            fileHashesOverride: {
              target.doubleArtifactName: sha256.convert(payload).toString(),
            },
            versionOverride: testVersion,
          ),
          assets: [doubleStatic, floatStatic],
          recordedUses: _recordings(
            _calls(Fftw3Precision.f64, ['fftw_plan_dft_1d']),
          ),
          userDefines: _userDefines({'releaseBaseUrl': baseUrl}),
          cCompiler: CCompilerConfig(
            compiler: broken,
            linker: broken,
            archiver: broken,
          ),
          check: (input, output) {
            expect(requested, ['/$testVersion/${target.doubleArtifactName}']);
            final asset = output.assets.code.single;
            expect(asset.id, 'package:fftw3/$doubleAssetName');
            expect(asset.linkMode, DynamicLoadingBundled());
            expect(File.fromUri(asset.file!).readAsBytesSync(), payload);
          },
        );
      },
      skip: skip,
    );

    test('rethrows link errors outside the fetch build mode', () async {
      final broken = await _brokenToolchain();
      await expectLater(
        _testLinkHook(
          mainMethod: link_hook.main,
          assets: [doubleStatic],
          recordedUses: _recordings(
            _calls(Fftw3Precision.f64, ['fftw_plan_dft_1d']),
          ),
          userDefines: _userDefines({'buildMode': 'system'}),
          cCompiler: CCompilerConfig(
            compiler: broken,
            linker: broken,
            archiver: broken,
          ),
          check: (_, _) {},
        ),
        throwsA(isNot(isA<TestFailure>())),
      );
    }, skip: skip);
  });
}
