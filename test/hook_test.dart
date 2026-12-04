import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:crypto/crypto.dart';
import 'package:fftw3/src/hook_helpers/build_options.dart';
import 'package:fftw3/src/hook_helpers/fetcher.dart';
import 'package:fftw3/src/hook_helpers/hashes.dart';
import 'package:fftw3/src/hook_helpers/target.dart';
import 'package:hooks/hooks.dart';
import 'package:path/path.dart' as p;
import 'package:test/test.dart';

import '../hook/build.dart' as build_hook;

PackageUserDefines _userDefines(Map<String, Object?> defines, {Uri? basePath}) {
  return PackageUserDefines(
    workspacePubspec: PackageUserDefinesSource(
      defines: defines,
      basePath: basePath ?? Directory.current.uri,
    ),
  );
}

CodeAsset _findAsset(BuildOutput output, String name) {
  return output.assets.code.singleWhere(
    (asset) => asset.id == 'package:fftw3/$name',
  );
}

String _extractConfigPath(List<String> args) {
  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg.startsWith('--config=')) {
      return arg.substring('--config='.length);
    }
    if (arg == '--config' && i + 1 < args.length) {
      return args[i + 1];
    }
  }
  throw StateError('Could not locate --config argument in $args');
}

void main() {
  group('Target matrix & manifest integrity', () {
    test('defines exact 11 targets and 44 sorted release artifacts', () {
      expect(supportedFftw3Targets, hasLength(11));
      expect(dynamicReleaseArtifacts, hasLength(22));
      expect(staticReleaseArtifacts, hasLength(22));
      expect(allReleaseArtifacts, hasLength(44));
      expect(
        allReleaseArtifacts.toSet(),
        equals({...dynamicReleaseArtifacts, ...staticReleaseArtifacts}),
      );
      expect(
        supportedFftw3Targets.map((t) => t.key).toList(),
        equals(<String>[
          'linux-x64',
          'linux-arm64',
          'macos-arm64',
          'macos-x64',
          'windows-x64',
          'windows-arm64',
          'android-arm64',
          'android-x64',
          'ios-arm64',
          'ios-arm64-sim',
          'ios-x64-sim',
        ]),
      );

      final sortedCopy = List<String>.of(allReleaseArtifacts)..sort();
      expect(allReleaseArtifacts, equals(sortedCopy));

      // The static libraries are named like the shared ones, with the static
      // library extension of the target.
      for (final target in supportedFftw3Targets) {
        final (staticExtension, dynamicExtension) = switch (target.os) {
          OS.windows => ('.lib', '.dll'),
          OS.macOS || OS.iOS => ('.a', '.dylib'),
          _ => ('.a', '.so'),
        };
        expect(
          target.doubleStaticArtifactName,
          target.doubleArtifactName.replaceAll(
            RegExp('${RegExp.escape(dynamicExtension)}\$'),
            staticExtension,
          ),
        );
        expect(
          target.floatStaticArtifactName,
          target.floatArtifactName.replaceAll(
            RegExp('${RegExp.escape(dynamicExtension)}\$'),
            staticExtension,
          ),
        );
      }

      final fetcher = Fftw3Fetcher();
      for (final target in supportedFftw3Targets) {
        expect(
          fetcher.artifactUri(target.doubleArtifactName).toString(),
          'https://github.com/mosuem/fftw3/releases/download/'
          '$version/${target.doubleArtifactName}',
        );
        expect(
          fetcher.artifactUri(target.floatArtifactName).toString(),
          'https://github.com/mosuem/fftw3/releases/download/'
          '$version/${target.floatArtifactName}',
        );
      }
    });

    test('hashes.dart matches version and the release artifacts', () {
      // Either a manual `v*` release or one published by artifacts-build.yml
      // on main (`binaries-<fftw version>-<date>-<commit>`).
      expect(Fftw3BuildOptions.validateReleaseVersion(version), version);
      expect(
        version,
        matches(
          RegExp(
            r'^(v\d+\.\d+\.\d+|binaries-\d+\.\d+\.\d+-\d{8}-[0-9a-f]{12})$',
          ),
        ),
      );
      // Releases from before the link hook only have the shared libraries.
      expect(
        fileHashes.keys.toList(),
        anyOf(equals(allReleaseArtifacts), equals(dynamicReleaseArtifacts)),
      );

      final hex64 = RegExp(r'^[0-9a-f]{64}$');
      for (final entry in fileHashes.entries) {
        expect(
          hex64.hasMatch(entry.value),
          isTrue,
          reason: 'Invalid SHA-256 digest for ${entry.key}: ${entry.value}',
        );
      }
    });

    test('rejects unsupported OS/architecture/iOS SDK combinations', () async {
      final unsupportedCases =
          <({OS os, Architecture arch, IOSSdk iosSdk, String label})>[
            (
              os: OS.linux,
              arch: Architecture.arm,
              iosSdk: IOSSdk.iPhoneOS,
              label: 'linux-arm',
            ),
            (
              os: OS.linux,
              arch: Architecture.ia32,
              iosSdk: IOSSdk.iPhoneOS,
              label: 'linux-ia32',
            ),
            (
              os: OS.windows,
              arch: Architecture.ia32,
              iosSdk: IOSSdk.iPhoneOS,
              label: 'windows-ia32',
            ),
            (
              os: OS.android,
              arch: Architecture.arm,
              iosSdk: IOSSdk.iPhoneOS,
              label: 'android-arm',
            ),
            (
              os: OS.iOS,
              arch: Architecture.x64,
              iosSdk: IOSSdk.iPhoneOS,
              label: 'ios-x64-device',
            ),
            (
              os: OS.fuchsia,
              arch: Architecture.x64,
              iosSdk: IOSSdk.iPhoneOS,
              label: 'fuchsia-x64',
            ),
          ];

      for (final c in unsupportedCases) {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: c.os,
            targetArchitecture: c.arch,
            targetIOSSdk: c.iosSdk,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'fetch'}),
            check: (_, _) {},
          ),
          throwsA(isA<UnsupportedError>()),
          reason: 'Expected UnsupportedError for ${c.label}',
        );
      }
    });
  });

  group('Hook guards and option validation', () {
    test('returns 0 assets cleanly when buildCodeAssets is false', () async {
      await testBuildHook(
        mainMethod: build_hook.main,
        extensions: const <ProtocolExtension>[],
        check: (_, output) {
          expect(output.assets.code, isEmpty);
        },
      );
    });

    test('rejects LinkModePreference.static and allows preferStatic', () async {
      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          linkModePreference: LinkModePreference.static,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (_, _) {},
        ),
        throwsA(isA<UnsupportedError>()),
      );

      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        linkModePreference: LinkModePreference.preferStatic,
        userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
        check: (_, output) {
          expect(output.assets.code, hasLength(2));
        },
      );
    });

    test('rejects invalid buildMode values with ArgumentError', () async {
      for (final badMode in <Object?>['bogus', '', 123, true]) {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': badMode}),
            check: (_, _) {},
          ),
          throwsA(isA<ArgumentError>()),
          reason: 'Expected ArgumentError for buildMode=$badMode',
        );
      }
    });

    test('validates releaseBaseUrl and strips trailing slashes', () async {
      for (final badUrl in <Object?>[
        42,
        '',
        '   ',
        'ftp://example.com/releases',
        'not-a-uri',
        'https://',
      ]) {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'system',
              'releaseBaseUrl': badUrl,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<ArgumentError>()),
          reason: 'Expected ArgumentError for releaseBaseUrl=$badUrl',
        );
      }

      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'system',
          'releaseBaseUrl': 'https://example.com/releases///',
        }),
        check: (input, _) {
          final parsed = Fftw3BuildOptions.fromDefines(input.userDefines);
          expect(parsed.releaseBaseUrl, 'https://example.com/releases');
        },
      );
    });

    test('rejects invalid doubleLibrary and floatLibrary overrides', () async {
      for (final key in <String>['doubleLibrary', 'floatLibrary']) {
        for (final badVal in <Object?>[
          123,
          '',
          '   ',
          'https://example.com/libfftw3.so',
          'file://',
          'file:///',
          '/usr/lib/',
        ]) {
          await expectLater(
            () => testCodeBuildHook(
              mainMethod: build_hook.main,
              targetOS: OS.linux,
              targetArchitecture: Architecture.x64,
              userDefines: _userDefines(<String, Object?>{
                'buildMode': 'system',
                key: badVal,
              }),
              check: (_, _) {},
            ),
            throwsA(isA<ArgumentError>()),
            reason: 'Expected ArgumentError for $key=$badVal',
          );
        }
      }
    });
  });

  group('buildMode: system', () {
    test(
      'emits OS defaults with DynamicLoadingSystem and file == null',
      () async {
        final expectations =
            <({OS os, Architecture arch, String doubleName, String floatName})>[
              (
                os: OS.linux,
                arch: Architecture.x64,
                doubleName: 'libfftw3_threads.so.3',
                floatName: 'libfftw3f_threads.so.3',
              ),
              (
                os: OS.macOS,
                arch: Architecture.arm64,
                doubleName: 'libfftw3.dylib',
                floatName: 'libfftw3f.dylib',
              ),
              (
                os: OS.windows,
                arch: Architecture.x64,
                doubleName: 'fftw3.dll',
                floatName: 'fftw3f.dll',
              ),
              (
                os: OS.android,
                arch: Architecture.arm64,
                doubleName: 'libfftw3.so',
                floatName: 'libfftw3f.so',
              ),
              (
                os: OS.iOS,
                arch: Architecture.arm64,
                doubleName: 'libfftw3.dylib',
                floatName: 'libfftw3f.dylib',
              ),
            ];

        for (final e in expectations) {
          await testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: e.os,
            targetArchitecture: e.arch,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
            check: (input, output) {
              expect(output.assets.code, hasLength(2));

              final doubleAsset = _findAsset(output, doubleAssetName);
              expect(doubleAsset.file, isNull);
              expect(
                doubleAsset.linkMode,
                equals(DynamicLoadingSystem(Uri.file(e.doubleName))),
              );

              final floatAsset = _findAsset(output, floatAssetName);
              expect(floatAsset.file, isNull);
              expect(
                floatAsset.linkMode,
                equals(DynamicLoadingSystem(Uri.file(e.floatName))),
              );

              expect(
                output.dependencies,
                contains(input.packageRoot.resolve('pubspec.yaml')),
              );
            },
          );
        }
      },
    );

    test('supports custom doubleLibrary and floatLibrary overrides', () async {
      final overridePairs =
          <
            ({
              String doubleSpec,
              Uri expectedDouble,
              String floatSpec,
              Uri expectedFloat,
            })
          >[
            (
              doubleSpec: 'libcustom_fftw3.so.9',
              expectedDouble: Uri.file('libcustom_fftw3.so.9'),
              floatSpec: 'libcustom_fftw3f.so.9',
              expectedFloat: Uri.file('libcustom_fftw3f.so.9'),
            ),
            (
              doubleSpec: '/opt/fftw3/lib/libfftw3.so',
              expectedDouble: Uri.file('/opt/fftw3/lib/libfftw3.so'),
              floatSpec: '/opt/fftw3/lib/libfftw3f.so',
              expectedFloat: Uri.file('/opt/fftw3/lib/libfftw3f.so'),
            ),
            (
              doubleSpec: 'file:///opt/fftw3/lib/libfftw3_threads.so.3',
              expectedDouble: Uri.parse(
                'file:///opt/fftw3/lib/libfftw3_threads.so.3',
              ),
              floatSpec: 'file:///opt/fftw3/lib/libfftw3f_threads.so.3',
              expectedFloat: Uri.parse(
                'file:///opt/fftw3/lib/libfftw3f_threads.so.3',
              ),
            ),
          ];

      for (final pair in overridePairs) {
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'system',
            'doubleLibrary': pair.doubleSpec,
            'floatLibrary': pair.floatSpec,
          }),
          check: (_, output) {
            final doubleAsset = _findAsset(output, doubleAssetName);
            final floatAsset = _findAsset(output, floatAssetName);
            expect(doubleAsset.file, isNull);
            expect(floatAsset.file, isNull);
            expect(
              doubleAsset.linkMode,
              equals(DynamicLoadingSystem(pair.expectedDouble)),
            );
            expect(
              floatAsset.linkMode,
              equals(DynamicLoadingSystem(pair.expectedFloat)),
            );
          },
        );
      }
    });

    test(
      'OS.fuchsia fails without overrides and succeeds with overrides',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.fuchsia,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
            check: (_, _) {},
          ),
          throwsA(isA<UnsupportedError>()),
        );

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.fuchsia,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'system',
            'doubleLibrary': 'libfftw3.so',
            'floatLibrary': 'libfftw3f.so',
          }),
          check: (_, output) {
            expect(output.assets.code, hasLength(2));
          },
        );
      },
    );
  });

  group('buildMode: local', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('fftw3_local_hook_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test(
      'bundles explicit absolute localDoublePath and localFloatPath',
      () async {
        final doubleSrc = File(p.join(tempDir.path, 'custom_double.bin'));
        final floatSrc = File(p.join(tempDir.path, 'custom_float.bin'));
        final doubleBytes = utf8.encode('local-abs-double-payload');
        final floatBytes = utf8.encode('local-abs-float-payload');
        await doubleSrc.writeAsBytes(doubleBytes);
        await floatSrc.writeAsBytes(floatBytes);

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localDoublePath': doubleSrc.path,
            'localFloatPath': floatSrc.path,
          }),
          check: (input, output) {
            expect(output.assets.code, hasLength(2));
            final doubleAsset = _findAsset(output, doubleAssetName);
            final floatAsset = _findAsset(output, floatAssetName);

            expect(doubleAsset.linkMode, equals(DynamicLoadingBundled()));
            expect(floatAsset.linkMode, equals(DynamicLoadingBundled()));
            expect(p.basename(doubleAsset.file!.toFilePath()), 'libfftw3.so');
            expect(p.basename(floatAsset.file!.toFilePath()), 'libfftw3f.so');
            expect(
              File.fromUri(doubleAsset.file!).readAsBytesSync(),
              equals(doubleBytes),
            );
            expect(
              File.fromUri(floatAsset.file!).readAsBytesSync(),
              equals(floatBytes),
            );
            expect(
              output.dependencies,
              containsAll(<Uri>[
                doubleSrc.uri,
                floatSrc.uri,
                input.packageRoot.resolve('pubspec.yaml'),
              ]),
            );
          },
        );
      },
    );

    test('resolves relative paths against basePath', () async {
      final subDir = Directory(p.join(tempDir.path, 'prebuilt'));
      await subDir.create(recursive: true);
      final doubleSrc = File(p.join(subDir.path, 'my_d.so'));
      final floatSrc = File(p.join(subDir.path, 'my_f.so'));
      await doubleSrc.writeAsBytes(utf8.encode('rel-double'));
      await floatSrc.writeAsBytes(utf8.encode('rel-float'));

      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'local',
          'localDoublePath': 'prebuilt/my_d.so',
          'localFloatPath': 'prebuilt/my_f.so',
        }, basePath: tempDir.uri),
        check: (_, output) {
          final doubleAsset = _findAsset(output, doubleAssetName);
          final floatAsset = _findAsset(output, floatAssetName);
          expect(
            File.fromUri(doubleAsset.file!).readAsBytesSync(),
            equals(utf8.encode('rel-double')),
          );
          expect(
            File.fromUri(floatAsset.file!).readAsBytesSync(),
            equals(utf8.encode('rel-float')),
          );
        },
      );
    });

    test(
      'supports localPath directory with and without trailing slash',
      () async {
        final libDir = Directory(p.join(tempDir.path, 'libs'));
        await libDir.create(recursive: true);
        await File(
          p.join(libDir.path, 'libfftw3.so'),
        ).writeAsBytes(utf8.encode('dir-double'));
        await File(
          p.join(libDir.path, 'libfftw3f.so'),
        ).writeAsBytes(utf8.encode('dir-float'));

        for (final localPathSpec in <String>['libs', 'libs/', libDir.path]) {
          await testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localPath': localPathSpec,
            }, basePath: tempDir.uri),
            check: (_, output) {
              final doubleAsset = _findAsset(output, doubleAssetName);
              final floatAsset = _findAsset(output, floatAssetName);
              expect(p.basename(doubleAsset.file!.toFilePath()), 'libfftw3.so');
              expect(p.basename(floatAsset.file!.toFilePath()), 'libfftw3f.so');
              expect(
                File.fromUri(doubleAsset.file!).readAsBytesSync(),
                equals(utf8.encode('dir-double')),
              );
              expect(
                File.fromUri(floatAsset.file!).readAsBytesSync(),
                equals(utf8.encode('dir-float')),
              );
            },
          );
        }
      },
    );

    test(
      'supports target-suffixed filenames in localPath and mixed overrides',
      () async {
        final libDir = Directory(p.join(tempDir.path, 'artifacts'));
        await libDir.create(recursive: true);
        await File(
          p.join(libDir.path, 'libfftw3-linux-x64.so'),
        ).writeAsBytes(utf8.encode('target-double'));
        await File(
          p.join(libDir.path, 'libfftw3f-linux-x64.so'),
        ).writeAsBytes(utf8.encode('target-float'));

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localPath': libDir.path,
          }),
          check: (_, output) {
            final doubleAsset = _findAsset(output, doubleAssetName);
            final floatAsset = _findAsset(output, floatAssetName);
            expect(p.basename(doubleAsset.file!.toFilePath()), 'libfftw3.so');
            expect(p.basename(floatAsset.file!.toFilePath()), 'libfftw3f.so');
            expect(
              File.fromUri(doubleAsset.file!).readAsBytesSync(),
              equals(utf8.encode('target-double')),
            );
            expect(
              File.fromUri(floatAsset.file!).readAsBytesSync(),
              equals(utf8.encode('target-float')),
            );
          },
        );

        final customDouble = File(p.join(tempDir.path, 'override_d.so'));
        await customDouble.writeAsBytes(utf8.encode('mixed-double'));

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localDoublePath': customDouble.path,
            'localPath': libDir.path,
          }),
          check: (_, output) {
            final doubleAsset = _findAsset(output, doubleAssetName);
            final floatAsset = _findAsset(output, floatAssetName);
            expect(
              File.fromUri(doubleAsset.file!).readAsBytesSync(),
              equals(utf8.encode('mixed-double')),
            );
            expect(
              File.fromUri(floatAsset.file!).readAsBytesSync(),
              equals(utf8.encode('target-float')),
            );
          },
        );
      },
    );

    test(
      'fails cleanly on missing or invalid local path configurations',
      () async {
        final existingFile = File(p.join(tempDir.path, 'exists.so'));
        await existingFile.writeAsBytes(utf8.encode('ok'));

        // Missing all local paths -> ArgumentError
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'local'}),
            check: (_, _) {},
          ),
          throwsA(isA<ArgumentError>()),
        );

        // Only one explicit path without localPath -> ArgumentError
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localDoublePath': existingFile.path,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<ArgumentError>()),
        );

        // Non-string and empty path -> ArgumentError
        for (final bad in <Object?>[123, '', '   ']) {
          await expectLater(
            () => testCodeBuildHook(
              mainMethod: build_hook.main,
              targetOS: OS.linux,
              targetArchitecture: Architecture.x64,
              userDefines: _userDefines(<String, Object?>{
                'buildMode': 'local',
                'localPath': bad,
              }),
              check: (_, _) {},
            ),
            throwsA(isA<ArgumentError>()),
          );
        }

        // Missing explicit file -> FileSystemException
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localDoublePath': p.join(tempDir.path, 'missing_d.so'),
              'localFloatPath': existingFile.path,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FileSystemException>()),
        );

        // Missing localPath directory -> FileSystemException
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localPath': p.join(tempDir.path, 'no_such_dir'),
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FileSystemException>()),
        );

        // Existing localPath directory missing float library -> FileSystemException
        final partialDir = Directory(p.join(tempDir.path, 'partial'));
        await partialDir.create(recursive: true);
        await File(
          p.join(partialDir.path, 'libfftw3.so'),
        ).writeAsBytes(utf8.encode('only-double'));
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localPath': partialDir.path,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FileSystemException>()),
        );
      },
    );
  });

  group('buildMode: fetch (default resolution & SHA-256 verification)', () {
    test(
      'fetches and verifies all 11 targets when buildMode is omitted',
      () async {
        const testVersion = 'v0.1.0-test';
        final payloads = <String, List<int>>{};
        final digests = <String, String>{};
        for (final artifact in allReleaseArtifacts) {
          final bytes = utf8.encode('synthetic-fftw3-binary-$artifact');
          payloads[artifact] = bytes;
          digests[artifact] = sha256.convert(bytes).toString();
        }

        final requestedPaths = <String>[];
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          final prefix = '/$testVersion/';
          if (request.uri.path.startsWith(prefix)) {
            final artifact = request.uri.path.substring(prefix.length);
            final body = payloads[artifact];
            if (body != null) {
              request.response.statusCode = HttpStatus.ok;
              request.response.add(body);
              await request.response.close();
              return;
            }
          }
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
        });

        final baseUrl = 'http://127.0.0.1:${server.port}';
        for (final target in supportedFftw3Targets) {
          requestedPaths.clear();
          await testCodeBuildHook(
            mainMethod: (args) => build_hook.runBuild(
              args,
              fileHashesOverride: digests,
              versionOverride: testVersion,
              retryDelayOverride: const Duration(milliseconds: 5),
            ),
            targetOS: target.os,
            targetArchitecture: target.architecture,
            targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
            // Omit buildMode intentionally to prove default is `fetch`.
            userDefines: _userDefines(<String, Object?>{
              'releaseBaseUrl': baseUrl,
            }),
            check: (input, output) {
              expect(
                requestedPaths,
                equals(<String>[
                  '/$testVersion/${target.doubleArtifactName}',
                  '/$testVersion/${target.floatArtifactName}',
                ]),
                reason: 'Unexpected download paths for ${target.key}',
              );

              expect(output.assets.code, hasLength(2));
              final doubleAsset = _findAsset(output, doubleAssetName);
              final floatAsset = _findAsset(output, floatAssetName);

              expect(doubleAsset.linkMode, equals(DynamicLoadingBundled()));
              expect(floatAsset.linkMode, equals(DynamicLoadingBundled()));

              final doubleFile = File.fromUri(doubleAsset.file!);
              final floatFile = File.fromUri(floatAsset.file!);
              expect(
                p.basename(doubleFile.path),
                target.doubleCanonicalFileName,
              );
              expect(p.basename(floatFile.path), target.floatCanonicalFileName);
              expect(
                doubleFile.readAsBytesSync(),
                equals(payloads[target.doubleArtifactName]),
              );
              expect(
                floatFile.readAsBytesSync(),
                equals(payloads[target.floatArtifactName]),
              );

              final expectedCacheDir = Directory.fromUri(
                input.outputDirectoryShared.resolve(
                  'fftw3-$testVersion/${target.key}/',
                ),
              );
              expect(
                p.canonicalize(doubleFile.parent.path),
                equals(p.canonicalize(expectedCacheDir.path)),
              );
              final tmpFiles = expectedCacheDir
                  .listSync()
                  .where((e) => p.basename(e.path).contains('.tmp.'))
                  .toList();
              expect(tmpFiles, isEmpty);
            },
          );
        }
      },
    );

    test(
      'direct build_hook.main defaults to fetch and checks hashes.dart',
      () async {
        final requestedPaths = <String>[];
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          request.response.statusCode = HttpStatus.ok;
          request.response.add(utf8.encode('not-matching-placeholder-digest'));
          await request.response.close();
        });

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            // Omit buildMode intentionally.
            userDefines: _userDefines(<String, Object?>{
              'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
            }),
            check: (_, _) {},
          ),
          throwsA(isA<Fftw3FetchException>()),
        );
        expect(
          requestedPaths,
          equals(<String>['/$version/libfftw3-linux-x64.so']),
        );
      },
    );

    test(
      'reuses verified warm cache with zero additional HTTP requests',
      () async {
        const testVersion = 'v0.1.0-cache';
        final doubleBytes = utf8.encode('cached-double-payload');
        final floatBytes = utf8.encode('cached-float-payload');
        final digests = <String, String>{
          'libfftw3-linux-x64.so': sha256.convert(doubleBytes).toString(),
          'libfftw3f-linux-x64.so': sha256.convert(floatBytes).toString(),
        };

        var requestCount = 0;
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          requestCount++;
          if (request.uri.path == '/$testVersion/libfftw3-linux-x64.so') {
            request.response.add(doubleBytes);
          } else if (request.uri.path ==
              '/$testVersion/libfftw3f-linux-x64.so') {
            request.response.add(floatBytes);
          } else {
            request.response.statusCode = HttpStatus.notFound;
          }
          await request.response.close();
        });

        await testCodeBuildHook(
          mainMethod: (args) async {
            await build_hook.runBuild(
              args,
              fileHashesOverride: digests,
              versionOverride: testVersion,
              retryDelayOverride: const Duration(milliseconds: 5),
            );
            expect(requestCount, 2);

            // Second run shares outputDirectoryShared -> warm cache hit!
            await build_hook.runBuild(
              args,
              fileHashesOverride: digests,
              versionOverride: testVersion,
              retryDelayOverride: const Duration(milliseconds: 5),
            );
            expect(requestCount, 2);
          },
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (_, output) {
            expect(output.assets.code, hasLength(2));
            expect(
              File.fromUri(
                _findAsset(output, doubleAssetName).file!,
              ).readAsBytesSync(),
              equals(doubleBytes),
            );
          },
        );
      },
    );

    test(
      'self-heals corrupted cache by re-fetching only the corrupted file',
      () async {
        const testVersion = 'v0.1.0-heal';
        final doubleBytes = utf8.encode('valid-double-payload');
        final floatBytes = utf8.encode('valid-float-payload');
        final digests = <String, String>{
          'libfftw3-linux-x64.so': sha256.convert(doubleBytes).toString(),
          'libfftw3f-linux-x64.so': sha256.convert(floatBytes).toString(),
        };

        final requestedPaths = <String>[];
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          if (request.uri.path == '/$testVersion/libfftw3-linux-x64.so') {
            request.response.add(doubleBytes);
          } else if (request.uri.path ==
              '/$testVersion/libfftw3f-linux-x64.so') {
            request.response.add(floatBytes);
          } else {
            request.response.statusCode = HttpStatus.notFound;
          }
          await request.response.close();
        });

        await testCodeBuildHook(
          mainMethod: (args) async {
            await build_hook.runBuild(
              args,
              fileHashesOverride: digests,
              versionOverride: testVersion,
              retryDelayOverride: const Duration(milliseconds: 5),
            );
            expect(requestedPaths, hasLength(2));

            // Corrupt cached libfftw3.so on disk between runs.
            final inputJson =
                jsonDecode(File(_extractConfigPath(args)).readAsStringSync())
                    as Map<String, Object?>;
            final input = BuildInput(inputJson);
            final cachedDouble = File.fromUri(
              input.outputDirectoryShared.resolve(
                'fftw3-$testVersion/linux-x64/libfftw3.so',
              ),
            );
            expect(cachedDouble.existsSync(), isTrue);
            cachedDouble.writeAsBytesSync(utf8.encode('corrupted-bytes'));

            await build_hook.runBuild(
              args,
              fileHashesOverride: digests,
              versionOverride: testVersion,
              retryDelayOverride: const Duration(milliseconds: 5),
            );
            expect(
              requestedPaths,
              equals(<String>[
                '/$testVersion/libfftw3-linux-x64.so',
                '/$testVersion/libfftw3f-linux-x64.so',
                '/$testVersion/libfftw3-linux-x64.so',
              ]),
            );
            expect(cachedDouble.readAsBytesSync(), equals(doubleBytes));
          },
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (_, output) {
            expect(
              File.fromUri(
                _findAsset(output, doubleAssetName).file!,
              ).readAsBytesSync(),
              equals(doubleBytes),
            );
          },
        );
      },
    );

    test('deletes corrupted cache file when re-fetch fails', () async {
      const testVersion = 'v0.1.0-corrupt-fail';
      final doubleBytes = utf8.encode('good-double');
      final floatBytes = utf8.encode('good-float');
      final digests = <String, String>{
        'libfftw3-linux-x64.so': sha256.convert(doubleBytes).toString(),
        'libfftw3f-linux-x64.so': sha256.convert(floatBytes).toString(),
      };

      var failServer = false;
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      server.listen((request) async {
        if (failServer) {
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
          return;
        }
        if (request.uri.path == '/$testVersion/libfftw3-linux-x64.so') {
          request.response.add(doubleBytes);
        } else if (request.uri.path == '/$testVersion/libfftw3f-linux-x64.so') {
          request.response.add(floatBytes);
        } else {
          request.response.statusCode = HttpStatus.notFound;
        }
        await request.response.close();
      });

      File? cachedDouble;
      await expectLater(
        () => testCodeBuildHook(
          mainMethod: (args) async {
            await build_hook.runBuild(
              args,
              fileHashesOverride: digests,
              versionOverride: testVersion,
              retryDelayOverride: const Duration(milliseconds: 5),
            );

            final inputJson =
                jsonDecode(File(_extractConfigPath(args)).readAsStringSync())
                    as Map<String, Object?>;
            final input = BuildInput(inputJson);
            cachedDouble = File.fromUri(
              input.outputDirectoryShared.resolve(
                'fftw3-$testVersion/linux-x64/libfftw3.so',
              ),
            );
            cachedDouble!.writeAsBytesSync(utf8.encode('poisoned-data'));
            failServer = true;

            try {
              await build_hook.runBuild(
                args,
                fileHashesOverride: digests,
                versionOverride: testVersion,
                retryDelayOverride: const Duration(milliseconds: 5),
              );
            } finally {
              // Assert before testBuildHook deletes tempDir in its finally.
              expect(cachedDouble!.existsSync(), isFalse);
            }
          },
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (_, _) {},
        ),
        throwsA(isA<Fftw3FetchException>()),
      );
      expect(cachedDouble, isNotNull);
    });

    test(
      'fails without retrying on SHA-256 mismatch and leaves no cache or temp files',
      () async {
        const testVersion = 'v0.1.0-mismatch';
        final digests = <String, String>{
          'libfftw3-linux-x64.so': 'a' * 64,
          'libfftw3f-linux-x64.so': 'b' * 64,
        };

        var requestCount = 0;
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          requestCount++;
          request.response.statusCode = HttpStatus.ok;
          request.response.add(utf8.encode('tampered-binary-payload'));
          await request.response.close();
        });

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: (args) async {
              final inputJson =
                  jsonDecode(File(_extractConfigPath(args)).readAsStringSync())
                      as Map<String, Object?>;
              final input = BuildInput(inputJson);
              final cacheDir = Directory.fromUri(
                input.outputDirectoryShared.resolve(
                  'fftw3-$testVersion/linux-x64/',
                ),
              );
              try {
                await build_hook.runBuild(
                  args,
                  fileHashesOverride: digests,
                  versionOverride: testVersion,
                  retryDelayOverride: const Duration(milliseconds: 5),
                );
              } finally {
                if (cacheDir.existsSync()) {
                  expect(cacheDir.listSync(), isEmpty);
                }
              }
            },
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
            }),
            check: (_, _) {},
          ),
          throwsA(
            isA<Fftw3FetchException>().having(
              (e) => e.message,
              'message',
              contains('SHA-256'),
            ),
          ),
        );
        expect(requestCount, 1);
      },
    );

    test('fails immediately without retrying on HTTP 404', () async {
      const testVersion = 'v0.1.0-404';
      final digests = <String, String>{
        'libfftw3-linux-x64.so': 'c' * 64,
        'libfftw3f-linux-x64.so': 'd' * 64,
      };

      var requestCount = 0;
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      server.listen((request) async {
        requestCount++;
        request.response.statusCode = HttpStatus.notFound;
        await request.response.close();
      });

      await expectLater(
        () => testCodeBuildHook(
          mainMethod: (args) => build_hook.runBuild(
            args,
            fileHashesOverride: digests,
            versionOverride: testVersion,
            retryDelayOverride: const Duration(milliseconds: 5),
          ),
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (_, _) {},
        ),
        throwsA(
          isA<Fftw3FetchException>().having(
            (e) => e.statusCode,
            'statusCode',
            404,
          ),
        ),
      );
      expect(requestCount, 1);
    });

    test(
      'retries transient HTTP 503 responses and succeeds on attempt 3',
      () async {
        const testVersion = 'v0.1.0-retry';
        final doubleBytes = utf8.encode('retried-double');
        final floatBytes = utf8.encode('retried-float');
        final digests = <String, String>{
          'libfftw3-linux-x64.so': sha256.convert(doubleBytes).toString(),
          'libfftw3f-linux-x64.so': sha256.convert(floatBytes).toString(),
        };

        var doubleAttempts = 0;
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          if (request.uri.path == '/$testVersion/libfftw3-linux-x64.so') {
            doubleAttempts++;
            if (doubleAttempts <= 2) {
              request.response.statusCode = HttpStatus.serviceUnavailable;
              request.response.write('try again');
              await request.response.close();
              return;
            }
            request.response.statusCode = HttpStatus.ok;
            request.response.add(doubleBytes);
          } else if (request.uri.path ==
              '/$testVersion/libfftw3f-linux-x64.so') {
            request.response.statusCode = HttpStatus.ok;
            request.response.add(floatBytes);
          } else {
            request.response.statusCode = HttpStatus.notFound;
          }
          await request.response.close();
        });

        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runBuild(
            args,
            fileHashesOverride: digests,
            versionOverride: testVersion,
            retryDelayOverride: const Duration(milliseconds: 5),
            maxAttemptsOverride: 3,
          ),
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (_, output) {
            expect(doubleAttempts, 3);
            expect(
              File.fromUri(
                _findAsset(output, doubleAssetName).file!,
              ).readAsBytesSync(),
              equals(doubleBytes),
            );
          },
        );
      },
    );

    test(
      'follows HTTP 302 redirects and works with linkingEnabled: true',
      () async {
        const testVersion = 'v0.1.0-redir';
        final doubleBytes = utf8.encode('redirected-double');
        final floatBytes = utf8.encode('redirected-float');
        final digests = <String, String>{
          'libfftw3-linux-x64.so': sha256.convert(doubleBytes).toString(),
          'libfftw3f-linux-x64.so': sha256.convert(floatBytes).toString(),
        };

        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          if (request.uri.path == '/$testVersion/libfftw3-linux-x64.so') {
            request.response.statusCode = HttpStatus.found;
            request.response.headers.set(
              HttpHeaders.locationHeader,
              '/cdn/double.bin',
            );
          } else if (request.uri.path == '/cdn/double.bin') {
            request.response.statusCode = HttpStatus.ok;
            request.response.add(doubleBytes);
          } else if (request.uri.path ==
              '/$testVersion/libfftw3f-linux-x64.so') {
            request.response.statusCode = HttpStatus.ok;
            request.response.add(floatBytes);
          } else {
            request.response.statusCode = HttpStatus.notFound;
          }
          await request.response.close();
        });

        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runBuild(
            args,
            fileHashesOverride: digests,
            versionOverride: testVersion,
            retryDelayOverride: const Duration(milliseconds: 5),
          ),
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          linkingEnabled: true,
          userDefines: _userDefines(<String, Object?>{
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (_, output) {
            expect(output.assets.code, hasLength(2));
            expect(
              File.fromUri(
                _findAsset(output, doubleAssetName).file!,
              ).readAsBytesSync(),
              equals(doubleBytes),
            );
            expect(
              File.fromUri(
                _findAsset(output, floatAssetName).file!,
              ).readAsBytesSync(),
              equals(floatBytes),
            );
          },
        );
      },
    );

    test(
      'throws StateError when hashes manifest omits target artifact',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: (args) => build_hook.runBuild(
              args,
              fileHashesOverride: const <String, String>{},
            ),
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'fetch'}),
            check: (_, _) {},
          ),
          throwsA(isA<StateError>()),
        );
      },
    );
  });

  group('tool/regenerate_hashes.dart CLI', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('fftw3_regen_hashes_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    Future<ProcessResult> runRegenerate(List<String> args) {
      return Process.run(Platform.resolvedExecutable, <String>[
        'run',
        'tool/regenerate_hashes.dart',
        ...args,
      ], workingDirectory: Directory.current.path);
    }

    test(
      'generates format-clean hashes.dart from --dir and matches remote --base-url',
      () async {
        final artifactsDir = Directory(p.join(tempDir.path, 'artifacts'));
        await artifactsDir.create(recursive: true);

        final payloads = <String, List<int>>{};
        final expectedHashes = <String, String>{};
        for (final artifact in allReleaseArtifacts) {
          final bytes = utf8.encode('release-artifact-$artifact-v0.2.0');
          payloads[artifact] = bytes;
          expectedHashes[artifact] = sha256.convert(bytes).toString();
          await File(p.join(artifactsDir.path, artifact)).writeAsBytes(bytes);
        }

        // 1. Local --dir with explicit --version.
        final dirOutput = File(p.join(tempDir.path, 'hashes_from_dir.dart'));
        final dirResult = await runRegenerate(<String>[
          '--dir',
          artifactsDir.path,
          '--version',
          'v0.2.0',
          '--output',
          dirOutput.path,
        ]);
        expect(
          dirResult.exitCode,
          0,
          reason: 'stderr: ${dirResult.stderr}\nstdout: ${dirResult.stdout}',
        );
        expect(dirOutput.existsSync(), isTrue);

        final dirContent = await dirOutput.readAsString();
        expect(dirContent, contains("const String version = 'v0.2.0';"));
        for (final entry in expectedHashes.entries) {
          expect(
            dirContent,
            contains("'${entry.key}':\n      '${entry.value}',"),
          );
        }

        // Verify generated file is strictly dart-format clean.
        final fmtResult = await Process.run(
          Platform.resolvedExecutable,
          <String>[
            'format',
            '--output=none',
            '--set-exit-if-changed',
            dirOutput.path,
          ],
        );
        expect(
          fmtResult.exitCode,
          0,
          reason:
              'Generated hashes.dart was not dart-format clean: ${fmtResult.stdout}',
        );

        // 2. Local --dir with omitted --version defaults to hashes.dart version.
        final defaultVerOutput = File(
          p.join(tempDir.path, 'hashes_default_ver.dart'),
        );
        final defaultVerResult = await runRegenerate(<String>[
          '--dir=${artifactsDir.path}',
          '--output=${defaultVerOutput.path}',
        ]);
        expect(
          defaultVerResult.exitCode,
          0,
          reason: '${defaultVerResult.stderr}',
        );
        expect(
          await defaultVerOutput.readAsString(),
          contains("const String version = '$version';"),
        );

        // 3. Remote --base-url via local HttpServer produces byte-identical output.
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          const prefix = '/v0.2.0/';
          if (request.uri.path.startsWith(prefix)) {
            final artifact = request.uri.path.substring(prefix.length);
            final bytes = payloads[artifact];
            if (bytes != null) {
              request.response.statusCode = HttpStatus.ok;
              request.response.add(bytes);
              await request.response.close();
              return;
            }
          }
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
        });

        final remoteOutput = File(p.join(tempDir.path, 'hashes_from_url.dart'));
        final remoteResult = await runRegenerate(<String>[
          '--base-url',
          'http://127.0.0.1:${server.port}',
          '--version',
          'v0.2.0',
          '--output',
          remoteOutput.path,
        ]);
        expect(remoteResult.exitCode, 0, reason: '${remoteResult.stderr}');
        expect(await remoteOutput.readAsString(), equals(dirContent));
      },
    );

    test(
      'fails non-zero without touching --output when any artifact is missing',
      () async {
        final incompleteDir = Directory(p.join(tempDir.path, 'incomplete'));
        await incompleteDir.create(recursive: true);

        // Write all artifacts but the last one.
        for (final artifact in allReleaseArtifacts.take(
          allReleaseArtifacts.length - 1,
        )) {
          await File(
            p.join(incompleteDir.path, artifact),
          ).writeAsBytes(utf8.encode('partial-$artifact'));
        }

        // Case A: output file does not exist yet -> must not be created.
        final newOut = File(p.join(tempDir.path, 'should_not_exist.dart'));
        final resNew = await runRegenerate(<String>[
          '--dir',
          incompleteDir.path,
          '--version',
          'v0.2.0',
          '--output',
          newOut.path,
        ]);
        expect(resNew.exitCode, isNot(0));
        expect(resNew.stderr.toString(), contains(allReleaseArtifacts.last));
        expect(newOut.existsSync(), isFalse);

        // Case B: existing output file -> must remain untouched.
        final existingOut = File(p.join(tempDir.path, 'existing_hashes.dart'));
        await existingOut.writeAsString('// sentinel');
        final resExisting = await runRegenerate(<String>[
          '--dir',
          incompleteDir.path,
          '--output',
          existingOut.path,
        ]);
        expect(resExisting.exitCode, isNot(0));
        expect(await existingOut.readAsString(), '// sentinel');
      },
    );

    test(
      'rejects remote HTTP 404 and mutually exclusive --dir + --base-url',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
        });

        final remoteOut = File(p.join(tempDir.path, 'remote_404.dart'));
        final res404 = await runRegenerate(<String>[
          '--base-url',
          'http://127.0.0.1:${server.port}',
          '--output',
          remoteOut.path,
        ]);
        expect(res404.exitCode, isNot(0));
        expect(remoteOut.existsSync(), isFalse);

        final resExclusive = await runRegenerate(<String>[
          '--dir',
          tempDir.path,
          '--base-url',
          'http://127.0.0.1:${server.port}',
        ]);
        expect(resExclusive.exitCode, isNot(0));
        expect(resExclusive.stderr.toString(), contains('mutually exclusive'));

        final resHelp = await runRegenerate(<String>['--help']);
        expect(resHelp.exitCode, 0);
        expect(resHelp.stdout.toString(), contains('--dir'));
        expect(resHelp.stdout.toString(), contains('--base-url'));
        expect(resHelp.stdout.toString(), contains('--version'));
        expect(resHelp.stdout.toString(), contains('--output'));
      },
    );

    test(
      'regression guards: symlink copy safety, concurrent corrupt cache, stalled HTTP, query/frag base URL, and tag/output CLI checks',
      () async {
        // 1. releaseBaseUrl rejects query, fragment, and port 0.
        for (final badUrl in <String>[
          'https://example.com/releases?token=abc',
          'https://example.com/releases#frag',
          'https://example.com:0/releases',
        ]) {
          await expectLater(
            () => testCodeBuildHook(
              mainMethod: build_hook.main,
              targetOS: OS.linux,
              targetArchitecture: Architecture.x64,
              userDefines: _userDefines(<String, Object?>{
                'buildMode': 'system',
                'releaseBaseUrl': badUrl,
              }),
              check: (_, _) {},
            ),
            throwsA(isA<ArgumentError>()),
          );
        }

        // 2. Tag traversal rejected in hook versionOverride and CLI.
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: (args) => build_hook.runBuild(
              args,
              versionOverride: 'v1/../../escaped_dir',
              fileHashesOverride: const <String, String>{},
            ),
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'fetch'}),
            check: (_, _) {},
          ),
          throwsA(isA<ArgumentError>()),
        );

        expect(
          () => Fftw3BuildOptions.validateReleaseVersion('v0.1.0\x00x'),
          throwsArgumentError,
        );

        for (final badTag in <String>[
          '../../evil',
          'v1/sub',
          'v 0.1.0',
          'v0.1.0?q=1',
          '',
        ]) {
          final res = await runRegenerate(<String>[
            '--dir',
            tempDir.path,
            '--version',
            badTag,
          ]);
          expect(res.exitCode, equals(64));
        }

        final dirOutRes = await runRegenerate(<String>[
          '--dir',
          tempDir.path,
          '--version',
          'v0.1.0',
          '--output',
          tempDir.path,
        ]);
        expect(dirOutRes.exitCode, equals(64));

        // 3. Stalled HTTP 404 body does not hang past requestTimeout.
        final socketServer = await ServerSocket.bind(
          InternetAddress.loopbackIPv4,
          0,
        );
        addTearDown(socketServer.close);
        socketServer.listen((client) {
          client.write(
            'HTTP/1.1 404 Not Found\r\nContent-Length: 1024\r\n\r\nhello',
          );
        });
        final stalledCache = Directory(p.join(tempDir.path, 'stalled_cache'));
        final fastFetcher = Fftw3Fetcher(
          releaseBaseUrl: 'http://127.0.0.1:${socketServer.port}',
          releaseVersion: 'v0.1.0',
          maxAttempts: 1,
          requestTimeout: const Duration(milliseconds: 150),
        );
        await expectLater(
          fastFetcher
              .fetchVerified(
                cacheDirectory: stalledCache,
                canonicalFileName: 'libfftw3.so',
                artifactName: 'libfftw3-linux-x64.so',
                expectedSha256: 'a' * 64,
              )
              .timeout(const Duration(seconds: 2)),
          throwsA(isA<Fftw3FetchException>()),
        );

        // 4. Concurrent corrupt cache self-heal across 6 callers.
        final goodBytes = utf8.encode('concurrent-valid-fftw3');
        final goodHash = sha256.convert(goodBytes).toString();
        final okServer = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => okServer.close(force: true));
        okServer.listen((req) async {
          req.response
            ..statusCode = HttpStatus.ok
            ..add(goodBytes);
          await req.response.close();
        });
        final concDir = Directory(p.join(tempDir.path, 'conc_cache'));
        await concDir.create(recursive: true);
        final cached = File(p.join(concDir.path, 'libfftw3.so'));
        await cached.writeAsBytes(utf8.encode('poisoned-data'));

        final concFetcher = Fftw3Fetcher(
          releaseBaseUrl: 'http://127.0.0.1:${okServer.port}',
          releaseVersion: 'v0.1.0',
        );
        final uris = await Future.wait(<Future<Uri>>[
          for (var i = 0; i < 6; i++)
            concFetcher.fetchVerified(
              cacheDirectory: concDir,
              canonicalFileName: 'libfftw3.so',
              artifactName: 'libfftw3-linux-x64.so',
              expectedSha256: goodHash,
            ),
        ]);
        expect(uris, hasLength(6));
        expect(await cached.readAsBytes(), equals(goodBytes));

        // 5. buildMode: local preserves file when source is a symlink to output.
        final symDir = Directory(p.join(tempDir.path, 'sym_local'));
        await symDir.create(recursive: true);
        final payload = utf8.encode('symlink-same-inode-payload');
        final floatFile = File(p.join(symDir.path, 'real_float.so'));
        await floatFile.writeAsBytes(utf8.encode('float-payload'));
        await testCodeBuildHook(
          mainMethod: (args) async {
            final inputJson =
                jsonDecode(File(_extractConfigPath(args)).readAsStringSync())
                    as Map<String, Object?>;
            final input = BuildInput(inputJson);
            final outDir = Directory.fromUri(input.outputDirectory);
            await outDir.create(recursive: true);
            final destDouble = File(p.join(outDir.path, 'libfftw3.so'));
            await destDouble.writeAsBytes(payload);
            final symLink = Link(p.join(symDir.path, 'alias_double.so'));
            await symLink.create(destDouble.path);

            // Rewrite input with symlink localDoublePath.
            final patchedJson = Map<String, Object?>.from(inputJson);
            final userDefinesMap = Map<String, Object?>.from(
              patchedJson['user_defines']! as Map<String, Object?>,
            );
            final workspacePubspec = Map<String, Object?>.from(
              userDefinesMap['workspace_pubspec']! as Map<String, Object?>,
            );
            workspacePubspec['defines'] = <String, Object?>{
              'buildMode': 'local',
              'localDoublePath': symLink.path,
              'localFloatPath': floatFile.path,
            };
            userDefinesMap['workspace_pubspec'] = workspacePubspec;
            patchedJson['user_defines'] = userDefinesMap;
            await File(
              _extractConfigPath(args),
            ).writeAsString(jsonEncode(patchedJson));
            await build_hook.runBuild(args);
            expect(await destDouble.readAsBytes(), equals(payload));
          },
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localDoublePath': floatFile.path,
            'localFloatPath': floatFile.path,
          }),
          check: (_, output) {
            expect(output.assets.code, hasLength(2));
          },
        );
      },
    );
  });
}
