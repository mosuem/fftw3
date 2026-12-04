// Generates the raw FFTW3 bindings in lib/src/bindings/ from ffigen.yaml and
// ffigen_float.yaml.
//
// Run with `dart run tool/ffigen.dart` instead of `dart run ffigen`: on top of
// the YAML configurations, this annotates every function with `@RecordUse()`
// so that hook/link.dart only keeps the functions an application uses, and
// generates recorded getters for the addresses of the functions that release
// FFTW objects (for `NativeFinalizer`s).

import 'dart:io';

import 'package:ffigen/ffigen.dart';
import 'package:logging/logging.dart';

/// The bindings of one precision.
typedef _Bindings = ({
  String config,
  String bindings,
  String recordUseMapping,
  String addresses,
  String addressesType,
});

const _precisions = <_Bindings>[
  (
    config: 'ffigen.yaml',
    bindings: 'lib/src/bindings/fftw3_double_bindings.g.dart',
    recordUseMapping: 'lib/src/bindings/fftw3_double_record_use_mapping.g.dart',
    addresses: 'fftwAddresses',
    addressesType: 'FftwSymbolAddresses',
  ),
  (
    config: 'ffigen_float.yaml',
    bindings: 'lib/src/bindings/fftw3_float_bindings.g.dart',
    recordUseMapping: 'lib/src/bindings/fftw3_float_record_use_mapping.g.dart',
    addresses: 'fftwfAddresses',
    addressesType: 'FftwfSymbolAddresses',
  ),
];

/// Whether [name] releases an FFTW object, and so needs an address getter
/// for a `NativeFinalizer`.
bool _isRelease(String name) =>
    name.endsWith('_free') || name.endsWith('_destroy_plan');

Future<void> main() async {
  final packageRoot = Platform.script.resolve('../');
  final logger = Logger('ffigen')
    ..onRecord.listen((record) {
      if (record.level >= Level.WARNING) {
        stderr.writeln('${record.level.name}: ${record.message}');
      }
    });

  for (final precision in _precisions) {
    final config = YamlConfig.fromFile(
      File.fromUri(packageRoot.resolve(precision.config)),
      logger,
    ).configAdapter();
    final bindings = packageRoot.resolve(precision.bindings);

    await FfiGenerator(
      input: config.input,
      output: Output(
        dart: DartOutput(path: bindings),
        // Maps the Dart names of the functions to their symbols, for the link
        // hook.
        // ignore: experimental_member_use
        recordUseMapping: packageRoot.resolve(precision.recordUseMapping),
        symbolFile: config.output.symbolFile,
        commentType: config.output.commentType,
        preamble: config.output.preamble,
        format: config.output.format,
        style: config.output.style,
      ),
      importType: config.importType,
      visitors: [
        ...config.visitors,
        Visitor(
          func: (node) {
            // Lets the link hook keep only the functions an application uses.
            node.recordUse = true;
            if (_isRelease(node.originalName)) {
              node.exposeSymbolAddress = true;
            }
          },
        ),
      ],
      // ignore: deprecated_member_use
      libclangDylib: config.libclangDylib,
    ).generate(logger: logger);

    await _recordAddressUses(File.fromUri(bindings), precision);
    stdout.writeln('Generated ${precision.bindings}.');
  }
}

/// Moves the `addresses` getters into a public extension type and annotates
/// them with `@RecordUse()`, so that the link hook keeps the functions whose
/// addresses are used.
///
/// `Native.addressOf` is not recorded as a use of the function, and ffigen
/// generates the getters as instance members of a private class, which can't
/// be recorded. This is the approach of package:boring's tool/ffigen.dart. The
/// constant and the type are named after the precision, because
/// `package:fftw3/ffi.dart` exports both bindings.
Future<void> _recordAddressUses(File bindings, _Bindings precision) async {
  const classHeader =
      'const addresses = _SymbolAddresses();\n'
      '\n'
      'class _SymbolAddresses {\n'
      '  const _SymbolAddresses();\n';
  final source = bindings.readAsStringSync();
  final start = source.indexOf(classHeader);
  final end = source.indexOf('\n}\n', start);
  if (start < 0 || end < 0) {
    throw StateError('Could not find _SymbolAddresses in ${bindings.path}.');
  }

  final getters = source.substring(start + classHeader.length, end + 1);
  final annotated = getters.replaceAll(
    RegExp(r'^  (?=ffi\.Pointer<)', multiLine: true),
    '  @meta.RecordUse()\n  ',
  );
  final getterCount = RegExp(r'\bget \w+ =>').allMatches(getters).length;
  final annotationCount = RegExp(
    '@meta.RecordUse',
  ).allMatches(annotated).length;
  if (getterCount == 0 || getterCount != annotationCount) {
    throw StateError(
      'Annotated $annotationCount of $getterCount address getters.',
    );
  }

  bindings.writeAsStringSync(
    '${source.substring(0, start)}'
    '/// The addresses of the functions releasing FFTW objects, for\n'
    '/// `NativeFinalizer`s.\n'
    '///\n'
    '/// Use these instead of `Native.addressOf`, which is not recorded as a\n'
    '/// use of the function, so the link hook would drop it.\n'
    'const ${precision.addresses} = ${precision.addressesType}._(null);\n'
    '\n'
    '/// The extension type for [${precision.addresses}] providing access to\n'
    '/// the symbol addresses.\n'
    'extension type const ${precision.addressesType}._(Null _) {\n'
    '$annotated'
    '${source.substring(end + 1)}',
  );

  final format = await Process.run(Platform.resolvedExecutable, [
    'format',
    bindings.path,
  ]);
  if (format.exitCode != 0) {
    throw ProcessException(
      'dart',
      ['format', bindings.path],
      '${format.stdout}\n${format.stderr}',
      format.exitCode,
    );
  }
}
