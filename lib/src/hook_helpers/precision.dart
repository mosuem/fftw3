import 'package:code_assets/code_assets.dart';
import 'package:record_use/record_use.dart' as record_use;

import '../bindings/fftw3_double_record_use_mapping.g.dart' as double_mapping;
import '../bindings/fftw3_float_record_use_mapping.g.dart' as float_mapping;
import 'target.dart';

/// The two FFTW3 libraries, one code asset each.
enum Fftw3Precision {
  /// Double precision (`fftw_*`), `libfftw3`.
  f64(
    assetName: doubleAssetName,
    libraryName: 'fftw3',
    label: 'double precision',
    recordUseMapping: double_mapping.recordUseMapping,
  ),

  /// Single precision (`fftwf_*`), `libfftw3f`.
  f32(
    assetName: floatAssetName,
    libraryName: 'fftw3f',
    label: 'single precision',
    recordUseMapping: float_mapping.recordUseMapping,
  );

  const Fftw3Precision({
    required this.assetName,
    required this.libraryName,
    required this.label,
    required this.recordUseMapping,
  });

  /// The name of the code asset, which is also the path of the bindings
  /// library in `lib/`.
  final String assetName;

  /// The name of the library without prefix and extension, for example
  /// `fftw3` for `libfftw3.so` and `fftw3.dll`.
  final String libraryName;

  /// Human readable name for messages.
  final String label;

  /// Maps the Dart names of the bound functions to their native symbols.
  final Map<String, String> recordUseMapping;

  /// The bindings library, whose recorded uses decide which functions the
  /// link hook keeps.
  record_use.Library get bindingsLibrary =>
      record_use.Library('package:fftw3/$assetName');

  /// The release artifact name of the library for [target].
  String artifactName(Fftw3Target target, {required bool static}) =>
      switch ((this, static)) {
        (f64, false) => target.doubleArtifactName,
        (f32, false) => target.floatArtifactName,
        (f64, true) => target.doubleStaticArtifactName,
        (f32, true) => target.floatStaticArtifactName,
      };

  /// The file name the library is cached as for [target].
  String canonicalFileName(Fftw3Target target, {required bool static}) =>
      switch ((this, static)) {
        (f64, false) => target.doubleCanonicalFileName,
        (f32, false) => target.floatCanonicalFileName,
        (_, true) => target.os.staticlibFileName(libraryName),
      };

  /// The native symbols of the functions of this precision that
  /// [recordedUses] records a call, tear-off, or address getter use of.
  ///
  /// The getters of `fftwAddresses` and `fftwfAddresses` have the same names
  /// as the functions, so they map to the same symbols.
  List<String> usedSymbols(record_use.Recordings recordedUses) {
    final library = bindingsLibrary;
    return {
      for (final definition in recordedUses.calls.keys)
        if (definition.library == library) ?recordUseMapping[definition.name],
    }.toList()..sort();
  }

  /// All bound native symbols of this precision, sorted.
  List<String> get allSymbols =>
      recordUseMapping.values.toSet().toList()..sort();
}
