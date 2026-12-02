import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;

/// Exception raised when invoking the differential reference oracle fails.
class OracleClientException implements Exception {
  OracleClientException(
    this.message, {
    this.exitCode,
    this.stderrOutput = '',
    this.errorCode,
    this.op,
    this.batchIndex,
  });

  final String message;
  final int? exitCode;
  final String stderrOutput;
  final String? errorCode;
  final String? op;
  final int? batchIndex;

  @override
  String toString() {
    final parts = <String>['OracleClientException: $message'];
    if (exitCode != null) parts.add('exitCode=$exitCode');
    if (errorCode != null) parts.add('code=$errorCode');
    if (op != null) parts.add('op=$op');
    if (batchIndex != null) parts.add('batchIndex=$batchIndex');
    if (stderrOutput.isNotEmpty) parts.add('stderr=$stderrOutput');
    return parts.join(', ');
  }
}

/// Typed result for `fft_r2c` oracle queries.
class R2cOracleResult {
  const R2cOracleResult({required this.output, required this.outShape});

  final List<double> output;
  final List<int> outShape;
}

/// Request builders for all 8 FFTW3 operations supported by `oracle.py`.
///
/// Optional keys that are `null` are omitted from the JSON map so `oracle.py`
/// applies its native FFTW3 defaults cleanly.
class OracleRequest {
  const OracleRequest._();

  static Map<String, Object?> fftC2c({
    required String dtype,
    required List<int> shape,
    required String direction,
    required List<double> data,
  }) => <String, Object?>{
    'op': 'fft_c2c',
    'dtype': dtype,
    'shape': shape,
    'direction': direction,
    'data': data,
  };

  static Map<String, Object?> fftR2c({
    required String dtype,
    required List<int> shape,
    required List<double> data,
  }) => <String, Object?>{
    'op': 'fft_r2c',
    'dtype': dtype,
    'shape': shape,
    'data': data,
  };

  static Map<String, Object?> fftC2r({
    required String dtype,
    required List<int> shape,
    required List<double> data,
  }) => <String, Object?>{
    'op': 'fft_c2r',
    'dtype': dtype,
    'shape': shape,
    'data': data,
  };

  static Map<String, Object?> fftR2r({
    required String dtype,
    required List<int> shape,
    required List<String> kinds,
    required List<double> data,
  }) => <String, Object?>{
    'op': 'fft_r2r',
    'dtype': dtype,
    'shape': shape,
    'kinds': kinds,
    'data': data,
  };

  static Map<String, Object?> fftManyC2c({
    required String dtype,
    required List<int> shape,
    required int howmany,
    required String direction,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
  }) => <String, Object?>{
    'op': 'fft_many_c2c',
    'dtype': dtype,
    'shape': shape,
    'howmany': howmany,
    'direction': direction,
    'data': data,
    'istride': istride,
    'ostride': ostride,
    if (idist != null) 'idist': idist,
    if (odist != null) 'odist': odist,
    if (inembed != null) 'inembed': inembed,
    if (onembed != null) 'onembed': onembed,
  };

  static Map<String, Object?> fftManyR2c({
    required String dtype,
    required List<int> shape,
    required int howmany,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
    bool inPlace = false,
  }) => <String, Object?>{
    'op': 'fft_many_r2c',
    'dtype': dtype,
    'shape': shape,
    'howmany': howmany,
    'data': data,
    'istride': istride,
    'ostride': ostride,
    if (idist != null) 'idist': idist,
    if (odist != null) 'odist': odist,
    if (inembed != null) 'inembed': inembed,
    if (onembed != null) 'onembed': onembed,
    if (inPlace) 'in_place': true,
  };

  static Map<String, Object?> fftManyC2r({
    required String dtype,
    required List<int> shape,
    required int howmany,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
    bool inPlace = false,
  }) => <String, Object?>{
    'op': 'fft_many_c2r',
    'dtype': dtype,
    'shape': shape,
    'howmany': howmany,
    'data': data,
    'istride': istride,
    'ostride': ostride,
    if (idist != null) 'idist': idist,
    if (odist != null) 'odist': odist,
    if (inembed != null) 'inembed': inembed,
    if (onembed != null) 'onembed': onembed,
    if (inPlace) 'in_place': true,
  };

  static Map<String, Object?> fftManyR2r({
    required String dtype,
    required List<int> shape,
    required List<String> kinds,
    required int howmany,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
  }) => <String, Object?>{
    'op': 'fft_many_r2r',
    'dtype': dtype,
    'shape': shape,
    'kinds': kinds,
    'howmany': howmany,
    'data': data,
    'istride': istride,
    'ostride': ostride,
    if (idist != null) 'idist': idist,
    if (odist != null) 'odist': odist,
    if (inembed != null) 'inembed': inembed,
    if (onembed != null) 'onembed': onembed,
  };
}

/// Deadlock-safe subprocess JSON bridge to `tool/oracle/oracle.py`.
class OracleClient {
  OracleClient({String? pythonExecutable, String? oracleScriptPath})
    : pythonExecutable = pythonExecutable ?? _resolvePython(),
      oracleScriptPath = oracleScriptPath ?? _resolveOracleScript();

  final String pythonExecutable;
  final String oracleScriptPath;

  /// Resolves the Python interpreter: `ORACLE_PYTHON` if set, otherwise
  /// `python3` from `PATH`. It must provide `numpy` and `scipy`.
  static String _resolvePython() {
    final envPy = Platform.environment['ORACLE_PYTHON'];
    if (envPy != null && envPy.trim().isNotEmpty) {
      return envPy.trim();
    }
    return 'python3';
  }

  /// Resolves the reference oracle script: `ORACLE_SCRIPT` if set, otherwise
  /// `tool/oracle/oracle.py` under the package root (`Directory.current`).
  static String _resolveOracleScript() {
    final envScript = Platform.environment['ORACLE_SCRIPT'];
    if (envScript != null && envScript.trim().isNotEmpty) {
      return envScript.trim();
    }
    final packageCandidate = p.join(
      Directory.current.path,
      'tool',
      'oracle',
      'oracle.py',
    );
    if (!File(packageCandidate).existsSync()) {
      throw StateError(
        'Unable to locate $packageCandidate (run `dart test` from the package '
        'root or set ORACLE_SCRIPT).',
      );
    }
    return packageCandidate;
  }

  /// Extracts a list of `double` values safely even when JSON contains ints.
  static List<double> extractDoubles(
    Map<String, Object?> response, [
    String key = 'output',
  ]) {
    final raw = response[key];
    if (raw is! List<Object?>) {
      throw OracleClientException(
        'Expected list for key "$key", got ${raw.runtimeType}',
      );
    }
    return List<double>.generate(
      raw.length,
      (i) => (raw[i]! as num).toDouble(),
      growable: false,
    );
  }

  /// Extracts a list of `int` values safely from an oracle JSON response.
  static List<int> extractInts(Map<String, Object?> response, String key) {
    final raw = response[key];
    if (raw is! List<Object?>) {
      throw OracleClientException(
        'Expected int list for key "$key", got ${raw.runtimeType}',
      );
    }
    return List<int>.generate(
      raw.length,
      (i) => (raw[i]! as num).toInt(),
      growable: false,
    );
  }

  Future<Map<String, Object?>> _invoke(Map<String, Object?> payload) async {
    final process = await Process.start(pythonExecutable, <String>[
      oracleScriptPath,
    ]);

    // Drain stdout and stderr concurrently before closing stdin/awaiting exit
    // to prevent pipe buffer deadlocks on large 3D/batched payloads.
    final stdoutFuture = process.stdout.transform(utf8.decoder).join();
    final stderrFuture = process.stderr.transform(utf8.decoder).join();

    try {
      process.stdin.write(jsonEncode(payload));
      await process.stdin.flush();
    } on IOException {
      // Child may exit early with a JSON error on stderr; read exit & stderr.
    } finally {
      try {
        await process.stdin.close();
      } on IOException {
        // Ignore broken pipe when child already terminated.
      }
    }

    final results = await Future.wait<Object>(<Future<Object>>[
      process.exitCode,
      stdoutFuture,
      stderrFuture,
    ]);
    final code = results[0] as int;
    final stdoutText = results[1] as String;
    final stderrText = results[2] as String;

    if (code != 0) {
      String message = 'Oracle exited with non-zero status';
      String? errorCode;
      String? op;
      int? batchIndex;
      final trimmedErr = stderrText.trim();
      if (trimmedErr.isNotEmpty) {
        try {
          final parsed = jsonDecode(trimmedErr);
          if (parsed is Map<String, Object?>) {
            if (parsed['error'] is String) {
              message = parsed['error']! as String;
            }
            if (parsed['code'] is String) {
              errorCode = parsed['code']! as String;
            }
            if (parsed['op'] is String) {
              op = parsed['op']! as String;
            }
            final idxRaw = parsed['batch_index'] ?? parsed['index'];
            if (idxRaw is num) {
              batchIndex = idxRaw.toInt();
            }
          }
        } on FormatException {
          message = trimmedErr;
        }
      }
      throw OracleClientException(
        message,
        exitCode: code,
        stderrOutput: trimmedErr,
        errorCode: errorCode,
        op: op,
        batchIndex: batchIndex,
      );
    }

    final Object? decoded;
    try {
      decoded = jsonDecode(stdoutText);
    } on FormatException catch (e) {
      throw OracleClientException(
        'Invalid JSON on oracle stdout: $e',
        exitCode: code,
        stderrOutput: stderrText.trim(),
      );
    }
    if (decoded is! Map<String, Object?>) {
      throw OracleClientException(
        'Expected JSON object on oracle stdout, got ${decoded.runtimeType}',
        exitCode: code,
        stderrOutput: stderrText.trim(),
      );
    }
    return decoded;
  }

  /// Executes a single request map against `oracle.py`.
  Future<Map<String, Object?>> runSingle(Map<String, Object?> request) =>
      _invoke(request);

  /// Executes a batch of requests in a single Python subprocess invocation.
  Future<List<Map<String, Object?>>> runBatch(
    List<Map<String, Object?>> requests,
  ) async {
    if (requests.isEmpty) {
      return const <Map<String, Object?>>[];
    }
    final response = await _invoke(<String, Object?>{'batch': requests});
    final rawResults = response['results'];
    if (rawResults is! List<Object?>) {
      throw OracleClientException(
        'Expected "results" list in batch response, got ${rawResults.runtimeType}',
      );
    }
    if (rawResults.length != requests.length) {
      throw OracleClientException(
        'Batch response length mismatch: expected ${requests.length}, '
        'got ${rawResults.length}',
      );
    }
    return List<Map<String, Object?>>.generate(
      rawResults.length,
      (i) => rawResults[i]! as Map<String, Object?>,
      growable: false,
    );
  }

  Future<List<double>> fftC2c({
    required String dtype,
    required List<int> shape,
    required String direction,
    required List<double> data,
  }) async {
    final res = await runSingle(
      OracleRequest.fftC2c(
        dtype: dtype,
        shape: shape,
        direction: direction,
        data: data,
      ),
    );
    return extractDoubles(res);
  }

  Future<R2cOracleResult> fftR2c({
    required String dtype,
    required List<int> shape,
    required List<double> data,
  }) async {
    final res = await runSingle(
      OracleRequest.fftR2c(dtype: dtype, shape: shape, data: data),
    );
    return R2cOracleResult(
      output: extractDoubles(res),
      outShape: extractInts(res, 'out_shape'),
    );
  }

  Future<List<double>> fftC2r({
    required String dtype,
    required List<int> shape,
    required List<double> data,
  }) async {
    final res = await runSingle(
      OracleRequest.fftC2r(dtype: dtype, shape: shape, data: data),
    );
    return extractDoubles(res);
  }

  Future<List<double>> fftR2r({
    required String dtype,
    required List<int> shape,
    required List<String> kinds,
    required List<double> data,
  }) async {
    final res = await runSingle(
      OracleRequest.fftR2r(
        dtype: dtype,
        shape: shape,
        kinds: kinds,
        data: data,
      ),
    );
    return extractDoubles(res);
  }

  Future<List<double>> fftManyC2c({
    required String dtype,
    required List<int> shape,
    required int howmany,
    required String direction,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
  }) async {
    final res = await runSingle(
      OracleRequest.fftManyC2c(
        dtype: dtype,
        shape: shape,
        howmany: howmany,
        direction: direction,
        data: data,
        istride: istride,
        ostride: ostride,
        idist: idist,
        odist: odist,
        inembed: inembed,
        onembed: onembed,
      ),
    );
    return extractDoubles(res);
  }

  Future<List<double>> fftManyR2c({
    required String dtype,
    required List<int> shape,
    required int howmany,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
    bool inPlace = false,
  }) async {
    final res = await runSingle(
      OracleRequest.fftManyR2c(
        dtype: dtype,
        shape: shape,
        howmany: howmany,
        data: data,
        istride: istride,
        ostride: ostride,
        idist: idist,
        odist: odist,
        inembed: inembed,
        onembed: onembed,
        inPlace: inPlace,
      ),
    );
    return extractDoubles(res);
  }

  Future<List<double>> fftManyC2r({
    required String dtype,
    required List<int> shape,
    required int howmany,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
    bool inPlace = false,
  }) async {
    final res = await runSingle(
      OracleRequest.fftManyC2r(
        dtype: dtype,
        shape: shape,
        howmany: howmany,
        data: data,
        istride: istride,
        ostride: ostride,
        idist: idist,
        odist: odist,
        inembed: inembed,
        onembed: onembed,
        inPlace: inPlace,
      ),
    );
    return extractDoubles(res);
  }

  Future<List<double>> fftManyR2r({
    required String dtype,
    required List<int> shape,
    required List<String> kinds,
    required int howmany,
    required List<double> data,
    int istride = 1,
    int ostride = 1,
    int? idist,
    int? odist,
    List<int>? inembed,
    List<int>? onembed,
  }) async {
    final res = await runSingle(
      OracleRequest.fftManyR2r(
        dtype: dtype,
        shape: shape,
        kinds: kinds,
        howmany: howmany,
        data: data,
        istride: istride,
        ostride: ostride,
        idist: idist,
        odist: odist,
        inembed: inembed,
        onembed: onembed,
      ),
    );
    return extractDoubles(res);
  }
}
