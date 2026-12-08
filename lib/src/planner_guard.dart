import 'dart:ffi' as ffi;

import 'package:ffi/ffi.dart';

import 'bindings/fftw3_double_bindings.g.dart' as dfftw;
import 'bindings/fftw3_float_bindings.g.dart' as sfftw;

bool _doublePlannerThreadSafeInitialized = false;
bool _floatPlannerThreadSafeInitialized = false;

/// Ensures FFTW3 double-precision (`fftw_`) and single-precision (`fftwf_`)
/// planner mutexes are initialized for concurrent multi-isolate use.
///
/// Safe to call repeatedly across isolates. Does not invoke `fftw_cleanup()`
/// so live [NativeFinalizer] instances are never invalidated while isolates exit.
void ensurePlannerThreadSafe() {
  ensureDoublePlannerThreadSafe();
  ensureFloatPlannerThreadSafe();
}

/// Ensures the double-precision (`fftw_`) planner mutex is initialized.
///
/// The plans of each precision only initialize their own planner, so that an
/// application using one precision doesn't use the library of the other one,
/// which the link hook then leaves out.
void ensureDoublePlannerThreadSafe() {
  if (_doublePlannerThreadSafeInitialized) {
    return;
  }
  dfftw.fftw_make_planner_thread_safe();
  _doublePlannerThreadSafeInitialized = true;
}

/// Ensures the single-precision (`fftwf_`) planner mutex is initialized.
///
/// See [ensureDoublePlannerThreadSafe].
void ensureFloatPlannerThreadSafe() {
  if (_floatPlannerThreadSafeInitialized) {
    return;
  }
  sfftw.fftwf_make_planner_thread_safe();
  _floatPlannerThreadSafeInitialized = true;
}

void _checkThreads(int threads) {
  if (threads < 1) {
    throw ArgumentError.value(threads, 'threads', 'Must be at least 1.');
  }
}

/// Sets the number of threads of the plans created afterwards in double
/// precision.
///
/// `fftw_plan_with_nthreads` calls `fftw_cleanup` if the threads are not
/// initialized yet, which would invalidate the existing plans. Initializing
/// them first with `fftw_init_threads`, which is idempotent, avoids that. Only
/// done here, so that applications which never use threads do not keep the
/// threaded solvers in the linked library.
void setDoublePlannerThreads(int threads) {
  _checkThreads(threads);
  ensureDoublePlannerThreadSafe();
  if (dfftw.fftw_init_threads() == 0) {
    throw StateError('fftw_init_threads failed.');
  }
  dfftw.fftw_plan_with_nthreads(threads);
}

/// Sets the number of threads of the plans created afterwards in single
/// precision.
///
/// See [setDoublePlannerThreads].
void setFloatPlannerThreads(int threads) {
  _checkThreads(threads);
  ensureFloatPlannerThreadSafe();
  if (sfftw.fftwf_init_threads() == 0) {
    throw StateError('fftwf_init_threads failed.');
  }
  sfftw.fftwf_plan_with_nthreads(threads);
}

/// The number of threads of the plans created afterwards in double precision.
int doublePlannerThreads() => dfftw.fftw_planner_nthreads();

/// The number of threads of the plans created afterwards in single precision.
int floatPlannerThreads() => sfftw.fftwf_planner_nthreads();

typedef _WriteChar = ffi.Void Function(ffi.Char, ffi.Pointer<ffi.Void>);

/// Collects the characters FFTW writes through a `write_char` callback.
///
/// This uses `fftw_export_wisdom` rather than `fftw_export_wisdom_to_string`,
/// as the latter returns memory from the C runtime of the FFTW library, which
/// is not necessarily the one Dart's `free` uses (for example on Windows).
String _exportWisdom(
  void Function(ffi.Pointer<ffi.NativeFunction<_WriteChar>> writeChar) export,
) {
  final chars = <int>[];
  final callable = ffi.NativeCallable<_WriteChar>.isolateLocal(
    (int char, ffi.Pointer<ffi.Void> _) => chars.add(char & 0xff),
  );
  try {
    export(callable.nativeFunction);
  } finally {
    callable.close();
  }
  return String.fromCharCodes(chars);
}

bool _importWisdom(String wisdom, int Function(ffi.Pointer<ffi.Char>) import) {
  final string = wisdom.toNativeUtf8();
  try {
    return import(string.cast()) != 0;
  } finally {
    malloc.free(string);
  }
}

/// Exports the accumulated double precision wisdom.
String exportDoubleWisdom() => _exportWisdom(
  (writeChar) => dfftw.fftw_export_wisdom(writeChar, ffi.nullptr),
);

/// Exports the accumulated single precision wisdom.
String exportFloatWisdom() => _exportWisdom(
  (writeChar) => sfftw.fftwf_export_wisdom(writeChar, ffi.nullptr),
);

/// Adds [wisdom] to the double precision wisdom, returns whether it could be
/// read.
bool importDoubleWisdom(String wisdom) => _importWisdom(
  wisdom,
  (string) => dfftw.fftw_import_wisdom_from_string(string),
);

/// Adds [wisdom] to the single precision wisdom, returns whether it could be
/// read.
bool importFloatWisdom(String wisdom) => _importWisdom(
  wisdom,
  (string) => sfftw.fftwf_import_wisdom_from_string(string),
);

/// Forgets the accumulated double precision wisdom.
void forgetDoubleWisdom() => dfftw.fftw_forget_wisdom();

/// Forgets the accumulated single precision wisdom.
void forgetFloatWisdom() => sfftw.fftwf_forget_wisdom();
