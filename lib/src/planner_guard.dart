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
