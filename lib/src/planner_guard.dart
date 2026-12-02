import 'bindings/fftw3_double_bindings.g.dart' as dfftw;
import 'bindings/fftw3_float_bindings.g.dart' as sfftw;

bool _plannerThreadSafeInitialized = false;

/// Ensures FFTW3 double-precision (`fftw_`) and single-precision (`fftwf_`)
/// planner mutexes are initialized for concurrent multi-isolate use.
///
/// Safe to call repeatedly across isolates. Does not invoke `fftw_cleanup()`
/// so live [NativeFinalizer] instances are never invalidated while isolates exit.
void ensurePlannerThreadSafe() {
  if (_plannerThreadSafeInitialized) {
    return;
  }
  dfftw.fftw_make_planner_thread_safe();
  sfftw.fftwf_make_planner_thread_safe();
  _plannerThreadSafeInitialized = true;
}
