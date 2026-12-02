/*
 * Smoke test for prebuilt FFTW3 shared libraries produced by
 * .github/workflows/artifacts-build.yml.
 *
 * Usage: fftw_smoke <path-to-shared-library>
 *
 * Compile with -DSMOKE_FLOAT to test a single-precision (fftwf_*) library,
 * otherwise a double-precision (fftw_*) library is expected.
 *
 * The library is loaded at runtime (dlopen / LoadLibrary) exactly like the
 * Dart FFI bindings do, so this also validates that the threads API
 * (fftw_make_planner_thread_safe, fftw_init_threads, ...) is exported from the
 * SAME library as the rest of the API (combined threads build).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <windows.h>
typedef HMODULE lib_handle;
static lib_handle open_lib(const char *path) { return LoadLibraryA(path); }
static void *find_sym(lib_handle h, const char *name) {
  return (void *)GetProcAddress(h, name);
}
#else
#include <dlfcn.h>
typedef void *lib_handle;
static lib_handle open_lib(const char *path) {
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
static void *find_sym(lib_handle h, const char *name) { return dlsym(h, name); }
#endif

#ifdef SMOKE_FLOAT
typedef float real;
#define PREFIX "fftwf_"
#define TOL 1e-3
#else
typedef double real;
#define PREFIX "fftw_"
#define TOL 1e-9
#endif

typedef real cplx[2];
typedef void *plan;

#define FFTW_ESTIMATE (1U << 6)
#define FFTW_FORWARD (-1)
#define FFTW_BACKWARD (+1)

static lib_handle lib;
static int failures = 0;

static void *must(const char *suffix) {
  char name[128];
  snprintf(name, sizeof(name), "%s%s", PREFIX, suffix);
  void *p = find_sym(lib, name);
  if (!p) {
    fprintf(stderr, "FAIL: missing exported symbol %s\n", name);
    exit(2);
  }
  return p;
}

static void check(int ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  } else {
    printf("ok: %s\n", what);
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <library>\n", argv[0]);
    return 64;
  }
  lib = open_lib(argv[1]);
  if (!lib) {
#if defined(_WIN32)
    fprintf(stderr, "FAIL: LoadLibrary(%s) error %lu\n", argv[1],
            (unsigned long)GetLastError());
#else
    fprintf(stderr, "FAIL: dlopen(%s): %s\n", argv[1], dlerror());
#endif
    return 2;
  }

  void (*make_planner_thread_safe)(void) =
      (void (*)(void))must("make_planner_thread_safe");
  int (*init_threads)(void) = (int (*)(void))must("init_threads");
  void (*plan_with_nthreads)(int) = (void (*)(int))must("plan_with_nthreads");
  void (*cleanup_threads)(void) = (void (*)(void))must("cleanup_threads");
  void *(*fmalloc)(size_t) = (void *(*)(size_t))must("malloc");
  void (*ffree)(void *) = (void (*)(void *))must("free");
  plan (*plan_r2c)(int, real *, cplx *, unsigned) =
      (plan(*)(int, real *, cplx *, unsigned))must("plan_dft_r2c_1d");
  plan (*plan_c2r)(int, cplx *, real *, unsigned) =
      (plan(*)(int, cplx *, real *, unsigned))must("plan_dft_c2r_1d");
  plan (*plan_dft)(int, cplx *, cplx *, int, unsigned) =
      (plan(*)(int, cplx *, cplx *, int, unsigned))must("plan_dft_1d");
  void (*execute)(plan) = (void (*)(plan))must("execute");
  void (*destroy_plan)(plan) = (void (*)(plan))must("destroy_plan");

  make_planner_thread_safe();
  check(init_threads() != 0, PREFIX "init_threads");
  plan_with_nthreads(2);

  /* Real-to-complex round trip: x[i] = 0.5 + cos(2*pi*3*i/n). */
  const int n = 64;
  real *in = (real *)fmalloc(sizeof(real) * n);
  cplx *out = (cplx *)fmalloc(sizeof(cplx) * (n / 2 + 1));
  real *back = (real *)fmalloc(sizeof(real) * n);
  const double pi = 3.14159265358979323846;
  plan pf = plan_r2c(n, in, out, FFTW_ESTIMATE);
  plan pb = plan_c2r(n, out, back, FFTW_ESTIMATE);
  check(pf != NULL && pb != NULL, "plan r2c/c2r");
  for (int i = 0; i < n; i++) {
    in[i] = (real)(0.5 + cos(2.0 * pi * 3.0 * i / n));
  }
  execute(pf);
  double err = 0.0;
  for (int k = 0; k <= n / 2; k++) {
    double er = (k == 0) ? 0.5 * n : (k == 3 ? 0.5 * n : 0.0);
    err = fmax(err, fabs(out[k][0] - er));
    err = fmax(err, fabs(out[k][1]));
  }
  check(err < TOL * n, "r2c spectrum");
  execute(pb);
  err = 0.0;
  for (int i = 0; i < n; i++) {
    err = fmax(err, fabs(back[i] / n - in[i]));
  }
  check(err < TOL, "c2r inverse round trip");
  destroy_plan(pf);
  destroy_plan(pb);

  /* Multi-threaded complex transform big enough to engage threads. */
  const int m = 1 << 16;
  cplx *a = (cplx *)fmalloc(sizeof(cplx) * m);
  cplx *b = (cplx *)fmalloc(sizeof(cplx) * m);
  plan pc = plan_dft(m, a, b, FFTW_FORWARD, FFTW_ESTIMATE);
  plan pci = plan_dft(m, b, a, FFTW_BACKWARD, FFTW_ESTIMATE);
  check(pc != NULL && pci != NULL, "plan complex dft (2 threads)");
  for (int i = 0; i < m; i++) {
    a[i][0] = (real)((i % 7) - 3);
    a[i][1] = (real)((i % 5) - 2);
  }
  execute(pc);
  execute(pci);
  err = 0.0;
  for (int i = 0; i < m; i++) {
    err = fmax(err, fabs(a[i][0] / m - ((i % 7) - 3)));
    err = fmax(err, fabs(a[i][1] / m - ((i % 5) - 2)));
  }
  check(err < TOL * 10, "complex dft round trip (2 threads)");
  destroy_plan(pc);
  destroy_plan(pci);

  ffree(in);
  ffree(out);
  ffree(back);
  ffree(a);
  ffree(b);
  cleanup_threads();

  if (failures) {
    fprintf(stderr, "%d smoke check(s) failed for %s\n", failures, argv[1]);
    return 1;
  }
  printf("PASS: %s\n", argv[1]);
  return 0;
}
