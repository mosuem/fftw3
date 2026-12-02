// ignore_for_file: constant_identifier_names

/// Raw `ffigen`-generated `@Native` FFI bindings for FFTW3 double (`fftw_*`)
/// and single (`fftwf_*`) precision libraries.
library;

import 'src/bindings/fftw3_double_bindings.g.dart'
    show fftw_r2r_kind_do_not_use_me;

export 'src/bindings/fftw3_double_bindings.g.dart';
export 'src/bindings/fftw3_float_bindings.g.dart'
    hide fftw_r2r_kind_do_not_use_me;
export 'src/bindings/fftw_types.dart';

/// Half-complex real-to-real transform (`FFTW_R2HC`).
const int FFTW_R2HC = fftw_r2r_kind_do_not_use_me.FFTW_R2HC;

/// Inverse half-complex real-to-real transform (`FFTW_HC2R`).
const int FFTW_HC2R = fftw_r2r_kind_do_not_use_me.FFTW_HC2R;

/// Discrete Hartley transform (`FFTW_DHT`).
const int FFTW_DHT = fftw_r2r_kind_do_not_use_me.FFTW_DHT;

/// DCT-I (`FFTW_REDFT00`).
const int FFTW_REDFT00 = fftw_r2r_kind_do_not_use_me.FFTW_REDFT00;

/// DCT-III (`FFTW_REDFT01`).
const int FFTW_REDFT01 = fftw_r2r_kind_do_not_use_me.FFTW_REDFT01;

/// DCT-II (`FFTW_REDFT10`).
const int FFTW_REDFT10 = fftw_r2r_kind_do_not_use_me.FFTW_REDFT10;

/// DCT-IV (`FFTW_REDFT11`).
const int FFTW_REDFT11 = fftw_r2r_kind_do_not_use_me.FFTW_REDFT11;

/// DST-I (`FFTW_RODFT00`).
const int FFTW_RODFT00 = fftw_r2r_kind_do_not_use_me.FFTW_RODFT00;

/// DST-III (`FFTW_RODFT01`).
const int FFTW_RODFT01 = fftw_r2r_kind_do_not_use_me.FFTW_RODFT01;

/// DST-II (`FFTW_RODFT10`).
const int FFTW_RODFT10 = fftw_r2r_kind_do_not_use_me.FFTW_RODFT10;

/// DST-IV (`FFTW_RODFT11`).
const int FFTW_RODFT11 = fftw_r2r_kind_do_not_use_me.FFTW_RODFT11;
