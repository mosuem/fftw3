import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'bindings/fftw3_double_bindings.g.dart' as dfftw;
import 'bindings/fftw3_float_bindings.g.dart' as sfftw;

/// SIMD-aligned double-precision (`f64`) native buffer allocated via
/// `fftw_alloc_real` / `fftw_alloc_complex` and reclaimed deterministically via
/// [dispose] or [ffi.NativeFinalizer] using `fftw_free`.
final class AlignedBuffer implements ffi.Finalizable {
  /// Allocates a zero-initialized SIMD-aligned buffer of [length] `double`s.
  ///
  /// Throws [ArgumentError] if [length] is less than or equal to 0.
  factory AlignedBuffer(int length) {
    if (length <= 0) {
      throw ArgumentError.value(length, 'length', 'Must be positive.');
    }
    final ptr = dfftw.fftw_alloc_real(length);
    if (ptr == ffi.nullptr) {
      throw StateError('fftw_alloc_real($length) returned nullptr.');
    }
    ptr.asTypedList(length).fillRange(0, length, 0.0);
    return AlignedBuffer._(ptr, length);
  }

  /// Allocates a zero-initialized SIMD-aligned buffer for [complexLength]
  /// complex `f64` numbers (`2 * complexLength` interleaved `double`s).
  ///
  /// Throws [ArgumentError] if [complexLength] is less than or equal to 0.
  factory AlignedBuffer.complex(int complexLength) {
    if (complexLength <= 0) {
      throw ArgumentError.value(
        complexLength,
        'complexLength',
        'Must be positive.',
      );
    }
    final ptr = dfftw.fftw_alloc_complex(complexLength).cast<ffi.Double>();
    if (ptr == ffi.nullptr) {
      throw StateError('fftw_alloc_complex($complexLength) returned nullptr.');
    }
    final scalarLength = complexLength * 2;
    ptr.asTypedList(scalarLength).fillRange(0, scalarLength, 0.0);
    return AlignedBuffer._(ptr, scalarLength);
  }

  /// Allocates a SIMD-aligned buffer initialized from an independent copy of
  /// [data].
  ///
  /// Throws [ArgumentError] if [data] is empty.
  factory AlignedBuffer.fromList(Float64List data) {
    if (data.isEmpty) {
      throw ArgumentError.value(data.length, 'data', 'Must not be empty.');
    }
    final ptr = dfftw.fftw_alloc_real(data.length);
    if (ptr == ffi.nullptr) {
      throw StateError('fftw_alloc_real(${data.length}) returned nullptr.');
    }
    ptr.asTypedList(data.length).setRange(0, data.length, data);
    return AlignedBuffer._(ptr, data.length);
  }

  AlignedBuffer._(this._pointer, this.length) {
    _finalizer.attach(
      this,
      _pointer.cast<ffi.Void>(),
      detach: this,
      externalSize: length * ffi.sizeOf<ffi.Double>(),
    );
  }

  static final ffi.NativeFinalizer _finalizer = ffi.NativeFinalizer(
    ffi.Native.addressOf<ffi.NativeFinalizerFunction>(dfftw.fftw_free),
  );

  final ffi.Pointer<ffi.Double> _pointer;
  bool _disposed = false;

  /// Number of `double` scalars in this buffer.
  final int length;

  /// Whether [dispose] has already been called.
  bool get isDisposed => _disposed;

  /// Underlying SIMD-aligned native pointer.
  ///
  /// Throws [StateError] after [dispose].
  ffi.Pointer<ffi.Double> get pointer {
    _ensureNotDisposed();
    return _pointer;
  }

  /// Returns a live zero-copy [Float64List] view backed by this buffer.
  ///
  /// Throws [StateError] after [dispose].
  Float64List asTypedList() {
    _ensureNotDisposed();
    return _pointer.asTypedList(length);
  }

  /// Returns an independent [Float64List] copy of the current buffer contents.
  ///
  /// Throws [StateError] after [dispose].
  Float64List toList() {
    _ensureNotDisposed();
    return Float64List.fromList(_pointer.asTypedList(length));
  }

  /// Copies all elements from [source] into this buffer.
  ///
  /// Throws [StateError] after [dispose] and [ArgumentError] if [source] does
  /// not match [length].
  void copyFrom(Float64List source) {
    _ensureNotDisposed();
    if (source.length != length) {
      throw ArgumentError.value(
        source.length,
        'source',
        'Expected length $length, got ${source.length}.',
      );
    }
    _pointer.asTypedList(length).setRange(0, length, source);
  }

  /// Zero-fills all scalars in this buffer.
  ///
  /// Throws [StateError] after [dispose].
  void zero() {
    _ensureNotDisposed();
    _pointer.asTypedList(length).fillRange(0, length, 0.0);
  }

  /// Releases the underlying FFTW native allocation immediately (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _finalizer.detach(this);
    dfftw.fftw_free(_pointer.cast<ffi.Void>());
  }

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('AlignedBuffer has already been disposed.');
    }
  }
}

/// SIMD-aligned single-precision (`f32`) native buffer allocated via
/// `fftwf_alloc_real` / `fftwf_alloc_complex` and reclaimed via [dispose] or
/// [ffi.NativeFinalizer] using `fftwf_free`.
final class AlignedBufferF32 implements ffi.Finalizable {
  /// Allocates a zero-initialized SIMD-aligned buffer of [length] `float`s.
  ///
  /// Throws [ArgumentError] if [length] is less than or equal to 0.
  factory AlignedBufferF32(int length) {
    if (length <= 0) {
      throw ArgumentError.value(length, 'length', 'Must be positive.');
    }
    final ptr = sfftw.fftwf_alloc_real(length);
    if (ptr == ffi.nullptr) {
      throw StateError('fftwf_alloc_real($length) returned nullptr.');
    }
    ptr.asTypedList(length).fillRange(0, length, 0.0);
    return AlignedBufferF32._(ptr, length);
  }

  /// Allocates a zero-initialized SIMD-aligned buffer for [complexLength]
  /// complex `f32` numbers (`2 * complexLength` interleaved `float`s).
  ///
  /// Throws [ArgumentError] if [complexLength] is less than or equal to 0.
  factory AlignedBufferF32.complex(int complexLength) {
    if (complexLength <= 0) {
      throw ArgumentError.value(
        complexLength,
        'complexLength',
        'Must be positive.',
      );
    }
    final ptr = sfftw.fftwf_alloc_complex(complexLength).cast<ffi.Float>();
    if (ptr == ffi.nullptr) {
      throw StateError('fftwf_alloc_complex($complexLength) returned nullptr.');
    }
    final scalarLength = complexLength * 2;
    ptr.asTypedList(scalarLength).fillRange(0, scalarLength, 0.0);
    return AlignedBufferF32._(ptr, scalarLength);
  }

  /// Allocates a SIMD-aligned buffer initialized from an independent copy of
  /// [data].
  ///
  /// Throws [ArgumentError] if [data] is empty.
  factory AlignedBufferF32.fromList(Float32List data) {
    if (data.isEmpty) {
      throw ArgumentError.value(data.length, 'data', 'Must not be empty.');
    }
    final ptr = sfftw.fftwf_alloc_real(data.length);
    if (ptr == ffi.nullptr) {
      throw StateError('fftwf_alloc_real(${data.length}) returned nullptr.');
    }
    ptr.asTypedList(data.length).setRange(0, data.length, data);
    return AlignedBufferF32._(ptr, data.length);
  }

  AlignedBufferF32._(this._pointer, this.length) {
    _finalizer.attach(
      this,
      _pointer.cast<ffi.Void>(),
      detach: this,
      externalSize: length * ffi.sizeOf<ffi.Float>(),
    );
  }

  static final ffi.NativeFinalizer _finalizer = ffi.NativeFinalizer(
    ffi.Native.addressOf<ffi.NativeFinalizerFunction>(sfftw.fftwf_free),
  );

  final ffi.Pointer<ffi.Float> _pointer;
  bool _disposed = false;

  /// Number of `float` scalars in this buffer.
  final int length;

  /// Whether [dispose] has already been called.
  bool get isDisposed => _disposed;

  /// Underlying SIMD-aligned native pointer.
  ///
  /// Throws [StateError] after [dispose].
  ffi.Pointer<ffi.Float> get pointer {
    _ensureNotDisposed();
    return _pointer;
  }

  /// Returns a live zero-copy [Float32List] view backed by this buffer.
  ///
  /// Throws [StateError] after [dispose].
  Float32List asTypedList() {
    _ensureNotDisposed();
    return _pointer.asTypedList(length);
  }

  /// Returns an independent [Float32List] copy of the current buffer contents.
  ///
  /// Throws [StateError] after [dispose].
  Float32List toList() {
    _ensureNotDisposed();
    return Float32List.fromList(_pointer.asTypedList(length));
  }

  /// Copies all elements from [source] into this buffer.
  ///
  /// Throws [StateError] after [dispose] and [ArgumentError] if [source] does
  /// not match [length].
  void copyFrom(Float32List source) {
    _ensureNotDisposed();
    if (source.length != length) {
      throw ArgumentError.value(
        source.length,
        'source',
        'Expected length $length, got ${source.length}.',
      );
    }
    _pointer.asTypedList(length).setRange(0, length, source);
  }

  /// Zero-fills all scalars in this buffer.
  ///
  /// Throws [StateError] after [dispose].
  void zero() {
    _ensureNotDisposed();
    _pointer.asTypedList(length).fillRange(0, length, 0.0);
  }

  /// Releases the underlying FFTW native allocation immediately (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _finalizer.detach(this);
    sfftw.fftwf_free(_pointer.cast<ffi.Void>());
  }

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('AlignedBufferF32 has already been disposed.');
    }
  }
}
