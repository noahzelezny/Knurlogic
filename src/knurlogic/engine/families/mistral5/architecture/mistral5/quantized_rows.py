"""Affine quantized products of a few vectors in one pass over the weights,
each with the bits it has alone.

MLX sums a lone vector with `qmv_fast` (kernels/quantized.h) and several with
kernels that add in another order, so a verify's last bits would differ from
single-token decode's. Giving each vector its own `qmv_fast` (`gather_qmm`
with a row each) keeps the bits but reads the matrix once per vector: on
Flash's 6-bit trunk a pass of four tokens cost 2.8 times one on an M4 Max.
Here each SIMD group walks its rows once and carries every vector through
qmv_fast's own steps: the same packs a lane, the same terms in the same order,
the same reduction. On that machine 1 to 4 vectors through a 7168 x 5632
6-bit matrix take 0.075, 0.076, 0.084 and 0.123 ms; a row each, 0.074, 0.121,
0.167 and 0.213.
"""

import mlx.core as mx

#: vectors a pass carries
VECTORS = 4
#: matrix rows a SIMD group walks. Rows are independent, so this moves speed
#: only: with four, the weights of a step no longer fit in registers.
ROWS = 2

# load_vector and qdot of mlx 0.32.3's kernels/quantized.h (MIT), for the
# widths below, cut in two: `unpack` gives a lane's weights as qdot's factors
# (a 6-bit value over two bytes is two of them), once for all vectors, and
# `load_lane` a vector's inputs, one beside each factor.
_HEADER = """
template <int BITS, int PV, typename T>
inline float load_lane(const device T* x, thread float* o) {
  float sum = 0;
  if (BITS == 8) {
    for (int i = 0; i < PV; i++) { sum += x[i]; o[i] = x[i]; }
  } else if (BITS == 6) {
    for (int i = 0; i < PV / 4; i++) {
      const device T* a = x + 4 * i;
      thread float* p = o + 6 * i;
      sum += a[0] + a[1] + a[2] + a[3];
      p[0] = a[0];
      p[1] = a[1] / 64.0f;
      p[2] = p[1] * 256.0f;
      p[3] = a[2] / 16.0f;
      p[4] = p[3] * 256.0f;
      p[5] = a[3] / 4.0f;
    }
  } else {
    for (int i = 0; i < PV; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      o[i] = x[i];
      o[i + 1] = x[i + 1] / 16.0f;
      o[i + 2] = x[i + 2] / 256.0f;
      o[i + 3] = x[i + 3] / 4096.0f;
    }
  }
  return sum;
}

template <int BITS, int PV>
inline void unpack(const device uint8_t* w, thread float* f) {
  if (BITS == 8) {
    for (int i = 0; i < PV; i++) f[i] = w[i];
  } else if (BITS == 6) {
    for (int i = 0; i < PV / 4; i++) {
      const device uint8_t* b = w + 3 * i;
      thread float* p = f + 6 * i;
      p[0] = b[0] & 0x3f;
      p[1] = b[0] & 0xc0;
      p[2] = b[1] & 0x0f;
      p[3] = b[1] & 0xf0;
      p[4] = b[2] & 0x03;
      p[5] = b[2] & 0xfc;
    }
  } else {
    const device uint16_t* p = (const device uint16_t*)w;
    for (int i = 0; i < PV / 4; i++) {
      f[4 * i] = p[i] & 0x000f;
      f[4 * i + 1] = p[i] & 0x00f0;
      f[4 * i + 2] = p[i] & 0x0f00;
      f[4 * i + 3] = p[i] & 0xf000;
    }
  }
}

template <int BITS, int F>
inline float dot_lane(const thread float* f, const thread float* x) {
  float acc = 0;
  if (BITS == 4) {
    for (int i = 0; i < F; i += 4)
      acc += (x[i] * f[i] + x[i + 1] * f[i + 1] + x[i + 2] * f[i + 2] +
              x[i + 3] * f[i + 3]);
  } else {
    for (int i = 0; i < F; i++) acc += f[i] * x[i];
  }
  return acc;
}
"""

_SOURCE = """
    constexpr int PV = BITS == 4 ? 16 : 8;            // inputs a lane
    constexpr int F = BITS == 6 ? PV / 4 * 6 : PV;    // factors a lane
    constexpr int STEP = PV * 32;
    constexpr int ROW_BYTES = K * BITS / 8;
    constexpr int ROW_GROUPS = K / GROUP;
    uint lane = thread_index_in_simdgroup;
    int row0 = (threadgroup_position_in_grid.y * 2
                + simdgroup_index_in_threadgroup) * ROWS;
    const device uint8_t* wp =
        (const device uint8_t*)w + row0 * ROW_BYTES + lane * (PV * BITS / 8);
    int g = row0 * ROW_GROUPS + lane / (GROUP / PV);
    const device auto* xp = x + lane * PV;
    float acc[V][ROWS];
    for (int v = 0; v < V; v++)
        for (int r = 0; r < ROWS; r++) acc[v][r] = 0;
    for (int k = 0; k < K; k += STEP) {
        float f[ROWS][F], s[ROWS], b[ROWS], in[F];
        for (int r = 0; r < ROWS; r++) {
            unpack<BITS, PV>(wp + r * ROW_BYTES, f[r]);
            s[r] = scales[g + r * ROW_GROUPS];
            b[r] = biases[g + r * ROW_GROUPS];
        }
        for (int v = 0; v < V; v++) {
            float sum = load_lane<BITS, PV>(xp + v * K, in);
            for (int r = 0; r < ROWS; r++)
                acc[v][r] += s[r] * dot_lane<BITS, F>(f[r], in) + sum * b[r];
        }
        wp += STEP * BITS / 8;
        g += STEP / GROUP;
        xp += STEP;
    }
    for (int v = 0; v < V; v++)
        for (int r = 0; r < ROWS; r++) {
            float y = simd_sum(acc[v][r]);
            if (lane == 0) out[v * N + row0 + r] = static_cast<T>(y);
        }
"""

_kernel = (
    mx.fast.metal_kernel(
        name="mistral5_quantized_rows",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
    )
    if mx.metal.is_available()
    else None
)


def quantized_rows(x, w, scales, biases, group_size, bits):
    """x [R, K] times the packed `w` [N, *], or None where MLX's lone vector
    does not take the kernel this repeats (the caller has the slower way)."""
    r, k = x.shape
    n = w.shape[0]
    step = 512 if bits == 4 else 256        # qmv_fast_k_alignment
    if (
        _kernel is None
        or mx.default_device() != mx.gpu
        or biases is None
        or bits not in (4, 6, 8)
        or group_size not in (32, 64)
        or n % 8
        or k % step
    ):
        return None
    dtype = mx.result_type(x, scales, biases)
    x, scales, biases = (a.astype(dtype) for a in (x, scales, biases))
    out = [
        _kernel(
            inputs=[part, w, scales, biases],
            template=[("T", dtype), ("V", part.shape[0]), ("K", k), ("N", n),
                      ("GROUP", group_size), ("BITS", bits),
                      ("ROWS", ROWS)],
            grid=(32, n // ROWS, 1),
            threadgroup=(32, 2, 1),
            output_shapes=[(part.shape[0], n)],
            output_dtypes=[dtype],
        )[0]
        for part in (x[i : i + VECTORS] for i in range(0, r, VECTORS))
    ]
    return out[0] if len(out) == 1 else mx.concatenate(out)
