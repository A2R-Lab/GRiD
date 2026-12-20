"""Configuration-coordinate pullbacks for the tracking preset's tangent derivatives."""


def emit_tracking_chart(gen):
    # Each block contributes to disjoint tangent rows. Value needs a reduction,
    # so one thread assembles it; derivative blocks can be assigned independently.
    src = r"""
// ORDER 0 adds the scalar, 1 adds its tangent gradient, 2 adds the tracking
// Gauss-Newton matrix and the exact pullback of the scalar bound barriers.
// The input position bounds remain on stored coordinates. Quaternion
// component bounds are representation dependent; use unbounded sides when
// the physical constraint is invariant under quaternion sign.
template<class T, int ORDER>
__device__ inline void tracking_chart_terms(
    T *out, const T *x, const T *target, const T *weight,
    const T *lower, const T *upper, T mu) {
    const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int threads = blockDim.x * blockDim.y * blockDim.z;
    if constexpr (ORDER == 0) { if (tid != 0) return; }
    constexpr int nv = grid::NUM_VEL, nq = grid::NUM_POS, nx = 2 * nv;
    for (int k = ORDER == 0 ? 0 : tid; ; k += ORDER == 0 ? 1 : threads) {
        int qs, vs, npos, n;
        T error[6], J[36];
        if (!grid::configuration_detail::tracking_block<ORDER != 0>(
                k, target, x, qs, vs, npos, n, error, J)) break;
        const T *q = x + qs;
        for (int i = 0; i < n; ++i) {
            const int vi = vs + i;
            const T velocity_error = x[nq + vi] - target[nq + vi];
            if constexpr (ORDER == 0) {
                out[0] += T(0.5) * (weight[vi] * error[i] * error[i]
                        + weight[nv+vi] * velocity_error * velocity_error);
            } else if constexpr (ORDER == 1) {
                for (int r = 0; r < n; ++r)
                    out[vi] += J[i*n+r] * weight[vs+r] * error[r];
                out[nv+vi] += weight[nv+vi] * velocity_error;
            } else {
                // One owner per chart block. Add the same increment to each
                // destination independently, including when out already has costs.
                for (int j = 0; j <= i; ++j) {
                    T h = T(0);
                    for (int r = 0; r < n; ++r)
                        h += J[i*n+r] * weight[vs+r] * J[j*n+r];
                    out[(vs+j)*nx+vi] += h;
                    if (i != j) out[vi*nx+vs+j] += h;
                }
                out[(nv+vi)*(nx+1)] += weight[nv+vi];
            }
        }
        if (mu == T(0)) continue;
        // Right retraction: quaternion = q * exp(w), translation =
        // p + R V(w) v. At zero V(w) v = v + (w x v)/2 + O(||delta||^3).
        T R[9];
        if (n == 6 && ORDER != 0) grid::glass::thread::quat_to_rot<T>(q+3, R);
        for (int a = 0; a < npos; ++a) {
            const T lo = lower[qs+a], hi = upper[qs+a];
            if (!isfinite(lo) && !isfinite(hi)) continue;
            if constexpr (ORDER == 0) {
                out[0] += grid_plant_log_barrier<T>(q[a], lo, hi, mu);
            } else {
                const T slope = grid_plant_log_barrier_grad<T>(q[a], lo, hi, mu);
                T lift[6] = {};
                if (n == 1) lift[0] = T(1);
                else if (n == 6 && a < 3) {
                    for (int i = 0; i < 3; ++i) lift[i] = R[3*i+a];
                } else {
                    const int start = n-3, component = a-start;
                    const T *quat = q+start;
                    for (int i = 0; i < 3; ++i) {
                        T axis[4] = {}, derivative[4];
                        axis[i] = T(0.5);
                        grid::glass::thread::quat_mul<T>(quat, axis, derivative);
                        lift[start+i] = derivative[component];
                    }
                }
                if constexpr (ORDER == 1) {
                    for (int i = 0; i < n; ++i) out[vs+i] += slope*lift[i];
                } else {
                    const T curvature = grid_plant_log_barrier_hess<T>(q[a], lo, hi, mu);
                    for (int j = 0; j < n; ++j)
                        for (int i = j; i < n; ++i) {
                            const T h = curvature*lift[i]*lift[j];
                            out[(vs+j)*nx+vs+i] += h;
                            if (i != j) out[(vs+i)*nx+vs+j] += h;
                        }
                    if (n == 6 && a < 3) {
                        for (int j = 0; j < 3; ++j) {
                            const int u = (j+1)%3, v = (j+2)%3;
                            const T hu = T(0.5)*slope*R[3*v+a];
                            const T hv = -T(0.5)*slope*R[3*u+a];
                            out[(vs+3+j)*nx+vs+u] += hu;
                            out[(vs+u)*nx+vs+3+j] += hu;
                            out[(vs+3+j)*nx+vs+v] += hv;
                            out[(vs+v)*nx+vs+3+j] += hv;
                        }
                    } else if (n > 1) {
                        // Scalar part of exp(w) is 1 - |w|^2/8 + O(|w|^4).
                        for (int i = n-3; i < n; ++i)
                            out[(vs+i)*(nx+1)] -= slope*q[a]*T(0.25);
                    }
                }
            }
        }
    }
}
"""
    gen.gen_add_code_lines(src.strip().splitlines())
