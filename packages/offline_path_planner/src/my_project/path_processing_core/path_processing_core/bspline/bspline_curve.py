from . import BaseFunction as bf
import numpy as np
import time

try:
    from scipy.linalg import cholesky_banded, cho_solve_banded
except Exception:  # pragma: no cover - scipy is optional at runtime
    cholesky_banded = None
    cho_solve_banded = None

try:
    from scipy.linalg import lstsq as scipy_lstsq
except Exception:  # pragma: no cover - scipy is optional at runtime
    scipy_lstsq = None


def _find_span(n, p, u, knot):
    """Find the knot span for parameter u with degree p and n + 1 control points."""
    if u >= knot[n + 1] - 1e-12:
        return n
    if u <= knot[p] + 1e-12:
        return p

    low = p
    high = n + 1
    mid = (low + high) // 2
    while u < knot[mid] or u >= knot[mid + 1]:
        if u < knot[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def _basis_funs(span, u, p, knot):
    """Compute the p + 1 non-zero basis functions for a given span and parameter."""
    values = np.zeros(p + 1, dtype=float)
    values[0] = 1.0
    left = np.zeros(p + 1, dtype=float)
    right = np.zeros(p + 1, dtype=float)

    for j in range(1, p + 1):
        left[j] = u - knot[span + 1 - j]
        right[j] = knot[span + j] - u
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if abs(denom) < 1e-12 else values[r] / denom
            values[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        values[j] = saved
    return values


def _banded_to_dense(lower_band):
    """Expand lower-band storage to a dense symmetric matrix for fallback solving."""
    band_width, n_cols = lower_band.shape[0] - 1, lower_band.shape[1]
    dense = np.zeros((n_cols, n_cols), dtype=lower_band.dtype)
    for offset in range(band_width + 1):
        cols = np.arange(0, n_cols - offset)
        rows = cols + offset
        dense[rows, cols] = lower_band[offset, cols]
        if offset > 0:
            dense[cols, rows] = lower_band[offset, cols]
    return dense


def _add_smoothness_regularization(M_band, Q_all, p0, pend, reg_lambda):
    """Add geometric difference smoothness to the banded normal system.

    Penalizes second differences ``P_{i-1} - 2 P_i + P_{i+1} = 0`` (or first
    differences when ``band_width < 2`` or ``n_unknown < 2``) with fixed
    endpoints ``p0`` and ``pend``.  Unlike L2 identity regularization around
    the origin, under-constrained control points interpolate linearly between
    their constrained neighbors instead of collapsing toward the start point.
    """
    n_unknown = Q_all.shape[0]
    M_reg = M_band.copy()
    Q_reg = Q_all.copy()
    if n_unknown <= 0 or reg_lambda <= 0.0:
        return M_reg, Q_reg

    band_width = M_reg.shape[0] - 1
    if band_width >= 2 and n_unknown >= 2:
        for r in range(n_unknown):
            cols = []
            vals = []
            b_row = np.zeros_like(p0)
            if r == 0:
                b_row -= p0
            else:
                cols.append(r - 1)
                vals.append(1.0)
            cols.append(r)
            vals.append(-2.0)
            if r == n_unknown - 1:
                b_row -= pend
            else:
                cols.append(r + 1)
                vals.append(1.0)
            for ci, vi in zip(cols, vals):
                Q_reg[ci] += reg_lambda * vi * b_row
                for cj, vj in zip(cols, vals):
                    if cj >= ci:
                        M_reg[cj - ci, ci] += reg_lambda * vi * vj
    else:
        for r in range(n_unknown + 1):
            cols = []
            vals = []
            b_row = np.zeros_like(p0)
            if r == 0:
                b_row += p0
            else:
                cols.append(r - 1)
                vals.append(-1.0)
            if r == n_unknown:
                b_row -= pend
            else:
                cols.append(r)
                vals.append(1.0)
            for ci, vi in zip(cols, vals):
                Q_reg[ci] += reg_lambda * vi * b_row
                for cj, vj in zip(cols, vals):
                    if cj >= ci:
                        M_reg[cj - ci, ci] += reg_lambda * vi * vj
    return M_reg, Q_reg


def curve_interpolation(D, N, k, param, knot):
    """
    Given a set of N data points, D0, D1, ..., Dn and a degree k.

    find a B-spline curve of degree k defined by N control points
    that passes all data points in the given order.
    :param D: data points (N x 2)
    :param N: the number of data points
    :param k: degree
    :param param: parameters
    :param knot: knot vector
    :return: control points (N x 2)
    """
    Nik = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            Nik[i][j] = bf.BaseFunction(j, k + 1, param[i], knot)
    Nik[N - 1][N - 1] = 1
    print(Nik)
    Nik_inv = np.linalg.inv(Nik)
    print(Nik_inv)
    P = []
    for i in range(len(D)):
        P.append(np.dot(Nik_inv, D[i]).tolist())
    print(P)
    return P


def curve_approximation(D, N, H, k, param, knot, profile=None):
    """
    Given a set of N data points, D0, D1, ..., Dn, a degree k.

    and a number H, where N > H > k >= 1, find a B-spline curve
    of degree k defined by H control points that satisfies the
    following conditions:
        1. this curve contains the first and last data points;
        2. this curve approximates the data polygon in the sense
        of least square;
    :param D: data points (N x 2)
    :param H: the number of control points
    :param k: degree
    :param param: parameters
    :param knot: knot vector
    :return: control points (H x 2)
    """
    t_total0 = time.perf_counter()
    P = []
    if H >= N or H <= k:
        print('参数 H 超出范围')
        return P

    if profile is not None:
        profile.setdefault("lsq_basis_build_s", 0.0)
        profile.setdefault("lsq_qk_build_s", 0.0)
        profile.setdefault("lsq_normal_mat_s", 0.0)
        profile.setdefault("lsq_solve_s", 0.0)
        profile.setdefault("lsq_total_s", 0.0)

    D_arr = np.asarray(D, dtype=float)
    n_dim = D_arr.shape[0]

    # Normalize per dimension before solving. This greatly improves conditioning
    # for mixed-scale geometry without changing the fitted shape after rescaling.
    offsets = D_arr[:, :1]
    spans = np.ptp(D_arr, axis=1, keepdims=True)
    scales = np.where(spans > 1e-9, spans, 1.0)
    D_norm = (D_arr - offsets) / scales

    P_all = np.zeros((n_dim, H))
    P_all[:, 0] = D_norm[:, 0]
    P_all[:, H - 1] = D_norm[:, N - 1]

    n_unknown = H - 2
    n_rows = max(0, N - 2)
    basis_mat = None
    ctrl_cols = None
    inner_mask = None
    B_work = None

    t_basis0 = time.perf_counter()
    if n_rows > 0 and n_unknown > 0:
        knot_arr = np.asarray(knot, dtype=float)
        u_inner = np.asarray(param[1:N - 1], dtype=float)
        span_arr = np.searchsorted(knot_arr[k:H], u_inner, side="right") + k - 1
        span_arr = np.clip(span_arr, k, H - 1)
        span_arr = np.where(u_inner >= knot_arr[H] - 1e-12, H - 1, span_arr)
        span_arr = np.where(u_inner <= knot_arr[k] + 1e-12, k, span_arr)

        basis_mat = np.zeros((n_rows, k + 1), dtype=float)
        basis_mat[:, 0] = 1.0
        left_mat = np.zeros((n_rows, k + 1), dtype=float)
        right_mat = np.zeros((n_rows, k + 1), dtype=float)
        for j in range(1, k + 1):
            left_mat[:, j] = u_inner - knot_arr[span_arr + 1 - j]
            right_mat[:, j] = knot_arr[span_arr + j] - u_inner
            saved = np.zeros(n_rows, dtype=float)
            for r in range(j):
                denom = right_mat[:, r + 1] + left_mat[:, j - r]
                small = np.abs(denom) < 1e-12
                temp = np.where(
                    small, 0.0, basis_mat[:, r] / np.where(small, 1.0, denom)
                )
                basis_mat[:, r] = saved + right_mat[:, r + 1] * temp
                saved = left_mat[:, j - r] * temp
            basis_mat[:, j] = saved

        t_qk0 = time.perf_counter()
        ctrl_cols = span_arr[:, None] - k + np.arange(k + 1)[None, :]
        B_work = D_norm[:, 1:N - 1].T.copy()
        for local_idx in range(k + 1):
            first_mask = ctrl_cols[:, local_idx] == 0
            if np.any(first_mask):
                B_work[first_mask] -= (
                    basis_mat[first_mask, local_idx:local_idx + 1] * P_all[:, 0][None, :]
                )
            last_mask = ctrl_cols[:, local_idx] == (H - 1)
            if np.any(last_mask):
                B_work[last_mask] -= (
                    basis_mat[last_mask, local_idx:local_idx + 1] * P_all[:, H - 1][None, :]
                )
        t_qk_acc = time.perf_counter() - t_qk0

        t_fill0 = time.perf_counter()
        inner_mask = (ctrl_cols > 0) & (ctrl_cols < H - 1)
        band_width = min(k, max(0, n_unknown - 1))
        M_band = np.zeros((band_width + 1, n_unknown), dtype=float)
        Q_all = np.zeros((n_unknown, n_dim), dtype=float)
        cols_u = ctrl_cols - 1
        # Sparse banded accumulation avoids allocating an O(N * H) dense zero matrix.
        for local_idx in range(k + 1):
            m_loc = inner_mask[:, local_idx]
            if np.any(m_loc):
                c_loc = cols_u[m_loc, local_idx]
                w_loc = basis_mat[m_loc, local_idx]
                b_loc = B_work[m_loc]
                for dim_i in range(n_dim):
                    Q_all[:, dim_i] += np.bincount(
                        c_loc, weights=w_loc * b_loc[:, dim_i], minlength=n_unknown
                    )
        for d in range(band_width + 1):
            ml = inner_mask[:, :k + 1 - d] & inner_mask[:, d:]
            if np.any(ml):
                cl = cols_u[:, :k + 1 - d][ml]
                prod = (basis_mat[:, d:] * basis_mat[:, :k + 1 - d])[ml]
                M_band[d] += np.bincount(cl, weights=prod, minlength=n_unknown)
        t_row_fill_acc = time.perf_counter() - t_fill0

        if profile is not None:
            profile["lsq_basis_build_s"] += (
                time.perf_counter() - t_basis0 - t_qk_acc - t_row_fill_acc
            )
            profile["lsq_qk_build_s"] += t_qk_acc
            profile["lsq_normal_mat_s"] += t_row_fill_acc

        t_solve0 = time.perf_counter()
    else:
        t_solve0 = time.perf_counter()
        band_width = min(k, max(0, n_unknown - 1))
        M_band = np.zeros((band_width + 1, n_unknown), dtype=float)
        Q_all = np.zeros((n_unknown, n_dim), dtype=float)

    solved = False
    try:
        if cholesky_banded is not None and cho_solve_banded is not None:
            chol_band = cholesky_banded(M_band, lower=True, check_finite=False)
            P_all[:, 1:H - 1] = cho_solve_banded((chol_band, True),
                                                 Q_all, check_finite=False).transpose()
        else:
            M_dense = _banded_to_dense(M_band)
            P_all[:, 1:H - 1] = np.linalg.solve(M_dense, Q_all).transpose()
        solved = True
    except Exception:
        solved = False

    if not solved:
        # Stable geometric smoothness fallback for singular/ill-conditioned
        # normal matrices (e.g. empty knot spans).  Stays O(H) banded and
        # interpolates unconstrained control points linearly rather than
        # pulling them toward the start-point origin.
        for reg_lambda in (1e-6, 1e-4, 1e-2):
            try:
                M_reg, Q_reg = _add_smoothness_regularization(
                    M_band, Q_all, P_all[:, 0], P_all[:, H - 1], reg_lambda
                )
                if cholesky_banded is not None and cho_solve_banded is not None:
                    chol_band = cholesky_banded(M_reg, lower=True, check_finite=False)
                    P_all[:, 1:H - 1] = cho_solve_banded(
                        (chol_band, True), Q_reg, check_finite=False
                    ).transpose()
                else:
                    M_dense = _banded_to_dense(M_reg)
                    P_all[:, 1:H - 1] = np.linalg.solve(M_dense, Q_reg).transpose()
                solved = True
                break
            except Exception:
                solved = False

    if not solved:
        try:
            A = np.zeros((n_rows, n_unknown), dtype=float)
            B = np.zeros((n_rows, n_dim), dtype=float)
            if basis_mat is not None and inner_mask is not None and B_work is not None:
                row_has_inner = np.any(inner_mask, axis=1)
                if np.any(row_has_inner):
                    B[row_has_inner] = B_work[row_has_inner]
                r_idx = np.broadcast_to(
                    np.arange(n_rows, dtype=np.intp)[:, None], ctrl_cols.shape
                )[inner_mask]
                c_idx = (ctrl_cols - 1)[inner_mask]
                A[r_idx, c_idx] = basis_mat[inner_mask]
            reg_lambda = 1e-6
            if reg_lambda > 0.0 and n_unknown > 0:
                sqrt_reg = np.sqrt(reg_lambda)
                if n_unknown >= 2:
                    R_mat = np.zeros((n_unknown, n_unknown), dtype=float)
                    R_rhs = np.zeros((n_unknown, n_dim), dtype=float)
                    for r in range(n_unknown):
                        if r == 0:
                            R_rhs[r] -= P_all[:, 0]
                        else:
                            R_mat[r, r - 1] = 1.0
                        R_mat[r, r] = -2.0
                        if r == n_unknown - 1:
                            R_rhs[r] -= P_all[:, H - 1]
                        else:
                            R_mat[r, r + 1] = 1.0
                    A_solve = np.vstack((A, sqrt_reg * R_mat))
                    B_solve = np.vstack((B, sqrt_reg * R_rhs))
                else:
                    R_mat = np.array([[1.0], [-1.0]], dtype=float)
                    R_rhs = np.vstack((P_all[:, 0], -P_all[:, H - 1]))
                    A_solve = np.vstack((A, sqrt_reg * R_mat))
                    B_solve = np.vstack((B, sqrt_reg * R_rhs))
            else:
                A_solve = A
                B_solve = B

            if scipy_lstsq is not None:
                inner_ctrl = scipy_lstsq(A_solve, B_solve, cond=None, lapack_driver="gelsy")[0]
            else:
                inner_ctrl = np.linalg.lstsq(A_solve, B_solve, rcond=None)[0]
            P_all[:, 1:H - 1] = inner_ctrl.transpose()
            solved = True
        except Exception:
            solved = False

    if not solved:
        if n_unknown > 0:
            M_band[0, :] += 1e-10
        if cholesky_banded is not None and cho_solve_banded is not None:
            chol_band = cholesky_banded(M_band, lower=True, check_finite=False)
            P_all[:, 1:H - 1] = cho_solve_banded((chol_band, True),
                                                 Q_all, check_finite=False).transpose()
        else:
            M_dense = _banded_to_dense(M_band)
            P_all[:, 1:H - 1] = np.linalg.solve(M_dense, Q_all).transpose()
    if profile is not None:
        profile["lsq_solve_s"] += time.perf_counter() - t_solve0

    P_all = P_all * scales + offsets
    P = P_all.tolist()

    if profile is not None:
        profile["lsq_total_s"] += time.perf_counter() - t_total0
    return P


def curve(P, N, k, param, knot):
    """
    Calculate B-spline curve.

    :param P: Control points
    :param N: the number of control points
    :param k: degree
    :param param: parameters
    :param knot: knot vector
    :return: data point on the b-spline curve
    """
    Nik = np.zeros((len(param), N))

    for i in range(len(param)):
        for j in range(N):
            Nik[i][j] = bf.BaseFunction(j, k + 1, param[i], knot)
    Nik[len(param) - 1][N - 1] = 1
    print(Nik)
    # D = np.dot(Nik, P)
    D = []
    for i in range(len(P)):
        D.append(np.dot(Nik, P[i]).tolist())
    # print(D)
    return D
