import std;
import fixed_point;

import ap_types.fixed_point_util;
import nnet_utils.dense;

type FixedPoint = fixed_point::FixedPoint;
type RoundingMode = fixed_point_util::RoundingMode;
type OverflowMode = fixed_point_util::OverflowMode;

// All tensors are flat. INP*_IDX and OUT_IDX hold, for each element of the transposed tensor,
// the position of that element before the transpose.

pub fn einsum
    <OUT_NB: u32, OUT_BE: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    ACCUM_NB: u32, ACCUM_BE: s32,
    ACCUM_ROUNDING: RoundingMode, ACCUM_OVERFLOW: OverflowMode,
    N_INPLACE: u32, N_FREE0: u32, N_FREE1: u32, N_CONTRACT: u32,
    X_NB: u32, X_BE: s32,
    Y_NB: u32, Y_BE: s32,
    X_DIM: u32, Y_DIM: u32, OUT_DIM: u32,
    MUL_NB: u32 = {X_NB + Y_NB},
    DOT_NB: u32 = {MUL_NB + std::clog2(N_CONTRACT)},
    DOT_BE: s32 = {X_BE + Y_BE},
>
(
    x: FixedPoint<X_NB, X_BE>[X_DIM],
    y: FixedPoint<Y_NB, Y_BE>[Y_DIM],
    inp0_idx: u32[X_DIM],
    inp1_idx: u32[Y_DIM],
    out_idx: u32[OUT_DIM]
)
-> FixedPoint<OUT_NB, OUT_BE>[OUT_DIM] {
    const_assert!(X_DIM == N_INPLACE * N_FREE0 * N_CONTRACT);
    const_assert!(Y_DIM == N_INPLACE * N_FREE1 * N_CONTRACT);
    const_assert!(OUT_DIM == N_INPLACE * N_FREE0 * N_FREE1);
    // ACCUM_T holds any partial sum exactly, so rounding/overflow never apply
    const ACCUM_IS_EXACT = ACCUM_BE <= DOT_BE && (ACCUM_NB as s32) + ACCUM_BE >= (DOT_NB as s32) + DOT_BE;

    let res = for (k, res) in 0..OUT_DIM {
        let l1 = k % N_FREE1;
        let row = k / N_FREE1;
        let i = row / N_FREE0;
        let acc = for (c, acc) in 0..N_CONTRACT {
            let val_x = x[inp0_idx[row * N_CONTRACT + c]];
            let val_y = y[inp1_idx[(i * N_FREE1 + l1) * N_CONTRACT + c]];
            if (ACCUM_IS_EXACT) {
                fixed_point_util::fmadd_already_widened(val_x, val_y, acc)
            } else {
                // As in the C++ reference, the product is added at full precision
                fixed_point_util::resize<ACCUM_NB, ACCUM_BE, ACCUM_ROUNDING, ACCUM_OVERFLOW>(
                    fixed_point::add(fixed_point::mul(val_x, val_y), acc)
                )
            }
        }(zero!<FixedPoint<ACCUM_NB, ACCUM_BE>>());
        update(res, k, fixed_point_util::resize<OUT_NB, OUT_BE, ROUNDING, OVERFLOW>(acc))
    }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM]>());

    for (k, res_t) in 0..OUT_DIM {
        update(res_t, k, res[out_idx[k]])
    }(res)
}

pub fn einsum_dense
    <OUT_NB: u32, OUT_BE: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    ACCUM_NB: u32, ACCUM_BE: s32,
    ACCUM_ROUNDING: RoundingMode, ACCUM_OVERFLOW: OverflowMode,
    IN_NB: u32, IN_BE: s32,
    WEIGHTS_NB: u32, WEIGHTS_BE: s32,
    BIAS_NB: u32, BIAS_BE: s32,
    N_INPLACE: u32, N_FREE_DATA: u32, N_FREE_KERNEL: u32, N_CONTRACT: u32,
    IN_DIM: u32, OUT_DIM: u32,
>
(
    x: FixedPoint<IN_NB, IN_BE>[IN_DIM],
    w: FixedPoint<WEIGHTS_NB, WEIGHTS_BE>[N_CONTRACT][N_FREE_KERNEL][N_INPLACE],
    bias: FixedPoint<BIAS_NB, BIAS_BE>[N_FREE_KERNEL][N_FREE_DATA][N_INPLACE],
    inp_idx: u32[IN_DIM],
    out_idx: u32[OUT_DIM]
)
-> FixedPoint<OUT_NB, OUT_BE>[OUT_DIM] {
    const_assert!(IN_DIM == N_INPLACE * N_FREE_DATA * N_CONTRACT);
    const_assert!(OUT_DIM == N_INPLACE * N_FREE_DATA * N_FREE_KERNEL);

    let res = for (i, res) in 0..N_INPLACE {
        for (l0, res) in 0..N_FREE_DATA {
            let row = i * N_FREE_DATA + l0;
            let x_row = for (c, x_row) in 0..N_CONTRACT {
                update(x_row, c, x[inp_idx[row * N_CONTRACT + c]])
            }(zero!<FixedPoint<IN_NB, IN_BE>[N_CONTRACT]>());
            let y = dense::dense<
                OUT_NB, OUT_BE, ROUNDING, OVERFLOW, ACCUM_NB, ACCUM_BE, ACCUM_ROUNDING, ACCUM_OVERFLOW
            >(x_row, w[i], bias[i][l0]);
            for (l1, res) in 0..N_FREE_KERNEL {
                update(res, row * N_FREE_KERNEL + l1, y[l1])
            }(res)
        }(res)
    }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM]>());

    for (k, res_t) in 0..OUT_DIM {
        update(res_t, k, res[out_idx[k]])
    }(res)
}

// Testing

// ab,cb->ca with a = 2, b = 2, c = 3
#[test]
fn einsum_test() {
    let x = fixed_point_util::make_fixed_points_1d<0>(s16[4]:[1, 2, 3, 4]);
    let y = fixed_point_util::make_fixed_points_1d<0>(s16[6]:[5, 6, 7, 8, 9, 10]);
    let expected = fixed_point_util::make_fixed_points_1d<0>(s16[6]:[17, 39, 23, 53, 29, 67]);
    let res = einsum<
        u32:16, s32:0, RoundingMode::TRN, OverflowMode::WRAP, u32:33, s32:0, RoundingMode::TRN, OverflowMode::WRAP,
        u32:1, u32:2, u32:3, u32:2
    >(x, y, u32[4]:[0, 1, 2, 3], u32[6]:[0, 1, 2, 3, 4, 5], u32[6]:[0, 3, 1, 4, 2, 5]);
    assert_eq(expected, res);
}

// The same with y as the kernel, and a bias
#[test]
fn einsum_dense_test() {
    let x = fixed_point_util::make_fixed_points_1d<0>(s16[4]:[1, 2, 3, 4]);
    let w = fixed_point_util::make_fixed_points_3d<0>(s16[2][3][1]:[[[5, 6], [7, 8], [9, 10]]]);
    let bias = fixed_point_util::make_fixed_points_3d<0>(s16[3][2][1]:[[[100, 200, 300], [400, 500, 600]]]);
    let expected = fixed_point_util::make_fixed_points_1d<0>(s16[6]:[117, 439, 223, 553, 329, 667]);
    let res = einsum_dense<
        u32:16, s32:0, RoundingMode::TRN, OverflowMode::WRAP, u32:34, s32:0, RoundingMode::TRN, OverflowMode::WRAP
    >(x, w, bias, u32[4]:[0, 1, 2, 3], u32[6]:[0, 3, 1, 4, 2, 5]);
    assert_eq(expected, res);
}
