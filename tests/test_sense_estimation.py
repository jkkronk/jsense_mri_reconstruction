import os
import h5py
import numpy as np
import pytest

from sense_estimation import create_basis_functions, sense_estimation_ls
from utils import generate_US_pattern


def _reference_sense_estimation_ls(Y, X, basis_funct, uspat, reg=0.0):
    """Exact reference implementation matching the original per-coil formulation."""
    num_coils, sizex, sizey = Y.shape
    num_coeffs = basis_funct.shape[0]
    coeff_coils = np.zeros((num_coils, num_coeffs), dtype=complex)

    for i in range(num_coils):
        mask_i = uspat if uspat.ndim == 2 else uspat[i]
        Y_i = Y[i].reshape(sizex * sizey)
        A_i = (
            mask_i[np.newaxis]
            * np.fft.fftshift(
                np.fft.fft2(basis_funct[:, :, :] * X[np.newaxis, :, :], axes=(1, 2)),
                axes=(1, 2),
            )
        ).reshape(num_coeffs, sizex * sizey)
        G_i = np.matmul(A_i, np.transpose(np.conjugate(A_i)))
        if reg > 0.0:
            G_i = G_i + reg * np.eye(num_coeffs)
        coeff_coils[i, :] = np.matmul(
            np.matmul(Y_i, np.transpose(np.conjugate(A_i))),
            np.linalg.inv(G_i),
        )

    return coeff_coils


def _make_problem(seed, num_coils, rows, cols, max_order=2, y_dtype=np.complex128):
    rng = np.random.default_rng(seed)
    basis = create_basis_functions(rows, cols, max_order, orthonormalize=True)
    X = rng.standard_normal((rows, cols)) + 1j * rng.standard_normal((rows, cols))
    Y = (rng.standard_normal((num_coils, rows, cols)) + 1j * rng.standard_normal((num_coils, rows, cols))).astype(
        y_dtype
    )
    return Y, X, basis, rng


@pytest.mark.parametrize("shape", [(4, 16, 12), (3, 15, 11)])
@pytest.mark.parametrize("mask_kind", ["1d_rows", "1d_cols", "2d_random", "full_ones", "per_coil"])
@pytest.mark.parametrize("reg", [0.0, 1e-3])
def test_matches_reference_across_mask_types_and_parity(shape, mask_kind, reg):
    num_coils, rows, cols = shape
    Y, X, basis, rng = _make_problem(seed=42, num_coils=num_coils, rows=rows, cols=cols, max_order=2)

    if mask_kind == "1d_rows":
        col_mask = np.zeros(cols, dtype=np.float32)
        col_mask[::2] = 1.0
        col_mask[cols // 2 - 1 : cols // 2 + 2] = 1.0
        uspat = np.broadcast_to(col_mask[np.newaxis, np.newaxis, :], (num_coils, rows, cols)).copy()
    elif mask_kind == "1d_cols":
        row_mask = np.zeros(rows, dtype=np.float32)
        row_mask[::2] = 1.0
        row_mask[rows // 2 - 1 : rows // 2 + 2] = 1.0
        uspat = np.broadcast_to(row_mask[np.newaxis, :, np.newaxis], (num_coils, rows, cols)).copy()
    elif mask_kind == "2d_random":
        mask_2d = (rng.random((rows, cols)) < 0.5).astype(np.float32)
        uspat = np.broadcast_to(mask_2d[np.newaxis, :, :], (num_coils, rows, cols)).copy()
    elif mask_kind == "full_ones":
        uspat = np.ones((num_coils, rows, cols), dtype=np.float32)
    elif mask_kind == "per_coil":
        uspat = (rng.random((num_coils, rows, cols)) < 0.5).astype(np.float32)

    # Deliberately keep Y unmasked (nonzero where uspat == 0) to verify zeroed entries are ignored.
    ref = _reference_sense_estimation_ls(Y, X, basis, uspat, reg=reg)
    got = sense_estimation_ls(Y, X, basis, uspat, reg=reg)

    assert got.shape == ref.shape
    assert got.dtype == np.complex128
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-13


@pytest.mark.parametrize("mask_kind", ["1d_rows", "1d_cols", "2d_random", "full_const", "per_coil"])
def test_non_binary_and_complex_weights(mask_kind):
    num_coils, rows, cols = 3, 13, 14
    Y, X, basis, rng = _make_problem(seed=7, num_coils=num_coils, rows=rows, cols=cols, max_order=2)

    if mask_kind == "1d_rows":
        w = (rng.random(cols) + 0.5j * rng.random(cols)) * (rng.random(cols) < 0.6)
        uspat = np.broadcast_to(w[np.newaxis, np.newaxis, :], (num_coils, rows, cols)).copy()
    elif mask_kind == "1d_cols":
        w = (rng.random(rows) + 0.5j * rng.random(rows)) * (rng.random(rows) < 0.6)
        uspat = np.broadcast_to(w[np.newaxis, :, np.newaxis], (num_coils, rows, cols)).copy()
    elif mask_kind == "2d_random":
        w = (rng.random((rows, cols)) + 0.5j * rng.random((rows, cols))) * (rng.random((rows, cols)) < 0.6)
        uspat = np.broadcast_to(w[np.newaxis, :, :], (num_coils, rows, cols)).copy()
    elif mask_kind == "full_const":
        uspat = np.full((num_coils, rows, cols), 0.7 - 0.3j, dtype=np.complex128)
    elif mask_kind == "per_coil":
        uspat = (rng.random((num_coils, rows, cols)) + 0.5j * rng.random((num_coils, rows, cols))) * (
            rng.random((num_coils, rows, cols)) < 0.6
        )

    ref = _reference_sense_estimation_ls(Y, X, basis, uspat, reg=1e-4)
    got = sense_estimation_ls(Y, X, basis, uspat, reg=1e-4)
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-13


def test_2d_mask_and_single_coil_and_complex64_y():
    Y, X, basis, rng = _make_problem(seed=11, num_coils=1, rows=16, cols=16, max_order=2, y_dtype=np.complex64)
    col_mask = np.zeros(16, dtype=np.float32)
    col_mask[::2] = 1.0
    mask_2d = np.repeat(col_mask[np.newaxis, :], 16, axis=0)
    mask_3d = mask_2d[np.newaxis, :, :]

    ref = _reference_sense_estimation_ls(Y, X, basis, mask_3d)
    got_2d = sense_estimation_ls(Y, X, basis, mask_2d)
    got_3d = sense_estimation_ls(Y, X, basis, mask_3d)

    assert np.linalg.norm(got_2d - ref) / np.linalg.norm(ref) < 1e-13
    assert np.allclose(got_2d, got_3d, rtol=0, atol=0)


def test_real_inputs_and_all_zero_mask_and_validation():
    rng = np.random.default_rng(19)
    rows, cols = 12, 12
    basis = create_basis_functions(rows, cols, 2, orthonormalize=True)
    X_real = rng.standard_normal((rows, cols))
    Y_real = rng.standard_normal((2, rows, cols))
    ones = np.ones((2, rows, cols), dtype=np.float32)

    ref = _reference_sense_estimation_ls(Y_real, X_real, basis, ones)
    got = sense_estimation_ls(Y_real, X_real, basis, ones)
    assert got.dtype == np.complex128
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-13

    zeros = np.zeros((2, rows, cols), dtype=np.float32)
    got_reg = sense_estimation_ls(Y_real, X_real, basis, zeros, reg=1e-2)
    assert np.all(got_reg == 0)

    with pytest.raises(np.linalg.LinAlgError):
        sense_estimation_ls(Y_real, X_real, basis, zeros, reg=0.0)

    with pytest.raises(ValueError, match="non-negative"):
        sense_estimation_ls(Y_real, X_real, basis, ones, reg=-1.0)

    with pytest.raises(ValueError, match="2D or 3D"):
        sense_estimation_ls(Y_real, X_real, basis, np.ones((1, 2, rows, cols)))


def test_matches_reference_on_fastmri_testdata():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "testdata.h5")
    if not os.path.exists(data_path):
        pytest.skip("data/testdata.h5 not present")

    with h5py.File(data_path, "r") as f:
        ksp = f["kspace"][:]

    img_sli = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(ksp, axes=(1, 2)), axes=(1, 2)), axes=(1, 2))
    ksp_sli = np.fft.fftshift(np.fft.fft2(img_sli, axes=(1, 2)), axes=(1, 2))
    _, rows, cols = ksp_sli.shape
    us_pat, _ = generate_US_pattern(ksp_sli.shape, R=4)
    us_ksp = us_pat * ksp_sli

    # Use order=3 here so the reference loop stays fast in CI while testing full 16x640x320 dimensions.
    basis = create_basis_functions(rows, cols, 3, show_plot=False)
    X = np.sqrt(np.sum(np.abs(img_sli) ** 2, axis=0)).astype(np.complex128) * np.exp(1j * np.angle(img_sli[0]))

    ref = _reference_sense_estimation_ls(us_ksp, X, basis, us_pat)
    got = sense_estimation_ls(us_ksp, X, basis, us_pat)

    assert got.shape == (16, 16)
    assert got.dtype == np.complex128
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel_err < 1e-12


@pytest.mark.parametrize("mask_kind", ["shared_3d", "shared_2d", "per_coil"])
@pytest.mark.parametrize("reg", [0.0, 1e-3])
def test_pytorch_sense_estimation_matches_numpy(mask_kind, reg):
    pytest.importorskip("torch")
    from sense_estimation import pytorch_sense_estimation_ls

    num_coils, rows, cols = 4, 16, 12
    Y, X, basis, rng = _make_problem(seed=101, num_coils=num_coils, rows=rows, cols=cols, max_order=2)
    if mask_kind == "shared_3d":
        uspat, _ = generate_US_pattern((num_coils, rows, cols), R=4)
    elif mask_kind == "shared_2d":
        uspat = generate_US_pattern((num_coils, rows, cols), R=4)[0][0]
    else:
        uspat = (rng.random((num_coils, rows, cols)) < 0.6).astype(np.float32)

    ref = sense_estimation_ls(Y, X, basis, uspat, reg=reg)
    got = pytorch_sense_estimation_ls(Y, X, basis, uspat, device="cpu", reg=reg)
    assert got.shape == ref.shape
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-13
