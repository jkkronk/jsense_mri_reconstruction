import numpy as np

try:
    import torch
except ImportError:
    torch = None

def normalize_basis(basis_funct):
    # Code from Melanie Gaillochet https://github.com/Minimel/MasterThesis_MRI_Reconstruction
    """
    We return a list of orthonormal bases using Gram Schmidt algorithm
    :param X: list of basis we would liek to orthonormalize
    :return:
    """
    matrix = np.array(basis_funct).T

    orthonormal_basis, _ = np.linalg.qr(matrix)

    orthonormal_basis = orthonormal_basis.T
    return orthonormal_basis
    
def create_basis_functions(num_rows, num_cols, max_order, orthonormalize=True, show_plot=False):
    # Code from Melanie Gaillochet https://github.com/Minimel/MasterThesis_MRI_Reconstruction
    """
    We are creating 2D polynomial basis functions
    (ie: a0 + a1*x + a2*y + a3*xy + a4*x^2 + a5*x^2*y + a6*y^2x +....)
    :param num_rows:
    :param num_cols:
    :param image: x estimate of the reconstruction image (if we want the base
    to be multiplied: E^H E bx)
    :return: a list with all basis [(m x n)] arrays
    """
    # We take all the values between 0 and 1, in the x and y axis
    y_axis = np.linspace(-1, 1, num_rows)
    x_axis = np.linspace(-1, 1, num_cols)

    X, Y = np.meshgrid(x_axis, y_axis, copy=False)
    X = X.flatten().T
    Y = Y.flatten().T

    basis_funct = np.zeros(((max_order+1)**2, num_cols*num_rows))
    i = 0
    for power_x in range(0, max_order + 1):
        for power_y in range(0, max_order + 1):
            current_basis = X ** power_x * Y ** power_y
            basis_funct[i,:] = current_basis
            i += 1

    # We normalize the basis function
    if orthonormalize:
        basis_funct = normalize_basis(basis_funct)

    return basis_funct.reshape((max_order+1)**2, num_rows, num_cols)


def _solve_normal_equations(G, RHS, reg=0.0):
    """Solve G @ C^H = RHS (with optional Tikhonov regularization) and return C."""
    if reg > 0.0:
        G[np.diag_indices(G.shape[0])] += reg
    return np.linalg.solve(G, RHS).conj().T


def sense_estimation_ls(Y, X, basis_funct, uspat, reg=0.0):
    """
    Estimate sensitivity map polynomial coefficients for MRI reconstruction via least squares.

    Solves ``min_C ||C A - Y||_F^2 + reg * ||C||_F^2`` across all coils by computing
    the forward basis transform once, restricting to sampled k-space locations, and
    solving the normal equations simultaneously with ``np.linalg.solve``. For 1D Cartesian
    (or fully sampled) masks that are shared across coils, DFT unitarity (Parseval's
    theorem) is used to eliminate the FFT along any fully sampled axis.

    :param Y: Undersampled k-space data of shape ``(num_coils, sizex, sizey)``
    :param X: Current image reconstruction estimate of shape ``(sizex, sizey)``
    :param basis_funct: 2D polynomial basis functions of shape ``(num_coeffs, sizex, sizey)``
    :param uspat: K-space sampling mask of shape ``(num_coils, sizex, sizey)`` or ``(sizex, sizey)``
    :param reg: Optional non-negative Tikhonov regularization weight added to the diagonal
        of ``A @ A^H`` (default: ``0.0``)
    :return: Least squares coefficients for basis functions of shape ``(num_coils, num_coeffs)``
    """
    if reg < 0.0:
        raise ValueError("reg must be non-negative")

    num_coils, sizex, sizey = Y.shape
    num_coeffs = basis_funct.shape[0]

    if uspat.ndim == 2:
        shared_mask = uspat
    elif uspat.ndim == 3:
        shared_mask = uspat[0] if (num_coils == 1 or np.all(uspat[1:] == uspat[0])) else None
    else:
        raise ValueError(f"uspat must be 2D or 3D, got shape {uspat.shape}")

    if shared_mask is not None:
        const_rows = np.all(shared_mask == shared_mask[0:1, :])
        const_cols = np.all(shared_mask == shared_mask[:, 0:1])

        if const_rows and const_cols:
            # Fully sampled (constant mask across both axes): both FFTs cancel via 2D DFT unitarity.
            w0 = shared_mask[0, 0]
            work_dtype = np.result_type(basis_funct.dtype, X.dtype, Y.dtype, np.complex128)
            if w0 == 0:
                G = np.zeros((num_coeffs, num_coeffs), dtype=work_dtype)
                RHS = np.zeros((num_coeffs, num_coils), dtype=work_dtype)
            else:
                Phi = basis_funct.reshape(num_coeffs, sizex * sizey)
                abs_x2 = (X.real * X.real + X.imag * X.imag) if np.iscomplexobj(X) else (X * X)
                Y_u = np.asarray(np.fft.ifftshift(Y, axes=(1, 2)), dtype=work_dtype)
                Y_tilde = np.fft.ifft2(Y_u, axes=(1, 2))
                Z = (X[np.newaxis, :, :] * Y_tilde.conj()).reshape(num_coils, sizex * sizey)
                scale = float(sizex * sizey)
                G = (scale * (abs(w0) ** 2)) * ((Phi * abs_x2.ravel()) @ Phi.conj().T)
                RHS = (scale * w0) * (Phi @ Z.T)
        elif const_rows:
            # 1D Cartesian mask fully sampled along rows (axis 1): skip the axis-1 FFT via DFT unitarity.
            B = basis_funct * X[np.newaxis, :, :]
            w_u = np.fft.ifftshift(shared_mask[0, :])
            sampled = w_u != 0
            w = w_u[sampled]
            A = np.compress(sampled, np.fft.fft(B, axis=2), axis=2)
            if not np.all(w == 1):
                A = A * w[np.newaxis, np.newaxis, :]
            A = A.reshape(num_coeffs, sizex * w.size)
            work_dtype = np.result_type(A.dtype, Y.dtype)
            Y_sub = np.asarray(
                np.compress(sampled, np.fft.ifftshift(Y, axes=(1, 2)), axis=2),
                dtype=work_dtype,
            )
            Y_tilde = np.fft.ifft(Y_sub, axis=1).reshape(num_coils, sizex * w.size)
            scale = float(sizex)
            G = scale * (A @ A.conj().T)
            RHS = scale * (A @ Y_tilde.conj().T)
        elif const_cols:
            # 1D Cartesian mask fully sampled along cols (axis 2): skip the axis-2 FFT via DFT unitarity.
            B = basis_funct * X[np.newaxis, :, :]
            w_u = np.fft.ifftshift(shared_mask[:, 0])
            sampled = w_u != 0
            w = w_u[sampled]
            A = np.compress(sampled, np.fft.fft(B, axis=1), axis=1)
            if not np.all(w == 1):
                A = A * w[np.newaxis, :, np.newaxis]
            A = A.reshape(num_coeffs, w.size * sizey)
            work_dtype = np.result_type(A.dtype, Y.dtype)
            Y_sub = np.asarray(
                np.compress(sampled, np.fft.ifftshift(Y, axes=(1, 2)), axis=1),
                dtype=work_dtype,
            )
            Y_tilde = np.fft.ifft(Y_sub, axis=2).reshape(num_coils, w.size * sizey)
            scale = float(sizey)
            G = scale * (A @ A.conj().T)
            RHS = scale * (A @ Y_tilde.conj().T)
        else:
            # General 2D shared mask: compute 2D FFT once and restrict to sampled k-space points.
            B = basis_funct * X[np.newaxis, :, :]
            mask_u = np.fft.ifftshift(shared_mask)
            sampled = mask_u != 0
            w = mask_u[sampled]
            A = np.fft.fft2(B, axes=(1, 2))[:, sampled]
            if not np.all(w == 1):
                A = A * w[np.newaxis, :]
            Y_s = np.fft.ifftshift(Y, axes=(1, 2))[:, sampled]
            G = A @ A.conj().T
            RHS = A @ Y_s.conj().T

        return _solve_normal_equations(G, RHS, reg=reg).astype(np.complex128, copy=False)

    # Fallback when sampling masks differ across coils: compute 2D FFT once and solve per coil.
    B = basis_funct * X[np.newaxis, :, :]
    F_B = np.fft.fft2(B, axes=(1, 2))
    Y_u = np.fft.ifftshift(Y, axes=(1, 2))
    uspat_u = np.fft.ifftshift(uspat, axes=(1, 2))
    coeff_coils = np.zeros((num_coils, num_coeffs), dtype=np.complex128)

    for i in range(num_coils):
        mask_u = uspat_u[i]
        sampled = mask_u != 0
        w = mask_u[sampled]
        A_i = F_B[:, sampled]
        if not np.all(w == 1):
            A_i = A_i * w[np.newaxis, :]
        G_i = A_i @ A_i.conj().T
        rhs_i = A_i @ Y_u[i, sampled].conj()
        coeff_coils[i, :] = _solve_normal_equations(G_i, rhs_i, reg=reg)

    return coeff_coils


# Pytorch implementation

def complex_inverse(ctensor, ntry=5):
    if torch is None:
        raise ImportError("PyTorch is required to use complex_inverse.")
    return torch.linalg.inv(ctensor)


def pytorch_UFT(x, uspat, sensmaps):
    # inp: x [nx, ny], uspat [nx, ny] or [1, nx, ny], sensmaps [ns, nx, ny]
    # out: [ns, nx, ny]
    if torch is None:
        raise ImportError("PyTorch is required to use pytorch_UFT.")
    mask = uspat.unsqueeze(0) if uspat.ndim == 2 else uspat
    return mask * torch.fft.fftshift(
        torch.fft.fft2(sensmaps * x.unsqueeze(0), dim=(1, 2)),
        dim=(1, 2),
    )


def pytorch_sense_estimation_ls(Y, X, basis_funct, uspat, device="cpu", reg=0.0):
    """
    Estimate sensitivity map polynomial coefficients using PyTorch and GPU/CPU batched least squares.

    :param Y: Undersampled k-space data of shape ``(num_coils, sizex, sizey)``
    :param X: Current image reconstruction estimate of shape ``(sizex, sizey)``
    :param basis_funct: 2D polynomial basis functions of shape ``(num_coeffs, sizex, sizey)``
    :param uspat: K-space sampling mask of shape ``(num_coils, sizex, sizey)`` or ``(sizex, sizey)``
    :param device: PyTorch device string or ``torch.device`` (default: ``"cpu"``)
    :param reg: Optional non-negative Tikhonov regularization weight (default: ``0.0``)
    :return: Least squares coefficients for basis functions of shape ``(num_coils, num_coeffs)``
    """
    if torch is None:
        raise ImportError("PyTorch is required to use pytorch_sense_estimation_ls.")
    if reg < 0.0:
        raise ValueError("reg must be non-negative")

    y_tensor = torch.as_tensor(Y, device=device)
    x_tensor = torch.as_tensor(X, device=device)
    basis_tensor = torch.as_tensor(basis_funct, device=device)
    uspat_tensor = torch.as_tensor(uspat, device=device)

    if uspat_tensor.ndim not in (2, 3):
        raise ValueError(f"uspat must be 2D or 3D, got shape {tuple(uspat_tensor.shape)}")

    promoted = torch.promote_types(
        torch.promote_types(y_tensor.dtype, x_tensor.dtype),
        basis_tensor.dtype,
    )
    if uspat_tensor.is_complex():
        promoted = torch.promote_types(promoted, uspat_tensor.dtype)
    complex_dtype = (
        torch.cdouble
        if promoted in (torch.float64, torch.cdouble) or not promoted.is_complex
        else torch.cfloat
    )
    real_dtype = torch.float64 if complex_dtype == torch.cdouble else torch.float32

    y_tensor = y_tensor.to(dtype=complex_dtype)
    x_tensor = x_tensor.to(dtype=complex_dtype)
    basis_tensor = basis_tensor.to(
        dtype=complex_dtype if basis_tensor.is_complex() else real_dtype
    )
    uspat_tensor = uspat_tensor.to(
        dtype=complex_dtype if uspat_tensor.is_complex() else real_dtype
    )

    num_coils, sizex, sizey = y_tensor.shape
    num_coeffs = basis_tensor.shape[0]

    if uspat_tensor.ndim == 2:
        shared_mask = uspat_tensor
    else:
        shared_mask = (
            uspat_tensor[0]
            if (
                num_coils == 1
                or torch.equal(
                    uspat_tensor[1:],
                    uspat_tensor[0:1].expand_as(uspat_tensor[1:]),
                )
            )
            else None
        )

    # Compute forward FFT of basis * X once across all coils
    ksp_basis = torch.fft.fftshift(
        torch.fft.fft2(basis_tensor * x_tensor.unsqueeze(0), dim=(1, 2)),
        dim=(1, 2),
    ).reshape(num_coeffs, sizex * sizey)
    y_flat = y_tensor.reshape(num_coils, sizex * sizey)
    reg_eye = (
        reg * torch.eye(num_coeffs, dtype=complex_dtype, device=y_tensor.device)
        if reg > 0.0
        else None
    )

    if shared_mask is not None:
        mask_flat = shared_mask.reshape(sizex * sizey)
        sampled = mask_flat != 0
        w = mask_flat[sampled]
        A = ksp_basis[:, sampled] * w.unsqueeze(0)
        Y_sub = y_flat[:, sampled]
        gram = torch.matmul(A, torch.conj(A).T)
        if reg_eye is not None:
            gram = gram + reg_eye
        rhs = torch.matmul(A, torch.conj(Y_sub).T)
        coeff_coils = torch.conj(torch.linalg.solve(gram, rhs)).T
        return coeff_coils.detach().resolve_conj().cpu().numpy()

    coeff_coils = torch.zeros(
        (num_coils, num_coeffs), dtype=complex_dtype, device=y_tensor.device
    )
    for i in range(num_coils):
        mask_flat = uspat_tensor[i].reshape(sizex * sizey)
        sampled = mask_flat != 0
        w = mask_flat[sampled]
        A_i = ksp_basis[:, sampled] * w.unsqueeze(0)
        gram = torch.matmul(A_i, torch.conj(A_i).T)
        if reg_eye is not None:
            gram = gram + reg_eye
        rhs = torch.matmul(A_i, torch.conj(y_flat[i, sampled]).unsqueeze(-1))
        coeff_coils[i, :] = torch.conj(torch.linalg.solve(gram, rhs).squeeze(-1))

    return coeff_coils.detach().cpu().numpy()
