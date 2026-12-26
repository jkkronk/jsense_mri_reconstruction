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


def sense_estimation_ls(Y, X, basis_funct, uspat):
    """
    Estimation the sensitivity maps for MRI Reconstruction using polynomial basis functions 
    :param data: y (undersampled kspace) [c x n x m]
    :param X: predicted reconstruction estimate [c x n x m]
    :param max_basis_order:
    :return coefficients: Least squares coefficients for basis functions
    """
    num_coils, sizex, sizey = Y.shape
    num_coeffs = basis_funct.shape[0]
    coeff_coils = np.zeros((num_coils, num_coeffs), dtype=complex)

    for i in range(num_coils):
        Y_i = Y[i].reshape(sizex*sizey)
        A_i = (uspat[i, np.newaxis] * np.fft.fftshift(np.fft.fft2(basis_funct[:,:,:] * X[np.newaxis, :, :], axes=(1, 2)), axes=(1, 2))).reshape(num_coeffs, sizex*sizey)
        coeff_coils[i,:] = np.matmul(np.matmul(Y_i, np.transpose(np.conjugate(A_i))), np.linalg.inv(np.matmul(A_i, np.transpose(np.conjugate(A_i)))))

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


def pytorch_sense_estimation_ls(Y, X, basis_funct, uspat, device="cpu"):
    """
    Estimation the sensitivity maps for MRI Reconstruction using polynomial basis functions. Implemented with pytorch and GPU accelerated Least squares solution. 
    :param Y: undersampled kspace [c x n x m]
    :param X: predicted reconstruction estimate [n x m]
    :param basis_funct: polynomial basis functions [num_coeffs x n x m]
    :param uspat: undersampling mask [c x n x m] or [n x m]
    :param device: torch device string or torch.device (default: "cpu")
    :return coefficients: Least squares coefficients for basis functions
    """
    if torch is None:
        raise ImportError("PyTorch is required to use pytorch_sense_estimation_ls.")

    y_tensor = torch.as_tensor(Y, device=device)
    x_tensor = torch.as_tensor(X, device=device)
    complex_dtype = torch.promote_types(y_tensor.dtype, x_tensor.dtype)
    if not complex_dtype.is_complex:
        complex_dtype = torch.cdouble
    real_dtype = torch.float64 if complex_dtype == torch.cdouble else torch.float32

    y_tensor = y_tensor.to(dtype=complex_dtype)
    x_tensor = x_tensor.to(dtype=complex_dtype)
    basis_tensor = torch.as_tensor(basis_funct, device=device)
    basis_tensor = basis_tensor.to(
        dtype=complex_dtype if basis_tensor.is_complex() else real_dtype
    )
    uspat_tensor = torch.as_tensor(uspat, device=device, dtype=real_dtype)

    num_coils, sizex, sizey = y_tensor.shape
    num_coeffs = basis_tensor.shape[0]

    coeff_coils = torch.zeros(
        (num_coils, num_coeffs), dtype=complex_dtype, device=y_tensor.device
    )
    for i in range(num_coils):
        y_i = y_tensor[i, :, :].reshape(sizex * sizey)
        uspat_i = uspat_tensor[i] if uspat_tensor.ndim == 3 else uspat_tensor
        A_i = pytorch_UFT(x_tensor, uspat_i, basis_tensor).reshape(
            num_coeffs, sizex * sizey
        )
        gram = torch.matmul(A_i, torch.conj(A_i).T)
        rhs = torch.matmul(A_i, torch.conj(y_i).unsqueeze(-1))
        coeff_coils[i, :] = torch.conj(torch.linalg.solve(gram, rhs).squeeze(-1))

    return coeff_coils.detach().cpu().numpy()
