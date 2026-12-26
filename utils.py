# CODE INSPIRED BY FASTMRI: https://github.com/facebookresearch/fastMRI

import numpy as np
from scipy.ndimage import uniform_filter

def choose_acceleration(seed, R):
    rng = np.random.RandomState()
    rng.seed(seed)
    if R == 2:
        center_fraction = 0.16
    elif R == 3:
        center_fraction = 0.12
    elif R == 4:
        center_fraction = 0.08
    elif R == 8:
        center_fraction = 0.04
    else:
        print('EXIT: Undersampling ratio not implemented____')
        exit()

    acceleration = R
    return center_fraction, acceleration

def generate_US_pattern(shape, R=4 ,seed=1):
        """
            Args:
                shape: The shape of the mask to be created. The shape should have
                    at least 3 dimensions. Samples are drawn along the second last
                    dimension.
                seed: Seed for the random number generator. Setting the seed
                    ensures the same mask is generated each time for the same
                    shape. The random state is reset afterwards.

            Returns:
                A mask of the specified shape.
            """
        if len(shape) < 3:
            raise ValueError("Shape should have 3 or more dimensions")

        rng = np.random.RandomState()
        rng.seed(seed)
        center_fraction, acceleration = choose_acceleration(seed, R)
        num_cols = shape[2]
        num_low_freqs = int(round(num_cols * center_fraction))

        # create the mask
        mask = np.zeros(num_cols, dtype=np.float32)
        pad = (num_cols - num_low_freqs + 1) // 2
        mask[pad: pad + num_low_freqs] = True

        # determine acceleration rate by adjusting for the number of low frequencies
        adjusted_accel = (acceleration * (num_low_freqs - num_cols)) / (
                num_low_freqs * acceleration - num_cols
        )
        offset = rng.randint(0, round(adjusted_accel))

        accel_samples = np.arange(offset, num_cols - 1, adjusted_accel)
        accel_samples = np.around(accel_samples).astype(np.uint)
        mask[accel_samples] = True

        # reshape the mask
        mask = np.repeat(mask[np.newaxis, :], shape[1], axis=0)
        mask = np.repeat(mask[np.newaxis, :, :], shape[0], axis=0)

        return mask, num_low_freqs

def rmse(pred, gt):
    """Root Mean Squared Error: sqrt(mean(|pred - gt|^2))."""
    pred_arr = np.asarray(pred)
    gt_arr = np.asarray(gt)
    return float(np.sqrt(np.mean(np.abs(pred_arr - gt_arr) ** 2)))


def nmse(pred, gt):
    """Normalized Mean Squared Error: ||pred - gt||_2^2 / ||gt||_2^2."""
    pred_arr = np.asarray(pred)
    gt_arr = np.asarray(gt)
    denom = np.linalg.norm(gt_arr.ravel()) ** 2
    if denom == 0:
        return 0.0
    return float(np.linalg.norm((pred_arr - gt_arr).ravel()) ** 2 / denom)


def psnr(pred, gt, maxval=None):
    """Peak Signal-to-Noise Ratio (dB), matching fastMRI evaluation."""
    pred_arr = np.asarray(pred)
    gt_arr = np.asarray(gt)
    peak = float(np.max(np.abs(gt_arr)) if maxval is None else maxval)
    mse = float(np.mean(np.abs(pred_arr - gt_arr) ** 2))
    if mse == 0:
        return float("inf")
    if peak == 0:
        return 0.0
    return float(10.0 * np.log10((peak ** 2) / mse))


def ssim(pred, gt, maxval=None, win_size=7):
    """Structural Similarity Index (SSIM), matching fastMRI / scikit-image."""
    pred_arr = np.asarray(pred)
    gt_arr = np.asarray(gt)
    if np.iscomplexobj(pred_arr):
        pred_arr = np.abs(pred_arr)
    if np.iscomplexobj(gt_arr):
        gt_arr = np.abs(gt_arr)
    pred_arr = pred_arr.astype(np.float64, copy=False)
    gt_arr = gt_arr.astype(np.float64, copy=False)

    data_range = float(np.max(gt_arr) if maxval is None else maxval)
    if data_range == 0:
        return 1.0 if np.allclose(pred_arr, gt_arr) else 0.0

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    cov_norm = (win_size ** pred_arr.ndim) / ((win_size ** pred_arr.ndim) - 1)

    ux = uniform_filter(pred_arr, size=win_size)
    uy = uniform_filter(gt_arr, size=win_size)
    uxx = uniform_filter(pred_arr * pred_arr, size=win_size)
    uyy = uniform_filter(gt_arr * gt_arr, size=win_size)
    uxy = uniform_filter(pred_arr * gt_arr, size=win_size)

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    ssim_map = ((2 * ux * uy + c1) * (2 * vxy + c2)) / (
        (ux * ux + uy * uy + c1) * (vx + vy + c2)
    )
    pad = (win_size - 1) // 2
    if pad > 0 and all(dim > 2 * pad for dim in ssim_map.shape):
        slices = tuple(slice(pad, -pad) for _ in range(ssim_map.ndim))
        ssim_map = ssim_map[slices]
    return float(np.mean(ssim_map))


def evaluate_metrics(pred, gt, mask=None):
    """Evaluate NMSE, RMSE, PSNR, and SSIM with optional symmetric spatial masking."""
    pred_eval = np.abs(pred) if np.iscomplexobj(pred) else np.asarray(pred)
    gt_eval = np.abs(gt) if np.iscomplexobj(gt) else np.asarray(gt)
    if mask is not None:
        pred_eval = mask * pred_eval
        gt_eval = mask * gt_eval
    return {
        "nmse": nmse(pred_eval, gt_eval),
        "rmse": rmse(pred_eval, gt_eval),
        "psnr": psnr(pred_eval, gt_eval),
        "ssim": ssim(pred_eval, gt_eval),
    }
