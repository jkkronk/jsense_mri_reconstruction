import argparse
import os
import pickle

import h5py
import numpy as np
import sigpy as sp
import sigpy.mri as mr

from sense_estimation import (
    create_basis_functions,
    pytorch_sense_estimation_ls,
    sense_estimation_ls,
)
from utils import evaluate_metrics, generate_US_pattern


def load_slice_data(path, sli=0):
  with h5py.File(path, 'r') as fdset:
    kspace_dset = fdset['kspace']  # Shape is (slices, coils, height, width) or (coils, height, width)
    if kspace_dset.ndim == 4:
      num_slices = kspace_dset.shape[0]
      if not (-num_slices <= sli < num_slices):
        raise IndexError(
            f"Slice index {sli} is out of bounds for kspace with {num_slices} slices."
        )
      ksp_sli = kspace_dset[sli]
    elif kspace_dset.ndim == 3:
      if sli not in (0, -1):
        raise IndexError(
            f"Slice index {sli} is out of bounds for single-slice 3D kspace with shape {kspace_dset.shape}."
        )
      ksp_sli = kspace_dset[:]
    else:
      raise ValueError(
          f"Expected 3D or 4D kspace dataset, got {kspace_dset.ndim}D with shape {kspace_dset.shape}."
      )

    _, rows, cols = ksp_sli.shape
    if 'mask' in fdset:
      raw_mask = fdset['mask'][:]
      if raw_mask.ndim == 3 and kspace_dset.ndim == 4 and raw_mask.shape[1:] == (rows, cols):
        mask = raw_mask[sli]
      elif raw_mask.ndim == 2 and raw_mask.shape == (rows, cols):
        mask = raw_mask
      else:
        mask = np.ones((rows, cols), dtype=bool)
    else:
      mask = np.ones((rows, cols), dtype=bool)

  return ksp_sli, mask


def normalize_sensemap(sensemap, eps=1e-12):
  """Normalize coil sensitivity maps pixelwise to unit RSS to prevent scale drift."""
  rss = np.sqrt(np.sum(np.abs(sensemap) ** 2, axis=0, keepdims=True))
  return np.where(rss > eps, sensemap / np.maximum(rss, eps), 0.0)


def sense_forward(x, sensemap, us_pat):
  return us_pat * np.fft.fftshift(
      np.fft.fft2(sensemap * x[np.newaxis, :, :], axes=(1, 2)),
      axes=(1, 2),
  )


def sense_adjoint(y, sensemap, us_pat):
  coil_imgs = np.fft.ifft2(
      np.fft.ifftshift(us_pat * y, axes=(1, 2)),
      axes=(1, 2),
  )
  return np.sum(np.conjugate(sensemap) * coil_imgs, axis=0)


def data_consistency_projection(x, us_ksp, sensemap, us_pat, eps=1e-12):
  rec_ksp = (1 - us_pat) * np.fft.fftshift(
      np.fft.fft2(sensemap * x[np.newaxis, :, :], axes=(1, 2)),
      axes=(1, 2),
  ) + us_ksp
  img_coils = np.fft.ifft2(np.fft.ifftshift(rec_ksp, axes=(1, 2)), axes=(1, 2))
  denom = np.sum(np.abs(sensemap) ** 2, axis=0) + eps
  rec_img = np.sum(img_coils * np.conjugate(sensemap), axis=0) / denom
  return rec_img, img_coils


def cg_sense(
    us_ksp,
    sensemap,
    us_pat,
    lamda=1e-2,
    max_iter=10,
    x0=None,
    tol=1e-8,
    callback=None,
):
  """Solve (E^H E + lamda * I) x = E^H y using Conjugate-Gradient SENSE."""
  rhs = sense_adjoint(us_ksp, sensemap, us_pat)
  x = np.zeros_like(rhs) if x0 is None else x0.copy()

  def normal_op(v):
    return sense_adjoint(sense_forward(v, sensemap, us_pat), sensemap, us_pat) + lamda * v

  r = rhs - normal_op(x)
  p = r.copy()
  rs_old = float(np.vdot(r, r).real)

  for i in range(max_iter):
    if rs_old <= tol ** 2:
      break
    ap = normal_op(p)
    p_ap = float(np.vdot(p, ap).real)
    if p_ap <= 1e-30:
      break
    alpha = rs_old / p_ap
    x = x + alpha * p
    r = r - alpha * ap
    rs_new = float(np.vdot(r, r).real)
    if callback is not None:
      callback(i, x)
    if np.sqrt(rs_new) <= tol:
      break
    p = r + (rs_new / rs_old) * p
    rs_old = rs_new

  return x


def format_metrics(metrics):
  return (
      f"NMSE: {metrics['nmse']:.6f}    "
      f"RMSE: {metrics['rmse']:.6e}    "
      f"PSNR: {metrics['psnr']:.2f} dB    "
      f"SSIM: {metrics['ssim']:.4f}"
  )


def save_comparison_plot(
    output_path,
    gt_img,
    zf_img,
    rec_sense,
    rec_jsense,
    us_pat,
    mask=None,
    R=4,
):
  """Save a 2x4 visual comparison of reconstructions, k-space mask, and 5x error maps."""
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  out_dir = os.path.dirname(os.path.abspath(output_path))
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)

  gt_mag = np.abs(gt_img)
  zf_mag = np.abs(zf_img)
  sense_mag = np.abs(rec_sense)
  jsense_mag = np.abs(rec_jsense)

  if mask is not None and not np.all(mask):
    mask_bool = mask.astype(bool)
    gt_disp = mask_bool * gt_mag
    zf_disp = mask_bool * zf_mag
    sense_disp = mask_bool * sense_mag
    jsense_disp = mask_bool * jsense_mag
    rows_idx, cols_idx = np.where(mask_bool)
    margin = 16
    r0 = max(int(rows_idx.min()) - margin, 0)
    r1 = min(int(rows_idx.max()) + margin + 1, gt_mag.shape[0])
    c0 = max(int(cols_idx.min()) - margin, 0)
    c1 = min(int(cols_idx.max()) + margin + 1, gt_mag.shape[1])
  else:
    gt_disp, zf_disp, sense_disp, jsense_disp = gt_mag, zf_mag, sense_mag, jsense_mag
    r0, r1 = 0, gt_mag.shape[0]
    c0, c1 = 0, gt_mag.shape[1]

  m_zf = evaluate_metrics(zf_mag, gt_mag, mask=mask)
  m_sense = evaluate_metrics(sense_mag, gt_mag, mask=mask)
  m_jsense = evaluate_metrics(jsense_mag, gt_mag, mask=mask)

  gt_crop = gt_disp[r0:r1, c0:c1]
  zf_crop = zf_disp[r0:r1, c0:c1]
  sense_crop = sense_disp[r0:r1, c0:c1]
  jsense_crop = jsense_disp[r0:r1, c0:c1]

  nonzero_gt = gt_crop[gt_crop > 0]
  vmax = float(np.percentile(nonzero_gt, 99.5)) if nonzero_gt.size > 0 else float(np.max(gt_crop) or 1.0)
  err_vmax = vmax / 5.0

  fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), facecolor='white')
  recons = [
      ('Ground Truth (RSS)', gt_crop, None),
      (f'Zero-Filled (R={R})', zf_crop, m_zf),
      ('ESPIRiT + CG-SENSE', sense_crop, m_sense),
      ('JSENSE (Joint Recon)', jsense_crop, m_jsense),
  ]

  for col, (title, img_panel, m) in enumerate(recons):
    ax = axes[0, col]
    ax.imshow(img_panel, cmap='gray', vmin=0.0, vmax=vmax)
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=20 if m is not None else 10)
    if m is not None:
      subtitle = f"NMSE: {m['nmse']:.4f} | PSNR: {m['psnr']:.2f} dB | SSIM: {m['ssim']:.4f}"
      ax.text(
          0.5,
          1.015,
          subtitle,
          transform=ax.transAxes,
          ha='center',
          va='bottom',
          fontsize=8.8,
          color='#333333',
      )
    ax.axis('off')

  mask_2d = us_pat[0] if us_pat.ndim == 3 else us_pat
  axes[1, 0].imshow(mask_2d, cmap='gray', vmin=0.0, vmax=1.0, aspect='auto')
  sampled_pct = 100.0 * float(np.mean(mask_2d > 0))
  axes[1, 0].set_title(
      f"k-Space Sampling Mask\nR={R} ({sampled_pct:.1f}% sampled)",
      fontsize=10.5,
      fontweight='bold',
      pad=8,
  )
  axes[1, 0].set_xlabel('Phase Encoding ($k_y$)', fontsize=9)
  axes[1, 0].set_ylabel('Readout ($k_x$)', fontsize=9)

  errors = [
      ('Zero-Filled |Error| (5×)', np.abs(zf_crop - gt_crop)),
      ('CG-SENSE |Error| (5×)', np.abs(sense_crop - gt_crop)),
      ('JSENSE |Error| (5×)', np.abs(jsense_crop - gt_crop)),
  ]
  last_im = None
  for idx, (err_title, err_panel) in enumerate(errors, start=1):
    ax = axes[1, idx]
    last_im = ax.imshow(err_panel, cmap='inferno', vmin=0.0, vmax=err_vmax)
    ax.set_title(err_title, fontsize=10.5, fontweight='bold', pad=8)
    ax.axis('off')

  fig.subplots_adjust(left=0.04, right=0.92, top=0.91, bottom=0.06, wspace=0.18, hspace=0.24)
  cbar_ax = fig.add_axes([0.935, 0.08, 0.013, 0.36])
  cbar = fig.colorbar(last_im, cax=cbar_ax)
  cbar.set_label('Absolute Error (5× scale)', fontsize=9.5)

  fig.savefig(output_path, dpi=180, bbox_inches='tight')
  plt.close(fig)


def build_parser():
  parser = argparse.ArgumentParser(
      prog='run_jsense.py',
      description='Joint Image Reconstruction and Sensitivity Estimation in SENSE (JSENSE)',
  )
  parser.add_argument('--path', type=str, default='data/testdata.h5', help='Full path to h5 file for reconstruction')
  parser.add_argument('--slice', type=int, default=0, help='Slice index to reconstruct (default: 0)')
  parser.add_argument('--usfact', type=int, default=4, help='Undersampling factor (default: 4)')
  parser.add_argument('--basis_order', type=int, default=8, help='Polynomial basis max order (default: 8)')
  parser.add_argument('--num_iter', type=int, default=10, help='Number of outer JSENSE iterations (default: 10)')
  parser.add_argument('--cg_iter', type=int, default=10, help='Inner CG-SENSE iterations per image update (default: 10)')
  parser.add_argument('--lamda', type=float, default=2e-2, help='L2 regularization parameter for CG-SENSE (default: 2e-2)')
  parser.add_argument('--use_pytorch', action='store_true', help='Use PyTorch least-squares solver for sensitivity estimation')
  parser.add_argument('--device', type=str, default=None, help='PyTorch device when --use_pytorch is set (default: cuda if available, else cpu)')
  parser.add_argument('--save_plot', type=str, default=None, help='Optional path to save side-by-side PNG comparison figure')
  parser.add_argument('--save_npz', type=str, default=None, help='Optional path to save reconstructions and sensitivity maps as .npz')
  return parser


def main(argv=None):
  parser = build_parser()
  args = parser.parse_args(argv)
  path = args.path
  sli = args.slice
  R = args.usfact
  max_basis_order = args.basis_order
  num_iter = args.num_iter
  cg_iter = args.cg_iter
  lamda = args.lamda

  if args.use_pytorch:
    import torch
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    estimate_sense = lambda y, x, b, u: pytorch_sense_estimation_ls(y, x, b, u, device=device)
  else:
    estimate_sense = sense_estimation_ls

  print('______JSENSE RECONSTRUCTION______')
  print('PATH: ', path, '   SLICE: ', sli, '    Under sample factor: ', R, '    Iterations: ', num_iter)

  ## OPEN DATA
  ksp_sli, mask = load_slice_data(path, sli)

  img_sli = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(ksp_sli, axes=(1, 2)), axes=(1, 2)), axes=(1, 2))  # Change to normal view
  gt_img = np.sqrt(np.sum(np.square(np.abs(img_sli.copy())), axis=0))  # Save rss ground truth
  ksp_sli = np.fft.fftshift(np.fft.fft2(img_sli, axes=(1, 2)), axes=(1, 2))  # Create kspace data
  num_coils, rows, cols = ksp_sli.shape

  # Create and apply US pattern
  us_pat, num_low_freqs = generate_US_pattern(ksp_sli.shape, R=R)
  us_ksp = us_pat * ksp_sli
  zf_img = np.sqrt(
      np.sum(
          np.square(np.abs(np.fft.ifft2(np.fft.ifftshift(us_ksp, axes=(1, 2)), axes=(1, 2)))),
          axis=0,
      )
  )

  # Estimate initial sensemaps using Espirit
  espirit_sensemap = np.fft.fftshift(
      mr.app.EspiritCalib(
          us_ksp,
          calib_width=num_low_freqs,
          thresh=0.02,
          kernel_width=6,
          crop=0.01,
          max_iter=100,
          show_pbar=False,
      ).run(),
      axes=(1, 2),
  )
  est_sensemap = normalize_sensemap(espirit_sensemap)

  # Sense Reconstruction for evaluation (CG-SENSE baseline)
  print('SENSE RECONSTRUCTION')
  sense_iters = max(num_iter, cg_iter)

  def log_sense_step(step_idx, x_curr):
    metrics = evaluate_metrics(x_curr, gt_img, mask=mask)
    print(f"Iteration: {step_idx:<4d}    {format_metrics(metrics)}")

  rec_sense = cg_sense(
      us_ksp,
      est_sensemap,
      us_pat,
      lamda=lamda,
      max_iter=sense_iters,
      callback=log_sense_step,
  )
  rec_sense, _ = data_consistency_projection(rec_sense, us_ksp, est_sensemap, us_pat)
  print(f"Final SENSE:       {format_metrics(evaluate_metrics(rec_sense, gt_img, mask=mask))}")
  print('<<DONE>>')
  print('Reconstruction saved as: rec_SENSE')

  with open('rec_SENSE', 'wb') as f:
    pickle.dump(rec_sense, f)

  # Joint Image and Sensitivity Reconstruction (JSENSE alternating minimization)
  basis_funct = create_basis_functions(rows, cols, max_basis_order, show_plot=False)
  rec_jsense = rec_sense.copy()

  print('JSENSE RECONSTRUCTION')
  for i in range(num_iter):
    # 1. Coil sensitivity estimation (fixed image) & unit-RSS normalization
    coeffs_array = estimate_sense(us_ksp, rec_jsense, basis_funct, us_pat)
    est_sensemap = np.sum(
        coeffs_array[:, :, np.newaxis, np.newaxis] * basis_funct[np.newaxis],
        axis=1,
    )
    est_sensemap = normalize_sensemap(est_sensemap)

    # 2. Image update via CG-SENSE (fixed updated sensitivity map, warm-started)
    rec_jsense = cg_sense(
        us_ksp,
        est_sensemap,
        us_pat,
        lamda=lamda,
        max_iter=cg_iter,
        x0=rec_jsense,
    )
    rec_jsense, _ = data_consistency_projection(rec_jsense, us_ksp, est_sensemap, us_pat)

    metrics = evaluate_metrics(rec_jsense, gt_img, mask=mask)
    print(f"Iteration: {i:<4d}    {format_metrics(metrics)}")

  print('<<DONE>>')
  print('Reconstruction saved as: rec_JSENSE')

  with open('rec_JSENSE', 'wb') as f:
    pickle.dump(rec_jsense, f)

  if args.save_npz:
    npz_dir = os.path.dirname(os.path.abspath(args.save_npz))
    if npz_dir:
      os.makedirs(npz_dir, exist_ok=True)
    np.savez_compressed(
        args.save_npz,
        gt_img=gt_img,
        zf_img=zf_img,
        rec_sense=rec_sense,
        rec_jsense=rec_jsense,
        sensemap_jsense=est_sensemap,
        mask=mask,
        us_pat=us_pat,
    )
    print(f'Archive saved as: {args.save_npz}')

  if args.save_plot:
    save_comparison_plot(
        args.save_plot,
        gt_img=gt_img,
        zf_img=zf_img,
        rec_sense=rec_sense,
        rec_jsense=rec_jsense,
        us_pat=us_pat,
        mask=mask,
        R=R,
    )
    print(f'Comparison plot saved as: {args.save_plot}')


if __name__ == "__main__":
  main()
