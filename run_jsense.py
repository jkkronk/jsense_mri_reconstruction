import argparse
from utils import generate_US_pattern, rmse
import numpy as np
import h5py
import sigpy as sp
import sigpy.mri as mr
from sense_estimation import (
    create_basis_functions,
    pytorch_sense_estimation_ls,
    sense_estimation_ls,
)
import pickle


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


if __name__ == "__main__":
  parser = argparse.ArgumentParser(prog='run_jsense.py')
  parser.add_argument('--path', type=str, default='data/testdata.h5', help='Full path to h5 file for reconstruction') 
  parser.add_argument('--slice', type=int, default=0, help='Slice index to reconstruct (default: 0)')
  parser.add_argument('--usfact', type=int, default=4, help='Undersampling factor (default: 4)')
  parser.add_argument('--basis_order', type=int, default=8, help='Polynomial basis max order (default: 8)')
  parser.add_argument('--num_iter', type=int, default=30, help='Number of iterations (default: 30)')
  parser.add_argument('--use_pytorch', action='store_true', help='Use PyTorch least-squares solver for sensitivity estimation')
  parser.add_argument('--device', type=str, default=None, help='PyTorch device when --use_pytorch is set (default: cuda if available, else cpu)')

  args = parser.parse_args()
  path = args.path
  sli = args.slice
  R = args.usfact
  max_basis_order = args.basis_order
  num_iter = args.num_iter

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

  img_sli = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(ksp_sli, axes=(1,2)), axes=(1,2)), axes=(1,2)) # Change to normal view
  gt_img = np.sqrt(np.sum(np.square(np.abs(img_sli.copy())), axis=0))  # Save rss ground truth 
  ksp_sli = np.fft.fftshift(np.fft.fft2(img_sli, axes=(1,2)), axes=(1,2)) # Create kspace data
  num_coils, rows, cols = ksp_sli.shape 
  
  # Create and apply US pattern
  us_pat, num_low_freqs = generate_US_pattern(ksp_sli.shape, R=R) 
  us_ksp = us_pat * ksp_sli

  # Estimate initial sensemaps using Espirit 
  est_sensemap = np.fft.fftshift(mr.app.EspiritCalib(us_ksp, 
    calib_width=num_low_freqs, thresh=0.02, kernel_width=6, crop=0.01, max_iter=100, 
    show_pbar=False).run(),axes=(1, 2))

  # Initializing image reconstruction
  recs = np.zeros((num_iter, rows, cols), dtype=complex)
  img_sli_rec = np.fft.ifft2(np.fft.ifftshift(us_ksp, axes=(1, 2)), axes=(1, 2))
  recs[0] = np.sum(img_sli_rec * np.conjugate(est_sensemap), axis=0) / np.sum(est_sensemap * np.conjugate(est_sensemap), axis=0) 

  # Sense Reconstruction for evaluation 
  print('SENSE RECONSTRUCTION')
  for i in range(num_iter-1):
    # Data consistency projection
    # ===============================================
    rec_ksp = (1 - us_pat) * np.fft.fftshift(np.fft.fft2(est_sensemap * recs[i, np.newaxis, :, :], axes=(1, 2)), axes=(1, 2))
    rec_usksp = rec_ksp + us_ksp

    img_sli_rec = np.fft.ifft2(np.fft.ifftshift(rec_usksp, axes=(1, 2)), axes=(1, 2))
    recs[i+1] = np.sum(img_sli_rec * np.conjugate(est_sensemap), axis=0) / np.sum(est_sensemap * np.conjugate(est_sensemap), axis=0)
    print("Iteration: %(i)s         RMSE score: %(rmse)s" % {'i': i, 'rmse': rmse(mask * np.sqrt(np.sum(np.square(np.abs(img_sli_rec)), axis=0)), gt_img)})
  print('<<DONE>>')
  print('Reconstruction saved as: rec_SENSE')

  with open('rec_SENSE', 'wb') as f:
    pickle.dump(recs[-1], f)

  # Initializing sense reconstruction
  num_coeffs = (max_basis_order + 1) ** 2
  basis_funct = create_basis_functions(rows, cols, max_basis_order,show_plot=False)
  coeffs_array = estimate_sense(us_ksp, recs[0], basis_funct, us_pat)

  est_sensemap = np.sum(coeffs_array[:, :, np.newaxis, np.newaxis] * basis_funct[np.newaxis], 1)
  
  # First step of image reconstruction
  img_sli_rec = np.fft.ifft2(np.fft.ifftshift(us_ksp, axes=(1, 2)), axes=(1, 2))
  recs[1] = np.sum(img_sli_rec * np.conjugate(est_sensemap), axis=0) / np.sum(est_sensemap * np.conjugate(est_sensemap), axis=0) 

  print('JSENSE RECONSTRUCTION')
  for i in range(1, num_iter-1):
    # Sense reconstruction 
    # ===============================================
    coeffs_array = estimate_sense(us_ksp, recs[i], basis_funct, us_pat)

    # Data consistency projection
    # ===============================================
    rec_ksp = (1 - us_pat) * np.fft.fftshift(np.fft.fft2(est_sensemap * recs[i, np.newaxis, :, :], axes=(1, 2)), axes=(1, 2))
    rec_usksp = rec_ksp + us_ksp

    # Update sensemap  
    est_sensemap = np.sum(coeffs_array[:, :, np.newaxis, np.newaxis] * basis_funct[np.newaxis], 1)

    # Create next reconstruction
    img_sli_rec = np.fft.ifft2(np.fft.ifftshift(rec_usksp, axes=(1, 2)), axes=(1, 2))
    recs[i+1] = np.sum(img_sli_rec * np.conjugate(est_sensemap), axis=0) / np.sum(est_sensemap * np.conjugate(est_sensemap), axis=0) 
        
    print("Iteration: %(i)s         RMSE score: %(rmse)s" % {'i': i, 'rmse': rmse(mask * np.sqrt(np.sum(np.square(np.abs(img_sli_rec)), axis=0)), gt_img)})

  print('<<DONE>>')
  print('Reconstruction saved as: rec_JSENSE')

  with open('rec_JSENSE', 'wb') as f:
    pickle.dump(recs[-1], f)
