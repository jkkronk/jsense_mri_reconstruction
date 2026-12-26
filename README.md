# JSENSE MRI Reconstruction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![Backends: NumPy | PyTorch](https://img.shields.io/badge/Backends-NumPy%20%7C%20PyTorch-EE4C2C.svg)](sense_estimation.py)

A clean, fast **NumPy** and **PyTorch** implementation of **JSENSE** (*Joint Image Reconstruction and Sensitivity Estimation in SENSE*) for accelerated multi-coil parallel MRI reconstruction ([Ying & Sheng, *Magn. Reson. Med.*, 2007](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.21245)).

Instead of holding pre-calibrated coil sensitivity maps fixed throughout reconstruction, JSENSE parameterizes the smooth coil sensitivities with 2D orthonormal polynomial basis functions and **jointly optimizes** both the complex MR image and the coil sensitivity maps via alternating minimization.

![JSENSE Reconstruction Comparison](assets/reconstruction_comparison.png)

---

## Highlights

- **Joint Alternating Minimization**: Alternates between batched polynomial least-squares sensitivity estimation, unit-RSS sensitivity normalization (eliminating bilinear scale drift), and $L_2$-regularized **Conjugate-Gradient SENSE (CG-SENSE)** with k-space data consistency.
- **Vectorized NumPy & PyTorch Solvers (~25×–42× Speedup)**: Computes forward basis transforms once across all coils, restricts normal equations to sampled k-space lines, and exploits 1D DFT unitarity (Parseval's theorem) on Cartesian sampling masks.
- **fastMRI-Compatible Evaluation**: Supports both 3D single-slice `(coils, H, W)` and 4D multi-slice `(slices, coils, H, W)` fastMRI HDF5 files, reporting symmetrically masked **NMSE**, **RMSE**, **PSNR**, and **SSIM**.
- **ESPIRiT Baseline Included**: Uses [SigPy](https://sigpy.readthedocs.io/en/latest/) for initial autocalibrated ESPIRiT sensitivity estimation and direct CG-SENSE baseline comparison.

---

## Method Overview

Given undersampled multi-coil k-space measurements $y_c = \mathcal{M}\mathcal{F}(S_c \odot x)$ across coils $c = 1, \dots, C$, where $\mathcal{F}$ is the 2D Fourier transform and $\mathcal{M}$ is the k-space sampling mask, JSENSE represents each coil sensitivity map in an orthonormalized 2D polynomial basis $\{b_k\}_{k=1}^K$:

$$S_c(r) = \sum_{k=1}^{K} a_{c,k}\, b_k(r)$$

Starting from an initial ESPIRiT + CG-SENSE estimate, each outer JSENSE iteration alternates between two subproblems:

1. **Sensitivity Map Update (Fixed Image $x$)**: Solve the batched complex linear least-squares system across all coils simultaneously for the polynomial coefficients $A \in \mathbb{C}^{C \times K}$, synthesize $S_c(r)$, and normalize pixelwise to unit root-sum-of-squares ($\sum_c |S_c(r)|^2 = 1$).
2. **Image Update (Fixed Sensitivities $S$)**: Solve the regularized normal equations via Conjugate Gradient:

$$(E_S^H E_S + \lambda I)\, x = E_S^H y$$

followed by k-space data-consistency projection onto the acquired k-space lines.

---

## Installation

Requires **Python 3.9+**.

### Install via `pip` (editable package)

```bash
git clone https://github.com/jkkronk/jsense_mri_reconstruction.git
cd jsense_mri_reconstruction
pip install -e .
```

To include the optional **PyTorch** backend (CPU or CUDA) and test runner:

```bash
pip install -e ".[pytorch,dev]"
```

Alternatively, install runtime dependencies directly from `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## Quickstart & Usage

Run reconstruction on the included 16-coil axial FLAIR brain slice (`data/testdata.h5`, $R = 4$):

```bash
python run_jsense.py
```

If installed as a package, you can also invoke the console entry point directly:

```bash
jsense-recon --usfact 4 --num_iter 10 --save_plot assets/reconstruction_comparison.png
```

### Common Workflows

```bash
# Reconstruct slice 5 of a 4D fastMRI multi-coil HDF5 volume at R=4
python run_jsense.py --path /path/to/fastmri_multicoil.h5 --slice 5 --usfact 4

# Use the GPU/CPU PyTorch sensitivity solver and export results + comparison plot
python run_jsense.py --use_pytorch --device cuda --save_npz results.npz --save_plot recon.png
```

### CLI Reference

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--path` | `data/testdata.h5` | Path to input HDF5 file (`3D` single-slice or `4D` multi-slice `kspace`) |
| `--slice` | `0` | Slice index to reconstruct when `kspace` is 4D `(slices, coils, H, W)` |
| `--usfact` | `4` | Equispaced Cartesian undersampling acceleration factor $R \in \{2, 3, 4, 8\}$ |
| `--basis_order` | `8` | Maximum 2D polynomial degree per axis ($K = (\text{order}+1)^2$ basis terms) |
| `--num_iter` | `10` | Number of outer JSENSE alternating minimization iterations |
| `--cg_iter` | `10` | Inner Conjugate-Gradient iterations per SENSE image update |
| `--lamda` | `0.02` | Tikhonov $L_2$ regularization weight $\lambda$ for CG-SENSE |
| `--use_pytorch` | `False` | Use the batched PyTorch least-squares sensitivity solver (`sense_estimation.py`) |
| `--device` | auto | PyTorch device when `--use_pytorch` is enabled (`cuda` if available, else `cpu`) |
| `--save_plot` | `None` | Save a 2×4 PNG comparison of reconstructions, k-space mask, and 5× error maps |
| `--save_npz` | `None` | Save ground truth, reconstructions, mask, and estimated sensitivity maps to `.npz` |

---

## Benchmark on `data/testdata.h5` ($R = 4$, 16 Coils)

Evaluated within the foreground brain mask on the example fastMRI axial FLAIR slice (`640 × 320`, 8% ACS center fraction):

| Method | NMSE ↓ | PSNR (dB) ↑ | SSIM ↑ |
| :--- | :---: | :---: | :---: |
| Zero-Filled RSS ($R = 4$) | `0.0267` | `31.98` | `0.8922` |
| ESPIRiT + CG-SENSE | `0.0159` | `34.23` | `0.9081` |
| **JSENSE (Joint Recon)** | **`0.0143`** | **`34.69`** | **`0.9126`** |

---

## Repository Structure

```text
jsense_mri_reconstruction/
├── assets/
│   └── reconstruction_comparison.png   # Visual comparison & 5x error maps on testdata.h5
├── data/
│   └── testdata.h5                     # Example 16-coil axial FLAIR brain slice (fastMRI)
├── tests/
│   └── test_sense_estimation.py        # Parity & edge-case tests for NumPy/PyTorch solvers
├── run_jsense.py                       # CLI pipeline, CG-SENSE solver, JSENSE loop, plotting
├── sense_estimation.py                 # 2D QR-orthonormal polynomial basis & batched LS solvers
├── utils.py                            # Equispaced k-space masks & fastMRI evaluation metrics
├── pyproject.toml                      # Package metadata, optional extras, CLI entry point
├── requirements.txt                    # Core runtime dependencies
└── LICENSE                             # MIT License
```

### Running Tests

```bash
pytest
```

---

## Data & Acknowledgements

- Example multi-coil brain k-space data in `data/testdata.h5` is sourced from the [fastMRI dataset](https://fastmri.org/) (NYU Langone Health / Meta AI Research).
- Initial ESPIRiT calibration uses [SigPy](https://sigpy.readthedocs.io/en/latest/).
- Orthonormal 2D polynomial basis construction adapts the QR normalization approach from [Melanie Gaillochet's MRI Reconstruction thesis codebase](https://github.com/Minimel/MasterThesis_MRI_Reconstruction).

## Citation

If you reference the JSENSE algorithm in academic work, please cite the original paper:

```bibtex
@article{ying2007jsense,
  title   = {Joint Image Reconstruction and Sensitivity Estimation in {SENSE} ({JSENSE})},
  author  = {Ying, Leslie and Sheng, Jinhua},
  journal = {Magnetic Resonance in Medicine},
  volume  = {57},
  number  = {6},
  pages   = {1196--1202},
  year    = {2007},
  doi     = {10.1002/mrm.21245}
}
```

## License

Released under the [MIT License](LICENSE).
