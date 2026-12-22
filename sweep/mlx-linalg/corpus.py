"""The five ml-explore/mlx linalg Metal kernels (Isalia20).

Pin is the SVD commit, the first that contains all five:

  cholesky.metal, cholesky_mpp.metal   mlx #5190
  qr.metal                             mlx #5195
  svd.metal, svd_bidiagonal.metal      mlx #5197

Sources are fetched at run time and are not committed. MLX is MIT
(Copyright (c) 2023 Apple Inc.). The pin and this file list are the corpus.
"""

MLX_REPO = "https://github.com/ml-explore/mlx"
MLX_SHA = "5f50585850b0dea0691b7c87c3cbefabb40f464b"
KERNELS = "mlx/backend/metal/kernels"
FILES = (
    "cholesky.metal",
    "cholesky_mpp.metal",
    "qr.metal",
    "svd.metal",
    "svd_bidiagonal.metal",
)
