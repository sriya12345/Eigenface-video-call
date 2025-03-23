"""Compute an eigenface (PCA) basis from a folder of face images.

The basis is saved as two .npy files that ``reconstruction_vis.py`` and
``server.py`` load: an eigenfaces matrix (columns are eigenfaces, sorted by
descending eigenvalue) and a mean face vector.

Example
-------
    python train_pca.py --data data/dataset --out weights --prefix full
    python train_pca.py --data data/dataset --out weights --prefix small --limit 500

This produces ``weights/full_eigen_faces.npy`` and ``weights/full_mean_faces.npy``.
"""

import argparse
import os

import cv2
import numpy as np
from tqdm import tqdm

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


def is_image_file(filename: str) -> bool:
    return filename.lower().endswith(IMAGE_EXTENSIONS)


def load_images(base_dir: str, target_dim, limit: int) -> np.ndarray:
    """Recursively load and grayscale-resize every image under ``base_dir``."""
    images = []
    for root, _, files in os.walk(base_dir):
        for name in sorted(files):
            if not is_image_file(name):
                continue
            img = cv2.imread(os.path.join(root, name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            images.append(cv2.resize(img, target_dim))
            if 0 < limit == len(images):
                return np.array(images)
    if not images:
        raise SystemExit(f"No images found under {base_dir!r}")
    return np.array(images)


def principal_component_analysis(x: np.ndarray):
    """Return (eigen_values, eigen_faces, preserved_variance, mean_face).

    Uses the ``X X^T`` trick so the eigendecomposition is on an
    (n_images x n_images) matrix instead of the much larger pixel covariance.
    """
    total_images = x.shape[0]
    flattened = x.reshape(total_images, -1).astype(np.float64)

    mean_face = np.mean(flattened, axis=0)
    centered = flattened - mean_face

    covariance = np.dot(centered, centered.T) / total_images
    eigen_values, eigen_vectors_small = np.linalg.eig(covariance)

    # Map the small-matrix eigenvectors back to pixel space and normalise.
    eigen_vectors = np.dot(centered.T, eigen_vectors_small)
    eigen_vectors = eigen_vectors / np.linalg.norm(eigen_vectors, axis=0)

    order = np.argsort(eigen_values)[::-1]
    eigen_values = eigen_values[order].real
    eigen_vectors = eigen_vectors[:, order].real

    preserved_variance = np.sum(eigen_values) / np.sum(eigen_values)
    return eigen_values, eigen_vectors, preserved_variance, mean_face


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PCA eigenface basis.")
    parser.add_argument("--data", required=True, help="Folder of face images (searched recursively).")
    parser.add_argument("--out", default="weights", help="Output folder for the .npy files.")
    parser.add_argument("--prefix", default="eigen", help="Filename prefix for the outputs.")
    parser.add_argument("--size", type=int, default=120, help="Square face size in pixels (default 120).")
    parser.add_argument("--limit", type=int, default=-1, help="Max images to use (-1 for all).")
    args = parser.parse_args()

    target_dim = (args.size, args.size)
    print(f"Loading images from {args.data} ...")
    images = load_images(args.data, target_dim, args.limit)
    print(f"Loaded {len(images)} images of shape {target_dim}.")

    print("Running PCA (this can take a while for large datasets) ...")
    _, eigen_faces, _, mean_face = principal_component_analysis(images)

    os.makedirs(args.out, exist_ok=True)
    eig_path = os.path.join(args.out, f"{args.prefix}_eigen_faces.npy")
    mean_path = os.path.join(args.out, f"{args.prefix}_mean_faces.npy")
    np.save(eig_path, eigen_faces)
    np.save(mean_path, mean_face)
    print(f"Saved {eig_path}  (shape {eigen_faces.shape})")
    print(f"Saved {mean_path} (shape {mean_face.shape})")


if __name__ == "__main__":
    main()
