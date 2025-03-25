# Eigenface Video Call

Send a face over a network without sending the pixels. Each webcam frame is
reduced to a short vector of PCA coefficients (weights on a shared set of
"eigenfaces"), transmitted, and the face is rebuilt on the other side from the
same basis.

A 120×120 grayscale face is 14,400 bytes. With `k = 580` float32 coefficients
the payload is ~2,320 bytes — about 84% smaller.

## How it works

A face is modelled as `mean_face + a weighted sum of eigenfaces`. If both ends
already have the eigenfaces, only the weights need to travel.

1. Detect the face in a frame (YOLOv8-face).
2. Crop, grayscale, resize to 120×120.
3. Compress: `coeffs = Eᵀ (x − mean)` → `k` numbers.
4. Reconstruct: `x̂ = E · coeffs + mean`.

`E` (the eigenfaces) and `mean` come from PCA over a set of face images.

## Layout

```
train_pca.py            Build the eigenface basis from a folder of faces
reconstruction_vis.py   Webcam viewer: original vs. reconstruction, live loss
server.py               Peer-to-peer call over UDP (sends coefficients only)
notebooks/pca.ipynb     Original exploration notebook
models/                 YOLOv8-face weights        (git-ignored)
weights/                Eigenface + mean .npy       (git-ignored)
data/                   Face images: data/men, data/women  (git-ignored)
```

`models/`, `weights/`, and `data/` hold large binaries and are kept out of git.

## Setup

```bash
pip install -r requirements.txt
```

## Assets

- **Detector:** `models/yolov8n-face-lindevs.pt`.
- **Dataset:** cropped face images under `data/men/<person>/` and
  `data/women/<person>/`.
- **Eigenface basis:** build it from the dataset:

  ```bash
  python train_pca.py --data data --out weights --prefix p3 --limit 500
  ```

  This writes `weights/p3_eigen_faces.npy` and `weights/p3_mean_faces.npy`.
  Use `--limit -1` for the full dataset. `server.py` defaults to the `p3_*`
  basis and `reconstruction_vis.py` to `p4_*`; change the path constants at the
  top of each script to use a different one.

## Usage

Local viewer (original vs. reconstruction, with loss and compression %). Press
`q` to quit:

```bash
python reconstruction_vis.py
```

Peer-to-peer call — run on two machines on the same network. Set `IP`,
`FRIEND_IP`, `PORT`, and the names at the top of `server.py`, then run it on
both ends:

```bash
python server.py
```

## Choosing k

`k` sets the quality/size trade-off. On a basis of ~8,000–9,000 eigenfaces:

| k        | Reconstruction loss | Notes                            |
|----------|---------------------|----------------------------------|
| 800–1000 | ~8–9%               | high fidelity, larger payload    |
| ~580     | ~10–11%             | good quality at ~84% compression |
| ~400     | ~15–17%             | visible degradation              |

`k ≈ 500–600` was the practical choice for real-time use.

## What the experiments showed

Reconstruction quality depends heavily on the training set:

| Basis                | Full-face loss | Notes                          |
|----------------------|----------------|--------------------------------|
| Full dataset (M+W)   | ~13–17%        | best; holds up under movement  |
| Single gender        | ~20–30%        | blurrier, generalizes less     |
| ~500 images          | ~40–50%        | structure kept, detail lost    |
| ~20 images (k=7)     | huge           | breaks down; new faces fail    |

Two failure modes are consistent across every basis: covering part of the face
and large head rotations both push the loss up sharply. Eigenfaces are linear
and frontal — they capture overall aligned face structure, not occlusion or
out-of-distribution poses. More and more diverse training data helps; too little
generalizes poorly to unseen faces.
