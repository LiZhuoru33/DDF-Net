"""DDF-Net | Dual-Domain Graph-Pixel Fusion Network for Iris Segmentation

Predict a binary iris mask or evaluate the released seed 2025 checkpoints.
Obtain permission from zhuoru_li@sjtu.edu.cn before using the code or the
authors' precomputed SGC graphs.

Examples
  python test.py --dataset Dis --input eye.jpg --output mask.png
  python test.py --dataset Ub --data-root data
  python test.py --data-root data --csv scores.csv
  python test.py --checkpoint checkpoint/Mi/seed_2025.pth --data-root data

For prediction, use a cropped eye image. White is iris, black is background.
The SGC graph is built in memory. No ground truth or cache files are needed.

For evaluation, place each split under data/Dis, data/Ub or data/Mi. Use
matching image/ and mask/ filenames (same stem), or trusted SGC files such
as iris_dis_graphs_test.dgl and iris_dis_graphs_test_meta.pkl. Only load
metadata that you trust. Pickle files can execute code when opened.

Tested with Python 3.10, torch 2.1.0, torchdata 0.7.0, DGL 2.2.1, NumPy 1.25.0,
SciPy 1.11.1 and matching CPU/CUDA builds. For raw images, install
scikit-image 0.19.3, opencv-python-headless 4.10.0.84 and Pillow 10.4.0.
"""

import argparse
import csv
import pickle
from pathlib import Path

import dgl
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import DDFNet


CHECKPOINTS = Path(__file__).resolve().parent / "checkpoint"
SEED = 2025
# Pixel branch channels, height and width before padding.
INPUTS = {"Dis": (1, 480, 640), "Ub": (3, 300, 400), "Mi": (3, 400, 400)}
METRICS = ("IoU", "F1", "E1", "Recall", "Precision", "Acc")


# Sparse graph construction uses only the eye image and its sampling index.
def read_rgb(path):
    from skimage import io

    image = io.imread(str(path))
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or image.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported image shape at {path}")
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    rgb = image[..., :3].astype(np.float32)
    if image.dtype == np.uint16 or (image.dtype == np.int32 and rgb.max() > 255):
        rgb /= 65535.0
    elif rgb.max() > 1.5:
        rgb /= 255.0
    return np.clip(rgb, 0, 1)


def normalize(x):
    x = x.astype(np.float32)
    low, high = float(x.min()), float(x.max())
    if high - low < 1e-6:
        return np.zeros_like(x)
    return (x - low) / (high - low + 1e-6)


def saliency(gray):
    import cv2

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    def gradient(size):
        dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=size)
        dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=size)
        return normalize(np.sqrt(dx * dx + dy * dy))

    strength = gradient(3) + 0.5 * gradient(7)
    cap = float(np.percentile(strength, 97))
    if cap < 1e-6:
        return np.zeros_like(gray)
    strength = np.clip(strength, 0, cap) / (cap + 1e-6)

    y, x = (np.linspace(0, 1, n, dtype=np.float32) for n in gray.shape)
    squared = (y[:, None] - 0.5) ** 2 + (x[None, :] - 0.5) ** 2
    center = normalize(np.exp(-squared / (2 * 0.28 * 0.28 + 1e-6)))
    radius = np.sqrt(squared) / np.sqrt(0.5)
    inner = 1 / (1 + np.exp(-(radius - 0.16) / (0.035 + 1e-6)))
    outer = 1 / (1 + np.exp(-(0.48 - radius) / (0.035 + 1e-6)))
    return normalize(strength * center * (1 + 1.5 * (inner * outer).astype(np.float32)))


def sample_pixels(rgb, scores, index):
    from skimage.segmentation import slic

    labels = slic(rgb, n_segments=100, compactness=5.0, sigma=0, start_label=0, channel_axis=-1)
    # Preserve row-major order within every superpixel.
    counts = np.bincount(labels.ravel())
    regions = np.split(np.argsort(labels.ravel(), kind="stable"), counts.cumsum()[:-1])
    weights = [scores.ravel()[region].astype(np.float64) for region in regions]
    complexity = np.array([w.mean() + w.max() for w in weights])
    if complexity.sum() <= 1e-12:
        complexity.fill(1)
    # Reserve one node per region, then assign the remainder by fractional quota.
    quotas = complexity / complexity.sum() * (930 - len(regions))
    budget = 1 + np.floor(quotas).astype(np.int64)
    order = np.argsort(-(quotas - np.floor(quotas)))
    budget[order[:930 - budget.sum()]] += 1

    rng = np.random.default_rng(2025 + index)
    samples = []
    for region, w, n in zip(regions, weights, budget):
        if n == 1:
            coords = np.column_stack(np.unravel_index(region, labels.shape))
            distance = ((coords - coords.mean(axis=0)) ** 2).sum(axis=1)
            samples.append(region[[distance.argmin()]])
        else:
            prob = w / w.sum() if w.sum() > 1e-12 else None
            # Sparse edges on small images can leave too few nonzero candidates.
            if prob is not None and np.count_nonzero(prob) < n <= len(region):
                prob += 1e-12
                prob /= prob.sum()
            chosen = rng.choice(len(region), size=n, replace=n > len(region), p=prob)
            samples.append(region[chosen])
    return np.column_stack(np.unravel_index(np.concatenate(samples), labels.shape))


def build_graph(rgb, index):
    """Only the image and its split index determine the graph."""
    from scipy.spatial import cKDTree
    from skimage import color

    gray = color.rgb2gray(rgb).astype(np.float32)
    coords = sample_pixels(rgb, saliency(gray), index)
    pos = (coords / gray.shape).astype(np.float32)
    intensities = gray[tuple(coords.T)]
    distances, neighbors = cKDTree(pos).query(pos, k=7)
    edges = {}
    for i, (row, dst) in enumerate(zip(distances, neighbors)):
        for distance, j in zip(row, dst):
            if i != j:
                weight = np.exp(-20.0 * distance)
                edges[i, j] = edges[j, i] = weight
    src, dst = np.asarray(list(edges), dtype=np.int64).T
    graph = dgl.graph((src, dst), num_nodes=len(pos))
    graph.ndata["feat"] = torch.from_numpy(np.column_stack((intensities, pos)))
    graph.ndata["pos"] = torch.from_numpy(pos)
    graph.edata["w"] = torch.from_numpy(np.asarray(list(edges.values()), dtype=np.float32))
    return graph


# Shared preprocessing and inference.
def padding(h, w):
    return (0, (-w) % 16, 0, (-h) % 16)


def prepare_image(image, dataset):
    """Apply the same pixel preprocessing to raw images and cached test images."""
    channels, h, w = INPUTS[dataset]
    x = torch.as_tensor(image)
    if x.ndim == 2:
        x = x[None]
    elif x.ndim == 3 and x.shape[0] not in (1, 3, 4):
        x = x.permute(2, 0, 1)
    if x.ndim != 3 or x.shape[0] not in (1, 3, 4):
        raise ValueError(f"Invalid image shape: {tuple(x.shape)}")
    normalize = x.dtype == torch.uint8 or x.max() > 2
    x = x[:3].float()
    if normalize:
        x = x / 255
    if channels == 1 and x.shape[0] == 3:
        x = x.mean(dim=0, keepdim=True)
    elif channels == 3 and x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    x = x.clamp(0, 1)
    if x.shape[-2:] != (h, w):
        x = F.interpolate(x[None], (h, w), mode="bilinear", align_corners=False)[0].clamp(0, 1)
    return F.pad(x, padding(h, w))


def read_checkpoint(dataset, path=None):
    if path is None and dataset not in INPUTS:
        raise ValueError("Select a dataset or a checkpoint")
    source = path or CHECKPOINTS / dataset / f"seed_{SEED}.pth"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    name = checkpoint.get("dataset")
    if name not in INPUTS or (dataset and name != dataset):
        raise ValueError(f"Unexpected dataset in {source}")
    if path is None and checkpoint["seed"] != SEED:
        raise ValueError(f"Unexpected seed in {source}")
    return checkpoint


def load_model(checkpoint, device):
    threshold = float(checkpoint["best_thr"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid checkpoint threshold")
    model = DDFNet(in_channels=INPUTS[checkpoint["dataset"]][0])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), threshold


@torch.inference_mode()
def predict_masks(model, graph, images, threshold):
    with torch.autocast(device_type=images.device.type, enabled=images.is_cuda):
        logits = model(graph, images)
        prob = logits.float().softmax(dim=1)[:, 1]
    if not torch.isfinite(prob).all():
        raise RuntimeError("Non-finite foreground probabilities")
    return prob > threshold


def read_eye(image_path, dataset):
    """Center smaller MICHE-I crops and remember the original image region."""
    rgb = read_rgb(image_path)
    height, width = rgb.shape[:2]
    _, h, w = INPUTS[dataset]
    crop = None
    if dataset == "Mi" and height <= h and width <= w and (height, width) != (h, w):
        top, left = (h - height) // 2, (w - width) // 2
        crop = (slice(top, top + height), slice(left, left + width))
        canvas = np.zeros((h, w, 3), dtype=rgb.dtype)
        canvas[crop] = rgb
        rgb = canvas

    return rgb, crop, (height, width)


def predict(image_path, checkpoint, device, index=0):
    """Build a graph in memory and return an original-size binary PIL image."""
    from PIL import Image

    dataset = checkpoint["dataset"]
    model, threshold = load_model(checkpoint, device)
    rgb, crop, (height, width) = read_eye(image_path, dataset)
    _, h, w = INPUTS[dataset]
    # Build SGC before the pixel branch resizes or pads its input.
    graph = build_graph(rgb, index).to(device)
    images = prepare_image(rgb.transpose(2, 0, 1), dataset)[None].to(device)
    masks = predict_masks(model, graph, images, threshold)

    # Remove network padding (four bottom rows for Ub) before restoring image size.
    mask = masks[0, :h, :w].to(torch.uint8).cpu().numpy() * 255
    if crop is not None:
        return Image.fromarray(mask[crop])
    return Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)


# Evaluation accepts raw labeled images or precomputed graphs.
def image_pairs(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def files(name):
        paths = [p for p in (folder / name).iterdir() if p.is_file() and p.suffix.lower() in extensions]
        by_stem = {p.stem: p for p in paths}
        if not paths or len(by_stem) != len(paths):
            raise ValueError(f"Expected files with unique stems in {folder / name}")
        return by_stem

    images, masks = files("image"), files("mask")
    unmatched = images.keys() ^ masks.keys()
    if unmatched:
        raise ValueError(f"Unpaired image or mask: {min(unmatched)}")
    # The index in the sorted test split determines the node sampling seed.
    return [(p, masks[p.stem]) for p in sorted(images.values(), key=lambda p: p.name)]


def read_mask(path, shape):
    import cv2
    from skimage import io

    mask = io.imread(str(path))
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask[..., :3], cv2.COLOR_RGB2GRAY)
    mask = (mask > 0).astype(np.uint8)
    if mask.shape != shape:
        mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(mask).long()


class IrisTestSet(Dataset):
    def __init__(self, root, dataset):
        self.dataset = dataset
        self.channels, h, w = INPUTS[dataset]
        self.size = (h, w)
        self.pad = padding(h, w)
        self.pairs = None
        name = f"iris_{dataset.lower()}_graphs_test"
        folders = [root / dataset, root / dataset / "sgc_alpha0p5_lambda20_N930_sp100", root]
        for folder in folders:
            graph_file = folder / f"{name}.dgl"
            if graph_file.is_file():
                self.graphs, _ = dgl.load_graphs(str(graph_file))
                with (folder / f"{name}_meta.pkl").open("rb") as f:
                    meta = pickle.load(f)
                self.images, self.masks = meta["image"], meta["mask"]
                if not self.graphs or not (len(self.graphs) == len(self.images) == len(self.masks)):
                    raise ValueError(f"Inconsistent graph, image and mask counts under {folder}")
                return
        # Only accept a flat image/ and mask/ root when one model is selected.
        for folder in folders:
            if (folder / "image").is_dir() and (folder / "mask").is_dir():
                self.pairs = image_pairs(folder)
                return
        raise FileNotFoundError(f"No SGC files or paired image/ and mask/ folders for {dataset} in {root}")

    def __len__(self):
        return len(self.pairs) if self.pairs is not None else len(self.graphs)

    def __getitem__(self, index):
        if self.pairs is not None:
            image_path, mask_path = self.pairs[index]
            rgb, crop, original_size = read_eye(image_path, self.dataset)
            graph = build_graph(rgb, index)
            image = rgb.transpose(2, 0, 1)
            mask = read_mask(mask_path, original_size)
            if crop is not None:
                target = mask.new_zeros(self.size)
                target[crop] = mask
                mask = target
        else:
            graph, image, mask = self.graphs[index], self.images[index], self.masks[index]
        x = prepare_image(image, self.dataset)
        y = torch.as_tensor(mask).squeeze()
        if y.ndim != 2 or not ((y == 0) | (y == 1) | (y == 255)).all():
            raise ValueError(f"Expected a binary iris mask at index {index}")
        if y.shape != self.size:
            y = F.interpolate(y[None, None].float(), self.size, mode="nearest")[0, 0]
        return graph, x, F.pad(y > 0, self.pad)


def collate(samples):
    graphs, images, masks = zip(*samples)
    # Whitelist inference fields. Legacy DGL files may also hold GT node labels.
    graph = dgl.batch(graphs, ndata=["feat", "pos"], edata=["w"])
    return graph, torch.stack(images), torch.stack(masks)


@torch.inference_mode()
def evaluate(checkpoint, loader, device):
    dataset = checkpoint["dataset"]
    model, threshold = load_model(checkpoint, device)
    tp = fp = fn = tn = 0
    error = 0.0
    for graph, images, masks in loader:
        pred = predict_masks(model, graph.to(device), images.to(device), threshold)
        masks = masks.to(device)
        tp += (pred & masks).sum().item()
        fp += (pred & ~masks).sum().item()
        fn += (~pred & masks).sum().item()
        tn += (~pred & ~masks).sum().item()
        error += (pred != masks).flatten(1).float().mean(1).sum().item()

    return dict(
        dataset=dataset, seed=checkpoint["seed"], threshold=threshold, images=len(loader.dataset),
        IoU=tp / max(tp + fp + fn, 1), F1=2 * tp / max(2 * tp + fp + fn, 1),
        E1=error / len(loader.dataset), Recall=tp / max(tp + fn, 1),
        Precision=tp / max(tp + fp, 1), Acc=(tp + tn) / (tp + tn + fp + fn),
        TP=tp, FP=fp, FN=fn, TN=tn,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="One eye image for prediction")
    inputs.add_argument("--data-root", type=Path, help="Test datasets for evaluation")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--dataset", choices=INPUTS, help="Select a model (evaluation defaults to all three)")
    weights.add_argument("--checkpoint", type=Path, help="One released .pth file")
    parser.add_argument("--output", type=Path, help="PNG mask (default: <input_stem>_mask.png)")
    parser.add_argument("--index", type=int, help="Zero-based image index for SGC sampling (default: 0)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="cpu or cuda:N")
    parser.add_argument("--csv", type=Path, help="Save per-dataset metrics as fractions and pixel counts")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.input:
        if not (args.dataset or args.checkpoint):
            parser.error("--input requires --dataset or --checkpoint")
        if args.csv or (args.index is not None and args.index < 0):
            parser.error("Use a non-negative --index and omit --csv for a single image")
        if not args.input.is_file():
            parser.error(f"Image not found: {args.input}")
        output = args.output or args.input.with_name(args.input.stem + "_mask.png")
        if output.suffix.lower() != ".png" or (output.exists() and output.samefile(args.input)):
            parser.error("Choose a PNG output path different from the input image")
        ckpt = read_checkpoint(args.dataset, args.checkpoint)
        mask = predict(args.input, ckpt, device, args.index or 0)
        output.parent.mkdir(parents=True, exist_ok=True)
        mask.save(output)
        print(f"{ckpt['dataset']}  seed={ckpt['seed']}  mask={output}  size={mask.width}x{mask.height}")
        return

    if args.output or args.index is not None:
        parser.error("--output and --index require --input")
    if args.csv and args.csv.suffix.lower() != ".csv":
        parser.error("Use a .csv file for the metrics")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    all_datasets = not (args.dataset or args.checkpoint)
    if all_datasets and (args.data_root / "image").is_dir():
        parser.error("Select --dataset for a single raw image/ and mask/ directory")
    results = []
    for name in (INPUTS if all_datasets else [args.dataset]):
        ckpt = read_checkpoint(name, args.checkpoint)
        dataset = ckpt["dataset"]
        loader = DataLoader(IrisTestSet(args.data_root, dataset), batch_size=4, collate_fn=collate)
        print(f"\n{dataset}  images={len(loader.dataset)}  device={device}")
        row = evaluate(ckpt, loader, device)
        del loader
        results.append(row)
        scores = "  ".join(f"{k}={100 * row[k]:.4f}%" for k in METRICS)
        print(f"seed={row['seed']}  threshold={row['threshold']:.3f}  {scores}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
