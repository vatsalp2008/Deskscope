"""Fine-tunes a CNN on crops of your own objects and exports it to ONNX.

Crops are laid out one folder per label:

    <crops>/train/<label>/*.png

A fixed share of each label's crops is held out for validation. The network
is torchvision's ResNet18, pretrained on ImageNet, with a new final layer for
your labels, fine-tuned end to end. It is exported with a softmax on the end,
so it returns one probability per label, as <out>/object_classifier.onnx, with
the labels in output order in <out>/object_classifier.labels.txt.

Why ResNet18 rather than MobileNetV3-Small: the embedding recogniser runs the
same ImageNet ResNet18 untrained, so comparing the two isolates what
fine-tuning on your objects adds. Its plain convolution, batch-norm and ReLU
layers also fine-tune steadily on a few dozen images per label. MobileNetV3's
advantage, about a tenth of the arithmetic, matters on a phone; on a laptop
CPU a ResNet18 pass over one crop takes about 12 ms, and a desk holds a
handful of objects.

Usage: uv run train_classifier.py --crops DIR [--epochs N] [--out DIR]
"""

import argparse
import copy
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset

from onnx_export import OPSET, export, max_difference
from preprocess import INPUT_SIZE, read_bgr, to_tensor

REPO = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def find_crops(train_dir: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    """The labels (sorted folder names) and every (image path, label index)."""
    labels = sorted(p.name for p in train_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(labels) < 2:
        raise SystemExit(f"{train_dir} needs at least two label folders, found {len(labels)}")
    samples = []
    for index, label in enumerate(labels):
        files = sorted(p for p in (train_dir / label).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise SystemExit(f"{train_dir / label} has no images")
        samples += [(p, index) for p in files]
    return labels, samples


def split(samples: list[tuple[Path, int]], fraction: float, rng: random.Random):
    """Holds out `fraction` of each label's crops, at least one wherever a label has two."""
    by_label: dict[int, list[tuple[Path, int]]] = {}
    for s in samples:
        by_label.setdefault(s[1], []).append(s)
    train, val = [], []
    for items in by_label.values():
        items = items[:]
        rng.shuffle(items)
        n_val = max(1, round(len(items) * fraction)) if len(items) >= 2 and fraction > 0 else 0
        val += items[:n_val]
        train += items[n_val:]
    return train, val


def augment(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random variation of one crop, for training on a few photos per label.

    Objects lie on a desk under a camera looking down, so they appear at any
    rotation and either way up; the crop around them shifts and scales from
    frame to frame; and the lighting changes over the day.
    """
    h, w = bgr.shape[:2]
    # any rotation; replicating the border keeps the corners desk-coloured
    # instead of black, which would itself be a learnable cue
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), 1.0)
    out = cv2.warpAffine(bgr, turn, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1, :]

    # scale and crop: keep 60-100% of the area, aspect within 3:4 and 4:3
    area = rng.uniform(0.6, 1.0) * h * w
    aspect = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
    cw = int(np.clip(round(np.sqrt(area * aspect)), 1, w))
    ch = int(np.clip(round(np.sqrt(area / aspect)), 1, h))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    out = np.ascontiguousarray(out[y0:y0 + ch, x0:x0 + cw])

    # colour: brightness, contrast, saturation, and a small hue shift
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.75, 1.25)
    hsv[..., 2] *= rng.uniform(0.75, 1.25)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    mean = out.mean()
    out = (out - mean) * rng.uniform(0.75, 1.25) + mean
    return np.clip(out, 0, 255).astype(np.uint8)


class Crops(Dataset):
    """Crops held in memory, preprocessed exactly as the C++ side does."""

    def __init__(self, samples: list[tuple[Path, int]], train: bool, seed: int):
        self.images = [read_bgr(p) for p, _ in samples]
        self.targets = [t for _, t in samples]
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        image = augment(self.images[i], self.rng) if self.train else self.images[i]
        return torch.from_numpy(to_tensor(image)[0]), self.targets[i]


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_classifier(n_labels: int) -> nn.Module:
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_labels)
    return model


def run_epoch(model, loader, loss_fn, device, optimiser=None) -> tuple[float, float]:
    """One pass over loader; trains when given an optimiser. Returns (loss, accuracy)."""
    model.train(optimiser is not None)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(optimiser is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if optimiser is not None:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
    return total_loss / seen, correct / seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--crops", type=Path, required=True,
                        help="folder holding train/<label>/*.png")
    parser.add_argument("--epochs", type=int, default=20, help="passes over the data (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=REPO / "models",
                        help="folder for object_classifier.onnx and its labels (default: %(default)s)")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="share of each label's crops held out (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=16, help="(default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="(default: %(default)s)")
    args = parser.parse_args()

    # Fixed seeds make the split, the augmentation and the initial weights
    # repeatable. Some GPU kernels are not bit-for-bit deterministic, so
    # results on MPS or CUDA can still differ slightly between runs.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    labels, samples = find_crops(args.crops / "train")
    train_samples, val_samples = split(samples, args.val_fraction, random.Random(args.seed))
    device = pick_device()
    print(f"{len(labels)} labels, {len(train_samples)} training and {len(val_samples)} validation crops, "
          f"on {device}")

    train_set = Crops(train_samples, train=True, seed=args.seed)
    # batch norm cannot train on a final batch of one image, so drop a short last batch
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=len(train_set) > args.batch_size,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(Crops(val_samples, train=False, seed=args.seed), batch_size=args.batch_size)

    model = build_classifier(len(labels)).to(device)
    # The new final layer starts from random weights and needs to move fast;
    # the pretrained layers only need adjusting, and a high rate would wipe
    # out what ImageNet taught them before the few crops here can replace it.
    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    optimiser = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}],
                                  weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(1, args.epochs))
    # label smoothing: with this little data the network would otherwise
    # drive its probabilities to 0 and 1, which says nothing about how sure
    # it really is on an object it has not seen from this angle
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_state, best_key = copy.deepcopy(model.state_dict()), (-1.0, 0.0)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimiser)
        schedule.step()
        line = f"epoch {epoch:3d}  train loss {train_loss:.3f} acc {train_acc:.3f}"
        if val_samples:
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
            line += f"  val loss {val_loss:.3f} acc {val_acc:.3f}"
            # best validation accuracy, ties broken by the lower loss
            if (val_acc, -val_loss) > best_key:
                best_key, best_state = (val_acc, -val_loss), copy.deepcopy(model.state_dict())
        else:
            best_state = copy.deepcopy(model.state_dict())
        print(line)
    model.load_state_dict(best_state)

    # Export with the softmax built in, so C++ reads probabilities directly.
    deployed = nn.Sequential(model, nn.Softmax(dim=1)).cpu().eval()
    model_path = args.out / "object_classifier.onnx"
    export(deployed, model_path, input_name="image", output_name="probabilities")
    labels_path = args.out / "object_classifier.labels.txt"
    labels_path.write_text("".join(f"{label}\n" for label in labels))

    check = [to_tensor(read_bgr(p)) for p, _ in (val_samples or train_samples)[:8]]
    worst = max_difference(deployed, model_path, check)
    if val_samples:
        print(f"best validation accuracy {best_key[0]:.3f}")
    print(f"wrote {model_path} (opset {OPSET}, input 1x3x{INPUT_SIZE[1]}x{INPUT_SIZE[0]}, "
          f"output 1x{len(labels)}) and {labels_path}")
    print(f"ONNX Runtime against PyTorch on {len(check)} crops: max abs difference {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("the exported network does not match PyTorch")


if __name__ == "__main__":
    main()
