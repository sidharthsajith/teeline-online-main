"""
Prototypical Network training for Teeline shorthand recognition.

Usage:
    python train.py

Outputs:
    best_model.pth      — best checkpoint (by val accuracy)
    prototypes.npz      — per-class mean embeddings over full training set
    training_curves.png — loss / accuracy plots
"""

import contextlib
import os
import random

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import matplotlib.pyplot as plt

from model import EmbeddingNet, val_transform, IMG_SIZE, DEVICE, IDX_TO_WORD

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ── Paths ────────────────────────────────────────────────────────────────────
TRAIN_ROOT = "dataset/train"
VAL_ROOT   = "dataset/val"

# ── Hyper-parameters ─────────────────────────────────────────────────────────
N_WAY              = 20    # use all 20 classes every episode
K_SHOT             = 5     # support images per class per episode
QUERY_SHOT         = 10    # query images per class per episode
EPOCHS             = 80
EPISODES_PER_EPOCH = 100
VAL_EPISODES       = 50
LR                 = 1e-3
WEIGHT_DECAY       = 1e-4
COMPILE_MODEL      = True  # torch.compile — adds ~60s warmup, then ~30% faster per epoch

# ── GPU / AMP config ─────────────────────────────────────────────────────────
_ON_CUDA  = DEVICE.type == "cuda"

# Ada Lovelace (RTX 4000 Ada) supports BF16 natively — no GradScaler needed.
# Older NVIDIA GPUs fall back to FP16 and use GradScaler.
USE_AMP   = _ON_CUDA
AMP_DTYPE = (
    torch.bfloat16
    if USE_AMP and torch.cuda.is_bf16_supported()
    else torch.float16
)
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16

# DataLoader worker count — saturate the GPU with prefetched batches.
_NUM_WORKERS = min(8, os.cpu_count() or 4) if _ON_CUDA else 0
_PIN_MEM     = _ON_CUDA


def _amp():
    """Fresh autocast context — must be created each use, not reused."""
    if USE_AMP:
        return torch.autocast("cuda", dtype=AMP_DTYPE)
    return contextlib.nullcontext()


# ── Augmentation ─────────────────────────────────────────────────────────────
# No horizontal flip — Teeline strokes are directional/asymmetric.
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(20),
    transforms.RandomAffine(0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x + 0.02 * torch.randn_like(x)),
    transforms.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
])


# ── Dataset ───────────────────────────────────────────────────────────────────
class StrokeDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        self.transform = transform
        raw = [
            d for d in os.listdir(root_dir)
            if d.startswith("class_") and os.path.isdir(os.path.join(root_dir, d))
        ]
        # Numeric sort so class_0 < class_1 < … < class_19 (not lexicographic)
        self.classes = sorted(raw, key=lambda x: int(x.split("_")[1]))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: list[tuple[str, int]] = []
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            for name in sorted(os.listdir(cls_dir)):
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(cls_dir, name), self.class_to_idx[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return (self.transform(img) if self.transform else img), label


# ── Episodic Sampler ──────────────────────────────────────────────────────────
class EpisodicSampler:
    """Yields lists of indices forming one N-way K-shot episode per call."""

    def __init__(
        self,
        dataset: StrokeDataset,
        n_way: int,
        k_shot: int,
        query_shot: int,
        episodes: int,
    ):
        self.n_way = n_way
        self.k_shot = k_shot
        self.query_shot = query_shot
        self.episodes = episodes

        self.class_indices: dict[int, list[int]] = {}
        for i, (_, lbl) in enumerate(dataset.samples):
            self.class_indices.setdefault(lbl, []).append(i)

        self.classes = sorted(self.class_indices)
        if len(self.classes) < n_way:
            raise ValueError(f"Only {len(self.classes)} classes but n_way={n_way}")

        need = k_shot + query_shot
        short = [c for c in self.classes if len(self.class_indices[c]) < need]
        if short:
            raise ValueError(f"Classes {short} have fewer than {need} samples")

    def __iter__(self):
        for _ in range(self.episodes):
            chosen = random.sample(self.classes, self.n_way)
            support, query = [], []
            for c in chosen:
                sampled = random.sample(self.class_indices[c], self.k_shot + self.query_shot)
                support.extend(sampled[: self.k_shot])
                query.extend(sampled[self.k_shot :])
            yield support + query

    def __len__(self) -> int:
        return self.episodes


def collate_episode(batch, n_way: int, k_shot: int, query_shot: int):
    imgs   = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])
    n_sup  = n_way * k_shot
    return imgs[:n_sup], labels[:n_sup], imgs[n_sup:], labels[n_sup:]


# ── Loss ──────────────────────────────────────────────────────────────────────
def proto_loss(
    s_emb: torch.Tensor,
    s_lbl: torch.Tensor,
    q_emb: torch.Tensor,
    q_lbl: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    classes = torch.unique(s_lbl)
    protos  = torch.stack([s_emb[s_lbl == c].mean(0) for c in classes])
    dists   = torch.cdist(q_emb, protos) ** 2
    log_p   = F.log_softmax(-dists, dim=1)

    lbl_map = {c.item(): i for i, c in enumerate(classes)}
    targets = torch.tensor([lbl_map[l.item()] for l in q_lbl], device=DEVICE)

    loss = F.nll_loss(log_p, targets)
    acc  = (log_p.argmax(1) == targets).float().mean()
    return loss, acc


# ── Train / Eval loop ─────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer=None, scaler=None) -> tuple[float, float]:
    training   = optimizer is not None
    model.train(training)
    total_loss = total_acc = 0.0
    desc = "Train" if training else "Val  "

    for s_img, s_lbl, q_img, q_lbl in tqdm(loader, desc=desc, leave=False):
        # non_blocking overlaps H→D transfer with previous GPU kernel
        s_img = s_img.to(DEVICE, non_blocking=True)
        s_lbl = s_lbl.to(DEVICE, non_blocking=True)
        q_img = q_img.to(DEVICE, non_blocking=True)
        q_lbl = q_lbl.to(DEVICE, non_blocking=True)

        if training:
            with _amp():
                s_emb, q_emb = model(s_img), model(q_img)
                loss, acc    = proto_loss(s_emb, s_lbl, q_emb, q_lbl)

            # set_to_none skips zero-fill; marginally faster than zero_grad()
            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        else:
            with torch.no_grad(), _amp():
                s_emb, q_emb = model(s_img), model(q_img)
                loss, acc    = proto_loss(s_emb, s_lbl, q_emb, q_lbl)

        total_loss += loss.item()
        total_acc  += acc.item()

    n = len(loader)
    return total_loss / n, total_acc / n


# ── Prototype builder ─────────────────────────────────────────────────────────
def build_prototypes(model, dataset: StrokeDataset) -> dict[int, np.ndarray]:
    """Average embedding per class over the full dataset."""
    model.eval()
    batch_size = 256 if _ON_CUDA else 128
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=_NUM_WORKERS,
        pin_memory=_PIN_MEM,
        persistent_workers=(_NUM_WORKERS > 0),
    )
    all_emb, all_lbl = [], []
    with torch.no_grad(), _amp():
        for imgs, lbls in tqdm(loader, desc="Building prototypes"):
            all_emb.append(model(imgs.to(DEVICE, non_blocking=True)).cpu())
            all_lbl.append(lbls)
    all_emb = torch.cat(all_emb)
    all_lbl = torch.cat(all_lbl)
    return {
        c.item(): all_emb[all_lbl == c].mean(0).numpy()
        for c in all_lbl.unique()
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # cuDNN kernel auto-tuning — worthwhile for fixed input size (84×84)
    if _ON_CUDA:
        torch.backends.cudnn.benchmark     = True
        torch.backends.cudnn.deterministic = False
        torch.cuda.empty_cache()
        props = torch.cuda.get_device_properties(0)
        print(f"GPU : {props.name}  ({props.total_memory // 2**20} MB VRAM)")
        print(f"AMP : {AMP_DTYPE}  |  scaler: {USE_SCALER}")

    print(f"Device : {DEVICE}")
    print(f"Workers: {_NUM_WORKERS}  |  pin_memory: {_PIN_MEM}\n")
    print("Class mapping (class_N → word):")
    for i, w in IDX_TO_WORD.items():
        print(f"  class_{i:02d} → {w}")

    train_ds = StrokeDataset(TRAIN_ROOT, train_transform)
    val_ds   = StrokeDataset(VAL_ROOT,   val_transform)
    print(f"\nTrain: {len(train_ds)} images  |  Val: {len(val_ds)} images  |  Classes: {len(train_ds.classes)}\n")

    cfn = lambda b: collate_episode(b, N_WAY, K_SHOT, QUERY_SHOT)
    _loader_kw = dict(
        collate_fn=cfn,
        num_workers=_NUM_WORKERS,
        pin_memory=_PIN_MEM,
        persistent_workers=(_NUM_WORKERS > 0),
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=EpisodicSampler(train_ds, N_WAY, K_SHOT, QUERY_SHOT, EPISODES_PER_EPOCH),
        **_loader_kw,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=EpisodicSampler(val_ds, N_WAY, K_SHOT, QUERY_SHOT, VAL_EPISODES),
        **_loader_kw,
    )

    model     = EmbeddingNet(in_ch=1, base=64, emb_dim=512, dropout=0.1).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    scaler    = torch.cuda.amp.GradScaler(enabled=USE_SCALER)

    if COMPILE_MODEL and _ON_CUDA:
        print("Compiling model with torch.compile … (one-time, ~30-60 s)")
        model = torch.compile(model)

    best_val_acc = 0.0
    hist: dict[str, list[float]] = {"t_loss": [], "v_loss": [], "t_acc": [], "v_acc": []}

    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        t_loss, t_acc = run_epoch(model, train_loader, optimizer, scaler)
        v_loss, v_acc = run_epoch(model, val_loader)
        scheduler.step()

        hist["t_loss"].append(t_loss); hist["t_acc"].append(t_acc)
        hist["v_loss"].append(v_loss); hist["v_acc"].append(v_acc)

        print(f"  train  loss={t_loss:.4f}  acc={t_acc:.4f}")
        print(f"  val    loss={v_loss:.4f}  acc={v_acc:.4f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            # Save underlying module state dict (works whether compiled or not)
            state = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
            torch.save(state, "best_model.pth")
            print("  -> saved best_model.pth")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(hist["t_loss"], label="Train"); ax1.plot(hist["v_loss"], label="Val")
    ax1.set_title("Loss"); ax1.legend()
    ax2.plot(hist["t_acc"], label="Train"); ax2.plot(hist["v_acc"], label="Val")
    ax2.set_title("Accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png")
    print("\nSaved training_curves.png")

    # Build and persist prototypes from the full training set
    print("\nBuilding class prototypes from training set …")
    clean_model = EmbeddingNet(in_ch=1, base=64, emb_dim=512, dropout=0.1).to(DEVICE)
    clean_model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE, weights_only=True))
    protos = build_prototypes(clean_model, StrokeDataset(TRAIN_ROOT, val_transform))
    np.savez("prototypes.npz", **{str(k): v for k, v in protos.items()})
    print("Saved prototypes.npz")

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
