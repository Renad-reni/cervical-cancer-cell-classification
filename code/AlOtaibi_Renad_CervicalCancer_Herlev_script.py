# -*- coding: utf-8 -*-
# Exported from the Colab notebook (Google Colab only: Drive paths, GPU). Cells appear in notebook order.

# ## Cell 1: Environment check (Drive + CUDA)

# ===== Cell 1: Environment check (Drive + CUDA) =====
from google.colab import drive
drive.mount('/content/drive')
import os, sys, time, torch

USE_CUDA = torch.cuda.is_available()
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA available:", USE_CUDA)
if USE_CUDA:
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | memory {p.total_memory / 1e9:.1f} GB | CUDA {torch.version.cuda}")
    x = torch.randn(2048, 2048, device="cuda"); t0 = time.time(); float((x @ x).sum()); print(f"GPU self-test OK ({time.time() - t0:.2f}s)")
else:
    print("WARNING: no GPU -> Runtime > Change runtime type > T4 GPU, then reconnect. Training cells refuse to run on CPU.")
print("smear2005.zip in My Drive root:", os.path.isfile("/content/drive/MyDrive/smear2005.zip"))


# ## Cell 2: Configuration, imports, seeds, paths, helpers


import os, re, json, math, copy, glob, shutil, random, subprocess, warnings, time
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, roc_curve, confusion_matrix
warnings.filterwarnings("ignore"); cv2.setNumThreads(1)

QUICK = False  # True = fast smoke test (few epochs, one seed). Final results: False
SEED, PRIMARY_SEED = 42, 42
CLS_SEEDS = [42] if QUICK else [42, 43, 44]
SEG_EPOCHS = 12 if QUICK else 40
CLS_EPOCHS = 6 if QUICK else 25
CLS_PATIENCE = 7
NUM_WORKERS = 0  # 0 = safest in Colab (no hanging); augmentation is cheap enough
ALLOW_CPU = False
USE_GRADCAM_LIB = False  # True = try the pytorch-grad-cam package (falls back to built-in hooks)
IMG, CLS_IMG, IGN = 256, 224, 255
PRETRAINED = True
NAMES2, NAMES3 = ["resnet50", "vit_b_16"], ["background", "cytoplasm", "nucleus"]
USE_CUDA = torch.cuda.is_available(); DEVICE = "cuda" if USE_CUDA else "cpu"

DS_DRIVE = "/content/drive/MyDrive/Herlev_Dataset_v2"
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"
LOCAL = "/content/ckpt_local_v2_clean"
DS_LOCAL = "/content/herlev_data_local"
DIRS = {k: f"{BASE}/{k}" for k in ["cache", "models", "seg_outputs", "results", "figures", "onnx"]}
[os.makedirs(p, exist_ok=True) for p in list(DIRS.values()) + [LOCAL]]
T0 = time.time()

def tick(msg=""):
    print(f"[{time.time() - T0:7.1f}s] {msg}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def need_gpu():
    assert USE_CUDA or ALLOW_CPU, "No GPU: enable T4 (Runtime > Change runtime type) or set ALLOW_CPU = True"

set_seed(SEED)

class Scaler:  # GradScaler wrapper: harmless no-op when CUDA is unavailable
    def __init__(self):
        self.s = torch.amp.GradScaler("cuda") if USE_CUDA else None
    def scale(self, l):
        return self.s.scale(l) if self.s else l
    def unscale_(self, o):
        return self.s.unscale_(o) if self.s else None
    def step(self, o):
        return self.s.step(o) if self.s else o.step()
    def update(self):
        return self.s.update() if self.s else None

def save_pt(obj, drive_path):
    lp = os.path.join(LOCAL, os.path.basename(drive_path)); torch.save(obj, lp)
    try:
        shutil.copy2(lp, drive_path)
    except Exception as e:
        print("[warn] Drive write failed:", e, "(kept locally in", lp, ")")

def load_pt(drive_path):
    for p in (os.path.join(LOCAL, os.path.basename(drive_path)), drive_path):
        if os.path.exists(p):
            return torch.load(p, map_location=DEVICE, weights_only=False)
    return None

tick(f"config ready | device {DEVICE} | QUICK={QUICK} | seeds {CLS_SEEDS} | project: {BASE}")


# ## Cell 3: Prepare the dataset (extract locally = fast, then sync to Drive)


import zipfile
ZIP_PATH = "/content/drive/MyDrive/smear2005.zip"
SUBPATH = "smear2005/New database pictures"
DATA_LOCAL, DATA_DRIVE = f"{DS_LOCAL}/{SUBPATH}", f"{DS_DRIVE}/{SUBPATH}"
nfiles = lambda d: sum(len(f) for _, _, f in os.walk(d)) if os.path.isdir(d) else 0

if nfiles(DATA_LOCAL) != 1834:
    assert os.path.isfile(ZIP_PATH), "smear2005.zip not found in My Drive root"
    t1 = time.time(); zipfile.ZipFile(ZIP_PATH).extractall(DS_LOCAL); tick(f"extracted zip locally in {time.time() - t1:.0f}s")
if nfiles(DATA_DRIVE) != 1834:
    t1 = time.time(); shutil.copytree(DATA_LOCAL, DATA_DRIVE, dirs_exist_ok=True); tick(f"synced dataset to Drive in {time.time() - t1:.0f}s")
DATA_DIR = DATA_LOCAL
print("local files:", nfiles(DATA_LOCAL), "| Drive files:", nfiles(DATA_DRIVE), "(expected 1834 each) | reading from:", DATA_DIR)
assert nfiles(DATA_LOCAL) == 1834 and nfiles(DATA_DRIVE) == 1834, "unexpected file count"


# ## Cell 4: Master table + group-aware stratified split (no group leakage)


from sklearn.model_selection import StratifiedGroupKFold
allf = [os.path.join(dp, f) for dp, _, fs in os.walk(DATA_DIR) for f in fs if f.lower().endswith(".bmp")]
mask_of = {os.path.splitext(f)[0][:-2]: f for f in allf if f.lower().endswith("-d.bmp")}
imgs = sorted(f for f in allf if not f.lower().endswith("-d.bmp"))
rows = [dict(img=f, mask=mask_of[os.path.splitext(f)[0]], cls7=os.path.basename(os.path.dirname(f)), name=os.path.basename(f))
        for f in imgs if os.path.splitext(f)[0] in mask_of]
df = pd.DataFrame(rows)
df["label"] = (~df.cls7.str.startswith("normal")).astype(int)  # 0 = Normal, 1 = Abnormal
CLASSES7 = sorted(df.cls7.unique())
df["c7"] = df.cls7.map({c: i for i, c in enumerate(CLASSES7)})
df["group"] = df.name.str.split("-").str[0]  # file-ID prefix (proxy for slide/patient)
SP = f"{DIRS['results']}/split.csv"
if os.path.exists(SP):
    sp = pd.read_csv(SP)
    assert list(sp["name"]) == list(df["name"]), "split.csv does not match the file list -> delete it"
    df["split"] = sp["split"].values; print("loaded existing split from Drive")
else:
    rest, test = next(StratifiedGroupKFold(7, shuffle=True, random_state=SEED).split(df, df.c7, df.group))
    r2 = df.iloc[rest]
    tr, va = next(StratifiedGroupKFold(6, shuffle=True, random_state=SEED).split(r2, r2.c7, r2.group))
    df["split"] = ""
    df.loc[df.index[test], "split"] = "test"; df.loc[df.index[rest[va]], "split"] = "val"; df.loc[df.index[rest[tr]], "split"] = "train"
    df[["name", "split"]].to_csv(SP, index=False); print("new split saved to Drive")

spans = df.groupby("group")["split"].nunique()
print("pairs:", len(df), "| Normal:", int((df.label == 0).sum()), "| Abnormal:", int((df.label == 1).sum()))
print("groups:", df.group.nunique(), "| groups spanning more than one split:", int((spans > 1).sum()), "(must be 0)")
assert len(df) == 917 and int((spans > 1).sum()) == 0
print(pd.crosstab(df.cls7, df["split"])); print(pd.crosstab(df.label.map({0: "Normal", 1: "Abnormal"}), df["split"], margins=True))


# ## Cell 5: Letterbox preprocessing, mask remapping, fast local cache
# # raw mask values: 4 background | 3 cytoplasm | 2 nucleus | 1 bright halo (-> background) | 0 tiny cytoplasm-like specks (-> cytoplasm)



LUT = np.full(256, IGN, np.uint8); LUT[:5] = [1, 0, 2, 1, 0]  # -> 0 background, 1 cytoplasm, 2 nucleus, 255 = ignore (padding)

def letterbox(img, msk, size=IMG):
    h, w = img.shape[:2]; s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    msk = cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_NEAREST)
    t, l = (size - nh) // 2, (size - nw) // 2
    b, r = size - nh - t, size - nw - l
    img = cv2.copyMakeBorder(img, t, b, l, r, cv2.BORDER_REPLICATE)
    msk = cv2.copyMakeBorder(msk, t, b, l, r, cv2.BORDER_CONSTANT, value=IGN)
    return img, msk

CP_NAME = f"herlev_{IMG}_v2.npz"; CP_LOCAL, CP_DRIVE = f"{LOCAL}/{CP_NAME}", f"{DIRS['cache']}/{CP_NAME}"
if not os.path.exists(CP_LOCAL) and os.path.exists(CP_DRIVE):
    shutil.copy2(CP_DRIVE, CP_LOCAL); tick("cache copied from Drive")
t1 = time.time()
if os.path.exists(CP_LOCAL):
    z = np.load(CP_LOCAL); X, YR, SZ = z["X"], z["YR"], z["SZ"]
    assert list(z["names"]) == list(df["name"]), "cache does not match the file list -> delete the cache files"
    tick(f"cache loaded in {time.time() - t1:.1f}s")
else:
    X, YR, SZ = [], [], []
    for n, r in enumerate(df.itertuples(), 1):
        im = np.array(Image.open(r.img).convert("RGB")); mk = np.array(Image.open(r.mask))
        assert mk.shape == im.shape[:2] and mk.max() <= 4, r.name
        a, b = letterbox(im, mk); X.append(a); YR.append(b); SZ.append(im.shape[:2])
        if n % 200 == 0 or n == len(df):
            tick(f" processed {n}/{len(df)} images ({time.time() - t1:.0f}s)")
    X, YR, SZ = np.stack(X), np.stack(YR), np.array(SZ)
    np.savez(CP_LOCAL, X=X, YR=YR, SZ=SZ, names=np.array(df["name"].tolist(), dtype="U")); shutil.copy2(CP_LOCAL, CP_DRIVE)
    tick("cache saved locally and synced to Drive")

Y = LUT[YR]; VALID = YR != IGN
print("X", X.shape, X.dtype, "| Y", Y.shape, Y.dtype, "| original sizes (H,W) min/max:", SZ.min(0), SZ.max(0))
print("valid (non-padding) pixel fraction:", round(float(VALID.mean()), 3), "| class fraction bg/cyto/nuc:", [round(float((Y[VALID] == k).mean()), 3) for k in range(3)])
fig, ax = plt.subplots(2, 6, figsize=(16, 5.5))
for j, i in enumerate(np.random.default_rng(1).choice(len(X), 6, replace=False)):
    ax[0][j].imshow(X[i]); ax[0][j].set_title(df.cls7[i][:14], fontsize=8)
    ax[1][j].imshow(np.ma.masked_equal(Y[i], IGN), cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
[a.axis("off") for a in ax.ravel()]; plt.tight_layout()
plt.savefig(f"{DIRS['figures']}/preprocessing_examples.png", dpi=150); plt.show()


# ## Cell 6: Augmentation (train only) + tensor helpers + Datasets


def augment(img, msk=None, rng=None, elastic_p=0.3):
    rng = rng if rng is not None else np.random.default_rng()
    h, w = img.shape[:2]
    if msk is None:
        msk = np.zeros((h, w), np.uint8)
    fill = tuple(float(v) for v in np.median(img.reshape(-1, 3), 0))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-180, 180), rng.uniform(0.85, 1.15))
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * w
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    msk = cv2.warpAffine(msk, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGN)
    if rng.random() < 0.5:
        img, msk = img[:, ::-1], msk[:, ::-1]
    if rng.random() < elastic_p:  # elastic: segmentation only (elastic_p=0 for classification)
        dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 10) * 150
        dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 10) * 150
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        img = cv2.remap(np.ascontiguousarray(img), xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        msk = cv2.remap(np.ascontiguousarray(msk), xx + dx, yy + dy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGN)
    x = img.astype(np.float32)
    x = (x - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-20, 20)  # contrast + brightness
    x = x * rng.uniform(0.92, 1.08, 3)  # per-channel stain variation
    if rng.random() < 0.3:
        x = x + rng.normal(0, rng.uniform(1, 6), x.shape)
    if rng.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
    return np.clip(x, 0, 255).astype(np.uint8), np.ascontiguousarray(msk)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
LABELS = df.label.values.astype(np.int64)

def idx_of(split):
    return df.index[df["split"] == split].values

def to_tensor(im):
    t = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
    return (t - IMAGENET_MEAN) / IMAGENET_STD

def prep_cls(im, view="orig", sigma=0.0, rng=None):  # 256x256 uint8 RGB -> normalised 224x224 tensor (views for TTA, optional gaussian noise)
    if view == "zoom":
        c = int(round(0.9 * im.shape[0])); o = (im.shape[0] - c) // 2; im = im[o:o + c, o:o + c]
    im = cv2.resize(im, (CLS_IMG, CLS_IMG), interpolation=cv2.INTER_AREA)
    if view == "hflip":
        im = im[:, ::-1]
    t = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
    if sigma > 0:
        t = (t + sigma * torch.from_numpy(rng.standard_normal(tuple(t.shape)).astype(np.float32))).clamp(0, 1)
    return (t - IMAGENET_MEAN) / IMAGENET_STD

AUG = dict(seed=0, epoch=0)  # set by the training loops -> different augmentation every epoch, reproducible

def _rng(idx):
    return np.random.default_rng([AUG["seed"], AUG["epoch"], int(idx)])

class SegDS(torch.utils.data.Dataset):
    def __init__(self, indices, is_train=False):
        self.indices, self.is_train = list(indices), is_train
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        idx = int(self.indices[i]); im, mk = X[idx], Y[idx]
        if self.is_train:
            im, mk = augment(im, mk, _rng(idx))
        return to_tensor(im), torch.from_numpy(np.ascontiguousarray(mk)).long()

class ClsDS(torch.utils.data.Dataset):
    def __init__(self, indices, is_train=False):
        self.indices, self.is_train = list(indices), is_train
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        idx = int(self.indices[i]); im = X[idx]
        if self.is_train:
            im, _ = augment(im, None, _rng(idx), elastic_p=0.0)
        return prep_cls(im), torch.tensor(LABELS[idx])

def make_loader(ds, bs, shuffle, drop_last=False):
    kw = dict(num_workers=NUM_WORKERS, pin_memory=USE_CUDA)
    if NUM_WORKERS > 0:
        kw.update(timeout=120)  # a stuck worker raises an error instead of freezing
    return torch.utils.data.DataLoader(ds, bs, shuffle=shuffle, drop_last=drop_last, **kw)

rng = np.random.default_rng(0); i0 = int(idx_of("train")[5]); t1 = time.time()
fig, ax = plt.subplots(2, 6, figsize=(16, 5.5))
ax[0][0].imshow(X[i0]); ax[1][0].imshow(np.ma.masked_equal(Y[i0], IGN), cmap="viridis", vmin=0, vmax=2, interpolation="nearest"); ax[0][0].set_title("original")
for j in range(1, 6):
    a, b = augment(X[i0], Y[i0], rng)
    ax[0][j].imshow(a); ax[1][j].imshow(np.ma.masked_equal(b, IGN), cmap="viridis", vmin=0, vmax=2, interpolation="nearest"); ax[0][j].set_title(f"augmented {j}")
[a.axis("off") for a in ax.ravel()]; plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/augmentation_examples.png", dpi=150); plt.show()
t1 = time.time(); [augment(X[i0], Y[i0], rng) for _ in range(50)]; tick(f"datasets ready | augmentation cost {(time.time() - t1) / 50 * 1000:.1f} ms/image | train {len(idx_of('train'))} val {len(idx_of('val'))} test {len(idx_of('test'))}")


# ## Cell 7: U-Net (ResNet-34 encoder), loss, metrics, training function


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__(); self.c = nn.Sequential(cbr(cin + cskip, cout), cbr(cout, cout))
    def forward(self, x, skip):
        return self.c(torch.cat([F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False), skip], 1))

class UNet(nn.Module):
    def __init__(self, n_classes=3, pretrained=PRETRAINED):
        super().__init__()
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.l0 = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4, self.u3, self.u2, self.u1 = Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 32)
        self.head = nn.Conv2d(32, n_classes, 1)
    def forward(self, x):
        e0 = self.l0(x); e1 = self.l1(self.pool(e0)); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        d = self.u1(self.u2(self.u3(self.u4(e4, e3), e2), e1), e0)
        return self.head(F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False))

def dice_ce_loss(lo, y):  # padding (IGN) pixels are excluded from both terms
    valid = y != IGN; yc = torch.where(valid, y, torch.zeros_like(y))
    ce = F.cross_entropy(lo, y, ignore_index=IGN)
    p = lo.softmax(1) * valid[:, None]; oh = F.one_hot(yc, 3).permute(0, 3, 1, 2).float() * valid[:, None]
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return ce + 1 - ((2 * inter + 1) / (den + 1)).mean()

@torch.no_grad()
def seg_eval(model, loader):  # per-class Dice / IoU over valid (non-padding) pixels
    model.eval(); cm = torch.zeros(3, 3, dtype=torch.long)
    for xb, yb in loader:
        pr = model(xb.to(DEVICE)).argmax(1).cpu(); v = yb != IGN
        cm += torch.bincount((yb[v] * 3 + pr[v]).flatten(), minlength=9).view(3, 3)
    tp = cm.diag().float(); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    return (2 * tp / (2 * tp + fp + fn + 1e-9)).numpy(), (tp / (tp + fp + fn + 1e-9)).numpy()

def seg_loader(split, train, bs=16):
    return make_loader(SegDS(idx_of(split), train), bs, train, train)

def train_seg(epochs=SEG_EPOCHS, bs=16, lr=3e-4):
    need_gpu(); set_seed(SEED); t_all = time.time()
    tr, va = seg_loader("train", True, bs), seg_loader("val", False, bs)
    model = UNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); scaler = Scaler()
    ck, bp = f"{DIRS['models']}/unet_last.pt", f"{DIRS['models']}/unet_best.pt"
    start, best, hist = 0, -1.0, []
    s = load_pt(ck)
    if s is not None:
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, best, hist = s["ep"], s["best"], s["hist"]; print(f"RESUMED from checkpoint at epoch {start}/{epochs}")
    else:
        print("starting U-Net training from scratch (ImageNet-pretrained encoder)")
    for ep in range(start, epochs):
        t0 = time.time(); model.train(); tl = 0.0; AUG.update(seed=SEED, epoch=ep)
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            with torch.autocast("cuda", enabled=USE_CUDA):
                lo = model(xb)
            loss = dice_ce_loss(lo.float(), yb)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item()
        sched.step()
        d, j = seg_eval(model, va); score = float(d[1:].mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(tr), dice_bg=float(d[0]), dice_cyto=float(d[1]), dice_nuc=float(d[2]), val_score=score))
        star = ""
        if score > best:
            best = score; save_pt(model.state_dict(), bp); star = " *best saved*"
        save_pt(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep + 1, best=best, hist=hist), ck)
        print(f"ep {ep + 1}/{epochs} | loss {tl / len(tr):.3f} | val Dice bg/cyto/nuc {d[0]:.3f}/{d[1]:.3f}/{d[2]:.3f} | {time.time() - t0:.0f}s{star}")
        pd.DataFrame(hist).to_csv(f"{DIRS['results']}/unet_history.csv", index=False)
    tick(f"U-Net done | best val score {best:.3f} | this run {time.time() - t_all:.0f}s")
    return hist

tick("U-Net defined")


# ## Cell 8: Train the U-Net (3 classes: background / cytoplasm / nucleus)

# ===== Cell 8: Train the U-Net (3 classes: background / cytoplasm / nucleus) =====
hist = train_seg(); h = pd.DataFrame(hist)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(h.epoch, h.train_loss); ax[0].set_title("U-Net train loss (Dice+CE)"); ax[0].set_xlabel("epoch")
ax[1].plot(h.epoch, h.dice_cyto, label="cytoplasm"); ax[1].plot(h.epoch, h.dice_nuc, label="nucleus"); ax[1].legend(); ax[1].set_title("validation Dice"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/unet_curves.png", dpi=150); plt.show()
print("saved models:", sorted(f for f in os.listdir(DIRS["models"]) if f.startswith("unet")))


# ## Cell 9: Evaluate U-Net, predict all masks, export segmentation outputs


unet = UNet(pretrained=False).to(DEVICE); unet.load_state_dict(load_pt(f"{DIRS['models']}/unet_best.pt")); unet.eval()
rows = []
for sp_name in ["val", "test"]:
    d, j = seg_eval(unet, seg_loader(sp_name, False, 16))
    rows += [dict(split=sp_name, cls=c, dice=float(d[k]), iou=float(j[k])) for k, c in enumerate(NAMES3)]
    rows.append(dict(split=sp_name, cls="mean(cyto,nuc)", dice=float(d[1:].mean()), iou=float(j[1:].mean())))
seg_res = pd.DataFrame(rows); seg_res.to_csv(f"{DIRS['results']}/seg_metrics.csv", index=False); print(seg_res.round(4).to_string(index=False))
@torch.no_grad()
def predict_masks(model, imgs, valid=None, bs=32):
    model.eval(); out = []
    for s in range(0, len(imgs), bs):
        xb = torch.stack([to_tensor(im) for im in imgs[s:s + bs]]).to(DEVICE)
        out.append(model(xb).argmax(1).cpu().numpy().astype(np.uint8))
    out = np.concatenate(out)
    if valid is not None: out[~valid] = 0 # nothing is predicted inside the padding
    return out
PRED = predict_masks(unet, X, VALID); np.save(f"{DIRS['cache']}/pred_masks_v2.npy", PRED)
OUT_L = "/content/seg_outputs_local"; PM, CS = f"{OUT_L}/pred_masks", f"{OUT_L}/cells_segmented"
[os.makedirs(f"{p}/{s}", exist_ok=True) for p in (PM, CS) for s in ("train", "val", "test")]
for i, r in enumerate(df.itertuples()):
    stem = f"{r.cls7}__{os.path.splitext(r.name)[0]}.png"
    cv2.imwrite(f"{PM}/{r.split}/{stem}", PRED[i] * 100) # 0 bg, 100 cytoplasm, 200 nucleus
    cv2.imwrite(f"{CS}/{r.split}/{stem}", cv2.cvtColor((X[i] * (PRED[i] > 0)[..., None]).astype(np.uint8), cv2.COLOR_RGB2BGR))
shutil.copytree(OUT_L, DIRS["seg_outputs"], dirs_exist_ok=True); tick(f"exported {len(df)} predicted masks + segmented cells to Drive: {DIRS['seg_outputs']}")
te6 = idx_of("test")[:6]
fig, ax = plt.subplots(3, 6, figsize=(16, 8))
for j, i in enumerate(te6):
    ax[0][j].imshow(X[i]); ax[0][j].set_title(df.cls7[i][:14], fontsize=8)
    ax[1][j].imshow(np.ma.masked_equal(Y[i], IGN), cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
    ax[2][j].imshow(PRED[i], cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
ax[0][0].set_ylabel("image"); ax[1][0].set_ylabel("ground truth"); ax[2][0].set_ylabel("U-Net")
[a.set_xticks([]) or a.set_yticks([]) for a in ax.ravel()]; plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/seg_examples.png", dpi=150); plt.show()


# ## Cell 10: Feature extraction (morphology, colour, GLCM texture)


from skimage.measure import regionprops, label as sk_label
from skimage.feature import graycomatrix, graycoprops

def largest(m):
    lab = sk_label(m)
    return m if lab.max() == 0 else lab == (1 + np.bincount(lab.ravel())[1:].argmax())

def cell_feats(img, m, valid, sc):
    nuc = largest(m == 2); cyt = m == 1
    an, ac = int(nuc.sum()), int(cyt.sum()); f = {}
    f["nuc_area_px"] = an / sc ** 2; f["cyto_area_px"] = ac / sc ** 2  # areas in ORIGINAL pixels
    f["nuc_area_frac"] = an / max(int(valid.sum()), 1)  # scale-free
    f["nc_ratio"] = an / max(ac, 1); f["nuc_to_cell"] = an / max(an + ac, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for nm, mm in [("nuc", nuc), ("cyto", cyt)]:
        for k, c in enumerate("RGB"):
            f[f"{nm}_mean_{c}"] = float(img[..., k][mm].mean()) if mm.any() else 0.0
        f[f"{nm}_gray_mean"] = float(gray[mm].mean()) if mm.any() else 0.0
    f["nuc_gray_std"] = float(gray[nuc].std()) if an > 1 else 0.0
    f["gray_contrast_nc"] = f["cyto_gray_mean"] - f["nuc_gray_mean"]
    f.update(nuc_circularity=0.0, nuc_eccentricity=0.0, nuc_solidity=0.0, glcm_contrast=0.0, glcm_homogeneity=0.0, glcm_energy=0.0, glcm_correlation=0.0)
    if an > 20:
        rp = regionprops(nuc.astype(np.uint8))[0]
        f["nuc_circularity"] = min(4 * np.pi * rp.area / max(rp.perimeter, 1.0) ** 2, 1.5)
        f["nuc_eccentricity"], f["nuc_solidity"] = float(rp.eccentricity), float(rp.solidity)
        r0, c0, r1, c1 = rp.bbox; q = (gray[r0:r1, c0:c1] // 8).astype(np.uint8)
        if min(q.shape) >= 3:
            g = graycomatrix(q, [1], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
            for p in ["contrast", "homogeneity", "energy", "correlation"]:
                f["glcm_" + p] = float(np.nan_to_num(graycoprops(g, p).mean()))
    return f

def build_feats(M, tag):
    out = []
    for i in range(len(X)):
        out.append(cell_feats(X[i], M[i], VALID[i], IMG / max(SZ[i])))
        if (i + 1) % 300 == 0 or i + 1 == len(X):
            tick(f" features [{tag}] {i + 1}/{len(X)}")
    return pd.DataFrame(out)

Y_CLEAN = np.where(Y == IGN, 0, Y).astype(np.uint8)
F_PRED, F_GT = build_feats(PRED, "pred masks"), build_feats(Y_CLEAN, "gt masks")
for tag, Fd in [("pred", F_PRED), ("gt", F_GT)]:
    pd.concat([df[["name", "cls7", "label", "split"]], Fd], axis=1).to_csv(f"{DIRS['results']}/features_{tag}_masks.csv", index=False)
print("features:", F_PRED.shape, "| NaN:", int(F_PRED.isna().sum().sum()), "| cells with empty predicted nucleus:", int((F_PRED.nuc_area_px == 0).sum()))
print(F_PRED.describe().T[["mean", "std", "min", "max"]].round(3).to_string())


# ## Cell 11: Feature analysis, Random-Forest baselines, mask-value sensitivity

# ===== Cell 11: Feature analysis, Random-Forest baselines, mask-value sensitivity =====
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
cols = list(F_PRED.columns); lab_txt = df.label.map({0: "Normal", 1: "Abnormal"})
key = ["nuc_area_frac", "nc_ratio", "nuc_to_cell", "nuc_circularity", "gray_contrast_nc", "nuc_gray_std", "glcm_contrast"]
print(F_PRED.groupby(lab_txt).mean().T.loc[key].round(3).to_string())
pv = {c: mannwhitneyu(F_PRED[c][df.label == 0], F_PRED[c][df.label == 1]).pvalue for c in key}
print("Mann-Whitney p-values (Normal vs Abnormal):", {k: f"{v:.1e}" for k, v in pv.items()})
fig, ax = plt.subplots(1, len(key), figsize=(24, 3.2))
for a, c in zip(ax, key):
    a.boxplot([F_PRED[c][df.label == 0], F_PRED[c][df.label == 1]]); a.set_xticks([1, 2]); a.set_xticklabels(["Normal", "Abnormal"]); a.set_title(c, fontsize=9)
plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/feature_boxplots.png", dpi=150); plt.show()

trm, tem = (df["split"] == "train").values, (df["split"] == "test").values
sets = {"pred_masks | all features": (F_PRED, cols), "pred_masks | scale-free only": (F_PRED, [c for c in cols if not c.endswith("_area_px")]), "gt_masks | all features": (F_GT, cols)}

def rf_eval(Fd, cs):
    rf = RandomForestClassifier(300, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Fd.loc[trm, cs], df.label[trm])
    p = rf.predict_proba(Fd.loc[tem, cs])[:, 1]; yt = df.label[tem]
    return rf, dict(auc=roc_auc_score(yt, p), f1=f1_score(yt, p >= .5), recall_abnormal=recall_score(yt, p >= .5))

rf_out = {k: rf_eval(*v) for k, v in sets.items()}
rf_tbl = pd.DataFrame([dict(features=k, **v[1]) for k, v in rf_out.items()]); rf_tbl.to_csv(f"{DIRS['results']}/feature_rf_baseline.csv", index=False)
print(rf_tbl.round(3).to_string(index=False))
imp = pd.Series(rf_out["pred_masks | all features"][0].feature_importances_, cols).sort_values(ascending=False)
print("top features:", imp.head(6).round(3).to_dict())

raw = YR.astype(int); nuc_a = (raw == 2).sum((1, 2))  # sensitivity to the meaning of raw mask value 1
A = nuc_a / np.maximum(((raw == 3) | (raw == 0)).sum((1, 2)), 1); B = nuc_a / np.maximum(((raw == 3) | (raw == 0) | (raw == 1)).sum((1, 2)), 1)
print("N/C ratio alone, AUC | value1=background:", round(roc_auc_score(df.label, A), 3), "| value1=cytoplasm:", round(roc_auc_score(df.label, B), 3))


# ## Cell 12: Classification core (ResNet-50 / ViT-B/16): models, prediction, metrics, training

# ===== Cell 12: Classification core (ResNet-50 / ViT-B/16): models, prediction, metrics, training =====
CFG = dict(epochs=CLS_EPOCHS, bs=32, lr=5e-5, wd=1e-2, patience=CLS_PATIENCE)

def build_cls(name, pretrained=PRETRAINED):
    if name == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None); m.fc = nn.Linear(2048, 2)
    else:
        m = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None); m.heads.head = nn.Linear(768, 2)
    return m.to(DEVICE)

def tagof(name, seed):
    return f"{name}_s{seed}"

@torch.no_grad()
def predict_probs(model, idxs, views=("orig",), sigma=0.0, seed=0, bs=64):  # P(Abnormal); views averaged = TTA; sigma = gaussian noise
    model.eval(); rng = np.random.default_rng(seed); out = []
    for s in range(0, len(idxs), bs):
        ids = idxs[s:s + bs]; ps = []
        for v in views:
            xb = torch.stack([prep_cls(X[i], v, sigma, rng) for i in ids]).to(DEVICE)
            with torch.autocast("cuda", enabled=USE_CUDA):
                lo = model(xb)
            ps.append(lo.float().softmax(1)[:, 1].cpu().numpy())
        out.append(np.mean(ps, 0))
    return np.concatenate(out)

def cls_metrics(y, p, thr=0.5):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pr), precision=precision_score(y, pr, zero_division=0), recall=recall_score(y, pr),
                specificity=tn / max(tn + fp, 1), f1=f1_score(y, pr), auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn))

def train_cls(name, seed):
    need_gpu(); tag = tagof(name, seed); E = CFG["epochs"]; set_seed(seed); t_all = time.time()
    tr = make_loader(ClsDS(idx_of("train"), True), CFG["bs"], True, True); VA = idx_of("val"); yva = LABELS[VA]
    ytr = LABELS[idx_of("train")]; w = torch.tensor(len(ytr) / (2 * np.bincount(ytr)), dtype=torch.float32, device=DEVICE)  # class weights
    model = build_cls(name)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    L = torch.optim.lr_scheduler
    sched = L.SequentialLR(opt, [L.LinearLR(opt, 0.1, 1.0, total_iters=1), L.CosineAnnealingLR(opt, max(E - 1, 1))], [1]); scaler = Scaler()
    ck, bp = f"{DIRS['models']}/{tag}_last.pt", f"{DIRS['models']}/{tag}_best.pt"
    start, best, bad, hist = 0, -1.0, 0, []
    s = load_pt(ck)
    if s is not None:
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, best, bad, hist = s["ep"], s["best"], s["bad"], s["hist"]; print(f"RESUMED {tag} from epoch {start}")
    print(f"\n=== {tag} | train {len(tr.dataset)} / val {len(VA)} | class weights {w.cpu().numpy().round(3)} | max {E} epochs, patience {CFG['patience']} ===")
    for ep in range(start, E):
        if bad >= CFG["patience"]:
            print(f"early stopping: no improvement for {bad} epochs"); break
        t0 = time.time(); model.train(); tl = 0.0; AUG.update(seed=seed, epoch=ep)
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            with torch.autocast("cuda", enabled=USE_CUDA):
                out = model(xb)
            loss = F.cross_entropy(out.float(), yb, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); tl += loss.item()
        sched.step()
        m = cls_metrics(yva, predict_probs(model, VA)); score = m["f1"] + 1e-3 * m["auc"]
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(tr), val_acc=m["accuracy"], val_f1=m["f1"], val_recall=m["recall"], val_auc=m["auc"]))
        star = ""
        if score > best:
            best, bad = score, 0; save_pt(model.state_dict(), bp); star = " *best saved*"
        else:
            bad += 1
        save_pt(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep + 1, best=best, bad=bad, hist=hist), ck)
        print(f"ep {ep + 1}/{E} | loss {tl / len(tr):.3f} | val acc {m['accuracy']:.3f} F1 {m['f1']:.3f} recall {m['recall']:.3f} AUC {m['auc']:.3f} | {time.time() - t0:.0f}s{star}")
        pd.DataFrame(hist).to_csv(f"{DIRS['results']}/{tag}_history.csv", index=False)
    tick(f"{tag} finished in {time.time() - t_all:.0f}s | best checkpoint: {tag}_best.pt")
    return hist

tick("classification core defined | seeds " + str(CLS_SEEDS))


# ## Cell 13: Train ResNet-50 (CNN) for every seed

# ===== Cell 13: Train ResNet-50 (CNN) for every seed =====
[train_cls("resnet50", s) for s in CLS_SEEDS]
print("\nsaved:", sorted(f for f in os.listdir(DIRS["models"]) if f.startswith("resnet50")))


# ## Cell 14: Train ViT-B/16 (Vision Transformer, bonus) for every seed

# ===== Cell 14: Train ViT-B/16 (Vision Transformer, bonus) for every seed =====
[train_cls("vit_b_16", s) for s in CLS_SEEDS]
print("\nsaved:", sorted(f for f in os.listdir(DIRS["models"]) if f.startswith("vit_b_16")))


# ## Cell 15: Test evaluation (threshold 0.5), mean+-std over seeds, McNemar, validation-calibrated threshold


from scipy.stats import binomtest
TE, VA = idx_of("test"), idx_of("val"); YTE, YVA = LABELS[TE], LABELS[VA]
MODELS = {}

def get_model(n, s):
    if (n, s) not in MODELS:
        sd = load_pt(f"{DIRS['models']}/{tagof(n, s)}_best.pt"); assert sd is not None, f"missing checkpoint {tagof(n, s)}_best.pt (run Cells 13-14)"
        m = build_cls(n, False); m.load_state_dict(sd); MODELS[(n, s)] = m.eval()
    return MODELS[(n, s)]

PROB = {}

def probs(n, s, split="test", views=("orig",), sigma=0.0):
    k = (n, s, split, views, sigma)
    if k not in PROB:
        PROB[k] = predict_probs(get_model(n, s), TE if split == "test" else VA, views, sigma)
    return PROB[k]

def mcnemar(pa, pb, y=None):
    y = YTE if y is None else y; ea, eb = (pa >= .5) != y, (pb >= .5) != y
    b, c = int((ea & ~eb).sum()), int((~ea & eb).sum()); return b, c, (binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0)

MET = ["accuracy", "precision", "recall", "specificity", "f1", "auc", "pr_auc"]
per_seed = pd.DataFrame([dict(model=n, seed=s, **cls_metrics(YTE, probs(n, s))) for n in NAMES2 for s in CLS_SEEDS]); per_seed.to_csv(f"{DIRS['results']}/cls_test_per_seed.csv", index=False)
print("== per seed (test, threshold 0.5) =="); print(per_seed.round(3).to_string(index=False))
agg = per_seed.groupby("model")[MET].agg(["mean", "std"]).round(3); agg.to_csv(f"{DIRS['results']}/cls_test_mean_std.csv")
print("\n== mean / std over seeds =="); print(agg.to_string())
b01, c01, pval = mcnemar(probs("resnet50", PRIMARY_SEED), probs("vit_b_16", PRIMARY_SEED))

print(f"\nMcNemar exact (seed {PRIMARY_SEED}): only ResNet wrong = {b01}, only ViT wrong = {c01}, p = {pval:.3f} (uncorrected, single seed; see Cell 22B for all seeds and the paired bootstrap)")
sec = []
for n in NAMES2:
    fpr, tpr, th = roc_curve(YVA, probs(n, PRIMARY_SEED, "val")); thr = float(th[int(np.argmax(tpr - fpr))])
    sec.append(dict(model=n, threshold_from_VALIDATION=round(thr, 3), **cls_metrics(YTE, probs(n, PRIMARY_SEED), thr)))
sec = pd.DataFrame(sec); sec.to_csv(f"{DIRS['results']}/cls_val_calibrated_threshold.csv", index=False)
print("\n== secondary: threshold chosen on VALIDATION only =="); print(sec.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for n in NAMES2:
    p = probs(n, PRIMARY_SEED); fpr, tpr, _ = roc_curve(YTE, p); ax[0].plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(YTE, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].legend(); ax[0].set_title("ROC (test, primary seed)"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
for a, n in zip(ax[1:3], NAMES2):
    cm = confusion_matrix(YTE, probs(n, PRIMARY_SEED) >= .5); a.imshow(cm, cmap="Blues"); a.set_title(f"{n} confusion (test)")
    a.set_xticks([0, 1]); a.set_xticklabels(["Normal", "Abnormal"]); a.set_yticks([0, 1]); a.set_yticklabels(["Normal", "Abnormal"]); a.set_xlabel("predicted"); a.set_ylabel("true")
    [a.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=14) for i in range(2) for j in range(2)]
for n in NAMES2:
    ax[3].plot(pd.read_csv(f"{DIRS['results']}/{tagof(n, PRIMARY_SEED)}_history.csv").val_f1, label=n)
ax[3].legend(); ax[3].set_title("validation F1 (Abnormal)"); ax[3].set_xlabel("epoch")
plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/cls_comparison.png", dpi=150); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for n in NAMES2:
    hh = pd.read_csv(f"{DIRS['results']}/{tagof(n, PRIMARY_SEED)}_history.csv"); ax[0].plot(hh.epoch, hh.train_loss, label=n); ax[1].plot(hh.epoch, hh.val_acc, label=n)
ax[0].set_title("train loss"); ax[1].set_title("validation accuracy"); ax[0].legend(); plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/cls_curves.png", dpi=150); plt.show()


# ## Cell 16: TTA + soft-voting ensemble (ResNet-50 + ViT-B/16) + bootstrap CI


VIEWS3 = ("orig", "hflip", "zoom")
CFGS = ["resnet50", "vit_b_16", "ensemble", "resnet50+tta", "vit_b_16+tta", "ensemble+tta"]

def cfg_probs(cfg, s, split="test"):
    v = VIEWS3 if cfg.endswith("+tta") else ("orig",)
    if cfg.startswith("ensemble"):
        return (probs("resnet50", s, split, v) + probs("vit_b_16", s, split, v)) / 2  # soft voting
    return probs(cfg.split("+")[0], s, split, v)

def boot_ci(y, p, n=1000, seed=SEED):
    r = np.random.default_rng(seed); f1s, aucs = [], []
    for _ in range(n):
        k = r.integers(0, len(y), len(y))
        if len(np.unique(y[k])) < 2:
            continue
        f1s.append(f1_score(y[k], p[k] >= .5)); aucs.append(roc_auc_score(y[k], p[k]))
    return [np.percentile(v, q) for v in (f1s, aucs) for q in (2.5, 97.5)]

allc = pd.DataFrame([dict(config=c, seed=s, **cls_metrics(YTE, cfg_probs(c, s))) for c in CFGS for s in CLS_SEEDS]); allc.to_csv(f"{DIRS['results']}/cls_configs_per_seed.csv", index=False)
agg_c = allc.groupby("config", sort=False)[MET].agg(["mean", "std"]).round(3); agg_c.to_csv(f"{DIRS['results']}/cls_configs_mean_std.csv")
print("== all configurations: mean / std over seeds (test, threshold 0.5) =="); print(agg_c.to_string())
prim_rows = []
for c in CFGS:
    p = cfg_probs(c, PRIMARY_SEED); lo1, hi1, lo2, hi2 = boot_ci(YTE, p)
    prim_rows.append(dict(config=c, **cls_metrics(YTE, p), f1_ci_low=lo1, f1_ci_high=hi1, auc_ci_low=lo2, auc_ci_high=hi2))
prim = pd.DataFrame(prim_rows); prim.to_csv(f"{DIRS['results']}/cls_configs_primary_ci.csv", index=False)
print("\n== primary seed with 95% bootstrap CI (n_test =", len(YTE), ") =="); print(prim[["config", "accuracy", "recall", "specificity", "f1", "f1_ci_low", "f1_ci_high", "auc", "auc_ci_low", "auc_ci_high", "FP", "FN"]].round(3).to_string(index=False))
print("\n== McNemar exact tests (primary seed) ==")
for a, b in [("resnet50", "vit_b_16"), ("resnet50+tta", "vit_b_16+tta"), ("ensemble+tta", "resnet50"), ("ensemble+tta", "vit_b_16")]:
    b_, c_, p_ = mcnemar(cfg_probs(a, PRIMARY_SEED), cfg_probs(b, PRIMARY_SEED)); print(f" {a} vs {b}: only-first-wrong {b_}, only-second-wrong {c_}, p = {p_:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); x = np.arange(len(CFGS))
for k, (m, ttl) in enumerate([("f1", "F1 (Abnormal)"), ("auc", "AUC")]):
    ax[k].bar(x, [allc[allc.config == c][m].mean() for c in CFGS], yerr=[allc[allc.config == c][m].std() if len(CLS_SEEDS) > 1 else 0 for c in CFGS], capsize=4)
    ax[k].set_xticks(x); ax[k].set_xticklabels(CFGS, rotation=30, ha="right"); ax[k].set_title(ttl + " (mean +- std over seeds)"); ax[k].set_ylim(max(0.0, allc[m].min() - 0.05), 1.0)
plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/tta_ensemble_comparison.png", dpi=150); plt.show()


# ## Cell 17: Classification error analysis


def test_frame(cfg, seed=PRIMARY_SEED):
    p = cfg_probs(cfg, seed)
    d = pd.DataFrame(dict(idx=TE, name=df["name"].values[TE], cls7=df.cls7.values[TE], true=YTE, prob=p))
    d["pred"] = (d.prob >= .5).astype(int); d["err"] = d.pred != d.true; return d

P = {c: test_frame(c) for c in ["resnet50", "vit_b_16", "ensemble+tta"]}
for n, d in P.items():
    print(f"== {n}: errors {int(d.err.sum())}/{len(d)} | FP (Normal->Abnormal): {int(((d.pred == 1) & (d.true == 0)).sum())} | FN (Abnormal->Normal): {int(((d.pred == 0) & (d.true == 1)).sum())}")
    print(d.groupby("cls7").err.agg(["sum", "count", "mean"]).round(3).to_string())
    d[d.err].to_csv(f"{DIRS['results']}/errors_{n.replace('+', '_')}.csv", index=False)
a_, b_ = P["resnet50"].err, P["vit_b_16"].err
print("both wrong:", int((a_ & b_).sum()), "| only resnet50 wrong:", int((a_ & ~b_).sum()), "| only vit_b_16 wrong:", int((~a_ & b_).sum()))

for n, d in P.items():  # are missed abnormal cells morphologically similar to normal ones?
    ab = d[d.true == 1].assign(**{c: F_PRED.loc[d[d.true == 1].idx, c].values for c in ["nc_ratio", "nuc_to_cell", "nuc_area_frac"]})
    print(f"\n{n}: mean features of Abnormal cells, detected vs missed (FN)")
    print(ab.groupby("err")[["nc_ratio", "nuc_to_cell", "nuc_area_frac"]].mean().round(3).rename(index={False: "detected", True: "missed"}).to_string())
print("\nreference: Normal cells mean nc_ratio =", round(float(F_PRED.nc_ratio[df.label == 0].mean()), 3), "| Abnormal =", round(float(F_PRED.nc_ratio[df.label == 1].mean()), 3))

for n, d in P.items():
    e = d[d.err].assign(conf=lambda t: (t.prob - .5).abs()).sort_values("conf", ascending=False).head(8); k = max(len(e), 1)
    fig, ax = plt.subplots(1, k, figsize=(2.6 * k, 3.4), squeeze=False)
    for a, r in zip(ax[0], e.itertuples()):
        a.imshow(X[r.idx]); a.axis("off"); a.set_title(f"{r.cls7[:12]}\ntrue {'Abn' if r.true else 'Norm'} | p(Abn)={r.prob:.2f}", fontsize=7)
    plt.suptitle(f"{n}: most confident errors"); plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/errors_{n.replace('+', '_')}.png", dpi=150); plt.show()


# ## Cell 18: Segmentation error analysis (per-cell Dice, worst cases)


def per_image_dice(pred, gt, v):
    return [2 * ((pred == k) & (gt == k) & v).sum() / max(((pred == k) & v).sum() + ((gt == k) & v).sum(), 1) for k in (1, 2)]

D = np.array([per_image_dice(PRED[i], Y[i], VALID[i]) for i in TE])
sd = pd.DataFrame(dict(idx=TE, cls7=df.cls7.values[TE], dice_cyto=D[:, 0], dice_nuc=D[:, 1]))
print("mean Dice per cell class (test):"); print(sd.groupby("cls7")[["dice_cyto", "dice_nuc"]].mean().round(3).to_string())
print("\nDice distribution over test cells:"); print(sd[["dice_cyto", "dice_nuc"]].describe().round(3).loc[["mean", "std", "min", "25%", "50%"]].to_string())
sd.to_csv(f"{DIRS['results']}/seg_per_cell_dice_test.csv", index=False)
worst = sd.assign(m=sd.dice_cyto + sd.dice_nuc).sort_values("m").head(6)
fig, ax = plt.subplots(3, 6, figsize=(16, 8))
for j, r in enumerate(worst.itertuples()):
    ax[0][j].imshow(X[r.idx]); ax[0][j].set_title(f"{r.cls7[:12]}\ncyto {r.dice_cyto:.2f} | nuc {r.dice_nuc:.2f}", fontsize=8)
    ax[1][j].imshow(np.ma.masked_equal(Y[r.idx], IGN), cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
    ax[2][j].imshow(PRED[r.idx], cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
ax[0][0].set_ylabel("image"); ax[1][0].set_ylabel("ground truth"); ax[2][0].set_ylabel("U-Net")
[a.set_xticks([]) or a.set_yticks([]) for a in ax.ravel()]; plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/seg_worst_cases.png", dpi=150); plt.show()


# # Cell 18A— Pre-flight check: segmentation test metrics, indices, and class coverage

import os

R_ = DIRS["results"]
F_ = DIRS["figures"]

assert os.path.exists(f"{R_}/seg_metrics.csv"), "Missing seg_metrics.csv"
assert os.path.exists(f"{R_}/seg_per_cell_dice_test.csv"), "Missing seg_per_cell_dice_test.csv"
os.makedirs(F_, exist_ok=True)

seg = pd.read_csv(f"{R_}/seg_metrics.csv")
sdc = pd.read_csv(f"{R_}/seg_per_cell_dice_test.csv")
t_ = seg[seg.split == "test"].set_index("cls")

for k in ["cytoplasm", "nucleus", "mean(cyto,nuc)"]:
    assert k in t_.index, f"Row '{k}' missing in seg_metrics (split=='test')"
for col in ["dice", "iou"]:
    assert col in t_.columns, f"Column '{col}' missing in seg_metrics"
for col in ["cls7", "dice_cyto", "dice_nuc", "idx"]:
    assert col in sdc.columns, f"Column '{col}' missing in seg_per_cell_dice_test"

assert len(sdc) > 0, "seg_per_cell_dice_test is empty"
assert sdc["idx"].min() >= 0 and sdc["idx"].max() < len(X), "idx values out of bounds for X"
assert Y.shape == PRED.shape, f"Shape mismatch between Y {Y.shape} and PRED {PRED.shape}"

counts = sdc["cls7"].value_counts()
missing_cls = [c for c in CLASSES7 if counts.get(c, 0) == 0]
print("Check passed ✔")
print("Test samples in sdc:", len(sdc))
print("Class counts in test:", counts.to_dict())
if missing_cls:
    print("Warning - classes with no test samples (will be skipped in plot):", missing_cls)


# # Cell 18B — Segmentation reporting: pooled vs per-cell Dice, IoU naming, seg_examples for all 7 classes

import os

R_ = DIRS["results"]
F_ = DIRS["figures"]
os.makedirs(R_, exist_ok=True)
os.makedirs(F_, exist_ok=True)

seg = pd.read_csv(f"{R_}/seg_metrics.csv")
t_ = seg[seg.split == "test"].set_index("cls")
sdc = pd.read_csv(f"{R_}/seg_per_cell_dice_test.csv")

cmp_ = pd.DataFrame([
    dict(
        structure="cytoplasm",
        dice_pooled=t_.loc["cytoplasm", "dice"],
        dice_per_cell_mean=sdc.dice_cyto.mean(),
        dice_per_cell_std=sdc.dice_cyto.std(),
        dice_per_cell_median=sdc.dice_cyto.median(),
        dice_per_cell_min=sdc.dice_cyto.min(),
        iou_pooled=t_.loc["cytoplasm", "iou"],
    ),
    dict(
        structure="nucleus",
        dice_pooled=t_.loc["nucleus", "dice"],
        dice_per_cell_mean=sdc.dice_nuc.mean(),
        dice_per_cell_std=sdc.dice_nuc.std(),
        dice_per_cell_median=sdc.dice_nuc.median(),
        dice_per_cell_min=sdc.dice_nuc.min(),
        iou_pooled=t_.loc["nucleus", "iou"],
    ),
])

out_cmp = f"{R_}/seg_dice_pooled_vs_percell.csv"
cmp_.to_csv(out_cmp, index=False)

byc = sdc.groupby("cls7")[["dice_cyto", "dice_nuc"]].agg(["mean", "std", "count"]).round(3)
out_byc = f"{R_}/seg_dice_by_class_test.csv"
byc.to_csv(out_byc, index=True)

sdc["m"] = sdc.dice_cyto + sdc.dice_nuc
picks = []
for c in CLASSES7:
    sub = sdc[sdc.cls7 == c].sort_values("m")
    if len(sub) == 0:
        print("no test cell for class", c)
        continue
    picks.append((c, int(sub.iloc[len(sub) // 2].idx)))

out_fig = f"{F_}/seg_examples.png"

sep = "=" * 88
print(f"{sep}")
print("1) TEST SET: POOLED (ALL PIXELS) VS PER-CELL DICE")
print(sep)
print("== test set: pooled (all pixels) vs per-cell Dice ==\n", cmp_.round(4).to_string(index=False))
print(f"\nmean IoU (cytoplasm, nucleus) = {t_.loc['mean(cyto,nuc)', 'iou']:.4f}   <- background is NOT included in this mean")

print(f"\n{sep}")
print("2) PER-CELL DICE BY CLASS (TEST)")
print(sep)
print("== per-cell Dice by class (test) ==\n", byc.to_string())

print(f"\n{sep}")
print("3) FULL CSV CONTENTS READ FROM DISK")
print(sep)

cmp_disk = pd.read_csv(out_cmp)
print(f"\n[CSV 1] {out_cmp}  |  exists: {os.path.exists(out_cmp)}  |  shape: {cmp_disk.shape}")
print("-" * 88)
print(cmp_disk.to_string(index=False))

byc_disk = pd.read_csv(out_byc, header=[0, 1], index_col=0)
print(f"\n[CSV 2] {out_byc}  |  exists: {os.path.exists(out_byc)}  |  shape: {byc_disk.shape}")
print("-" * 88)
print(byc_disk.to_string())

print(f"\n{sep}")
print("4) FIGURE INFO & SELECTED MEDIAN INDICES (BEFORE SHOWING FIGURE)")
print(sep)
print(f"Figure path : {out_fig}")
print(f"Grid shape  : 3 rows x {len(picks)} cols | dpi=150")
print("Median picks:", picks)
print(sep + "\n")

fig, ax = plt.subplots(3, len(picks), figsize=(2.6 * len(picks), 8))
for j, (c, i) in enumerate(picks):
    ax[0][j].imshow(X[i])
    ax[0][j].set_title(c, fontsize=8)
    ax[1][j].imshow(np.ma.masked_equal(Y[i], IGN), cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
    ax[2][j].imshow(PRED[i], cmap="viridis", vmin=0, vmax=2, interpolation="nearest")

ax[0][0].set_ylabel("image")
ax[1][0].set_ylabel("ground truth")
ax[2][0].set_ylabel("U-Net")
[a.set_xticks([]) or a.set_yticks([]) for a in ax.ravel()]

plt.suptitle("U-Net: one median-quality test cell per class", fontsize=10)
plt.tight_layout()
plt.savefig(out_fig, dpi=150)
plt.show()

print(f"Saved figure exists: {os.path.exists(out_fig)} -> {out_fig}")


# ## Cell 19: Explainability (Grad-CAM for ResNet, attention map for ViT) + inference function + gallery
# 
# 
# 
# 
# 

import os

os.makedirs(DIRS["figures"], exist_ok=True)


def heat_overlay(rgb, cam, alpha=0.45):
    cam = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    hm = cv2.cvtColor(cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.clip((1 - alpha) * rgb + alpha * hm, 0, 255).astype(np.uint8)


def make_overlay(rgb, m, alpha=0.4):
    o = rgb.astype(np.float32).copy()
    for k, col in [(1, (0, 200, 255)), (2, (255, 60, 120))]:
        mm = m == k
        o[mm] = (1 - alpha) * o[mm] + alpha * np.array(col, np.float32)
    return np.clip(o, 0, 255).astype(np.uint8)


@torch.enable_grad()
def gradcam_resnet(model, x, cls=None):
    model.eval()
    if USE_GRADCAM_LIB:
        try:
            from pytorch_grad_cam import GradCAM
            cam = GradCAM(model=model, target_layers=[model.layer4[-1]])(input_tensor=x)[0]
            with torch.no_grad():
                pr = model(x).softmax(1)[0].cpu().numpy()
            return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8), pr
        except Exception as e:
            print("pytorch-grad-cam unavailable -> built-in hooks (", type(e).__name__, ")")
    store = {}

    def fwd(m, i, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))

    h = model.layer4.register_forward_hook(fwd)
    try:
        model.zero_grad(set_to_none=True)
        out = model(x)
        c = int(out.argmax(1)) if cls is None else cls
        out[0, c].backward()
    finally:
        h.remove()
    cam = F.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8), out.softmax(1)[0].detach().cpu().numpy()


@torch.no_grad()
def vit_attention(model, x, mode="rollout"):
    model.eval()
    if mode == "last_layer":
        store = {}
        blk = model.encoder.layers[-1]
        h = blk.register_forward_hook(lambda m, i, o: store.__setitem__("x", i[0]))
        try:
            logits = model(x)
        finally:
            h.remove()
        a = blk.self_attention
        D_, H_ = a.embed_dim, a.num_heads
        q, k, _ = F.linear(blk.ln_1(store["x"]), a.in_proj_weight, a.in_proj_bias).chunk(3, -1)
        B_, N_, _ = q.shape
        q = q.view(B_, N_, H_, D_ // H_).transpose(1, 2)
        k = k.view(B_, N_, H_, D_ // H_).transpose(1, 2)
        att = ((q @ k.transpose(-2, -1)) / math.sqrt(D_ // H_)).softmax(-1)[:, :, 0, 1:].mean(1)
        g = int(round(math.sqrt(att.shape[-1])))
        m = F.interpolate(att.view(B_, 1, g, g), size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return (m - m.min()) / (m.max() - m.min() + 1e-8), logits.softmax(1)[0].cpu().numpy()

    atts, hs = [], []

    def pre(m, args, kwargs):
        kwargs = dict(kwargs)
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = True
        return args, kwargs

    def post(m, args, kwargs, out):
        atts.append(out[1].detach())

    for blk in model.encoder.layers:
        hs.append(blk.self_attention.register_forward_pre_hook(pre, with_kwargs=True))
        hs.append(blk.self_attention.register_forward_hook(post, with_kwargs=True))
    try:
        logits = model(x)
    finally:
        for h in hs:
            h.remove()
    N_ = atts[0].shape[-1]
    I_ = torch.eye(N_, device=x.device)
    R_ = I_.clone()
    for A in atts:
        A = 0.5 * A[0] + 0.5 * I_
        A = A / A.sum(-1, keepdim=True)
        R_ = A @ R_
    c = R_[0, 1:]
    g = int(round(math.sqrt(c.numel())))
    m = F.interpolate(c.view(1, 1, g, g), size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return (m - m.min()) / (m.max() - m.min() + 1e-8), logits.softmax(1)[0].cpu().numpy()


def tta_prob(model, im):
    return float(predict_probs_img(model, im, VIEWS3))


@torch.no_grad()
def predict_probs_img(model, im, views):
    model.eval()
    xb = torch.stack([prep_cls(im, v) for v in views]).to(DEVICE)
    with torch.autocast("cuda", enabled=USE_CUDA):
        lo = model(xb)
    return lo.float().softmax(1)[:, 1].mean().item()


def analyse_image(raw, attn_mode="rollout"):
    im, mk = letterbox(raw, np.zeros(raw.shape[:2], np.uint8))
    valid = mk != IGN
    pm = predict_masks(unet, im[None], valid[None])[0]
    rn = get_model("resnet50", PRIMARY_SEED).eval()
    vt = get_model("vit_b_16", PRIMARY_SEED).eval()
    x = prep_cls(im)[None].to(DEVICE)
    cam, _ = gradcam_resnet(rn, x)
    att, _ = vit_attention(vt, x, mode=attn_mode)
    pr, pv_ = tta_prob(rn, im), tta_prob(vt, im)
    return dict(im=im, pm=pm, cam=cam, att=att, p_resnet=pr, p_vit=pv_, p_ens=(pr + pv_) / 2, attn_mode=attn_mode)


def show_analysis(res, title="", save=None):
    im, pm = res["im"], res["pm"]
    cyt, nuc = int((pm == 1).sum()), int((pm == 2).sum())
    nc = nuc / max(cyt, 1)
    lab = lambda p: f"{'Abnormal' if p >= .5 else 'Normal'} (confidence {100 * max(p, 1 - p):.1f}%)"
    txt = (
        f"ResNet-50 (TTA): {lab(res['p_resnet'])}\n"
        f"ViT-B/16 (TTA): {lab(res['p_vit'])}\n"
        f"Ensemble (soft voting): {lab(res['p_ens'])}\n\n"
        f"cytoplasm pixels: {cyt}\n"
        f"nucleus pixels: {nuc}\n"
        f"N/C ratio: {nc:.3f}"
    )
    attn_title = "ViT last-layer attention" if res.get("attn_mode") == "last_layer" else "ViT attention rollout"
    fig, ax = plt.subplots(2, 3, figsize=(14, 9))
    ax[0][0].imshow(im)
    ax[0][0].set_title("Input " + title, fontsize=9)
    ax[0][1].imshow(pm, cmap="viridis", vmin=0, vmax=2, interpolation="nearest")
    ax[0][1].set_title("Predicted mask (0 bg, 1 cyto, 2 nucleus)", fontsize=9)
    ax[0][2].imshow(make_overlay(im, pm))
    ax[0][2].set_title("Overlay: cytoplasm (cyan) / nucleus (pink)", fontsize=9)
    ax[1][0].imshow(heat_overlay(im, res["cam"]))
    ax[1][0].set_title("ResNet-50 Grad-CAM", fontsize=9)
    ax[1][1].imshow(heat_overlay(im, res["att"]))
    ax[1][1].set_title(attn_title, fontsize=9)
    ax[1][2].text(0.02, 0.5, txt, fontsize=11, va="center", family="monospace")
    [a.axis("off") for a in ax.ravel()]
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    print(txt)
    if nuc == 0:
        print("WARNING: no nucleus detected - the image may not be a single-cell Pap-smear crop.")


def run_inference():
    from google.colab import files
    up = files.upload()
    if not up:
        print("No file uploaded.")
        return
    path = list(up)[0]
    try:
        raw = np.array(Image.open(path).convert("RGB"))
    except Exception as e:
        print("Failed to open image:", path, "| error:", type(e).__name__, e)
        return
    res = analyse_image(raw)
    out = f"{DIRS['figures']}/inference_{os.path.splitext(os.path.basename(path))[0]}.png"
    show_analysis(res, f"({path})", out)
    print("Saved:", out, "| exists:", os.path.exists(out))


# ---- XAI gallery: one median-position TEST cell from each of the 7 classes ----
t1 = time.time()
sel = []
for c in CLASSES7:
    ii = [int(i) for i in TE if df.cls7[i] == c]
    if ii:
        sel.append(ii[len(ii) // 2])
rn = get_model("resnet50", PRIMARY_SEED).eval()
vt = get_model("vit_b_16", PRIMARY_SEED).eval()

fig, ax = plt.subplots(3, len(sel), figsize=(2.4 * len(sel), 8))
for j, i in enumerate(sel):
    x = prep_cls(X[i])[None].to(DEVICE)
    cam, pr = gradcam_resnet(rn, x)
    att, pv_ = vit_attention(vt, x, mode="rollout")
    ax[0][j].imshow(X[i])
    ax[0][j].set_title(
        f"{df.cls7[i][:14]} | true {'Abn' if LABELS[i] else 'Norm'}\nResNet {pr[1]:.2f} | ViT {pv_[1]:.2f}",
        fontsize=7,
    )
    ax[1][j].imshow(heat_overlay(X[i], cam))
    ax[2][j].imshow(heat_overlay(X[i], att))

ax[0][0].set_ylabel("image")
ax[1][0].set_ylabel("ResNet Grad-CAM")
ax[2][0].set_ylabel("ViT attention rollout")
[a.set_xticks([]) or a.set_yticks([]) for a in ax.ravel()]
plt.tight_layout()

out_gallery = f"{DIRS['figures']}/xai_gallery_test.png"
plt.savefig(out_gallery, dpi=150)
plt.show()
print(f"Saved gallery: {out_gallery} | exists: {os.path.exists(out_gallery)} | indices: {sel}")
tick(f"XAI gallery done in {time.time() - t1:.1f}s (top: image + p(Abnormal); middle: Grad-CAM; bottom: ViT attention rollout)")


# ## Cell 20: Inference on a NEW image: class + confidence (TTA + ensemble) + mask + Grad-CAM + attention


run_inference()


# # Cell 21 — t-SNE of classifier embeddings (TEST images only)


from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

print("USE_CUDA:", USE_CUDA, "| DEVICE:", DEVICE)   # must say cuda / True for a fast run

def embed_model(name, seed, idxs, bs=64):
    m = copy.deepcopy(get_model(name, seed))
    if name == "resnet50":
        m.fc = nn.Identity()
    else:
        m.heads = nn.Identity()
    m.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idxs), bs):
            xb = torch.stack([prep_cls(X[i]) for i in idxs[s:s + bs]]).to(DEVICE)
            out.append(m(xb).float().cpu().numpy())
    del m
    return np.concatenate(out)

TEi = idx_of("test")
lab_te = df.label.values[TEi]
c7_te = df.cls7.values[TEi]

fig, ax = plt.subplots(2, 2, figsize=(13, 11))
sil = {}
for r, n in enumerate(NAMES2):
    t1 = time.time()
    emb = embed_model(n, PRIMARY_SEED, TEi)
    Z = TSNE(2, perplexity=20, init="pca", learning_rate="auto", random_state=SEED).fit_transform(emb)
    sil[n] = float(silhouette_score(emb, lab_te))
    tick(f"{n}: test embeddings {emb.shape} + t-SNE in {time.time() - t1:.0f}s | silhouette (Normal vs Abnormal, test only) = {sil[n]:.3f}")
    for lv, nm, cl in [(0, "Normal", "tab:blue"), (1, "Abnormal", "tab:red")]:
        ax[r][0].scatter(Z[lab_te == lv, 0], Z[lab_te == lv, 1], s=22, c=cl, label=nm, alpha=.8)
    ax[r][0].legend(fontsize=8)
    ax[r][0].set_title(f"{n}: Normal vs Abnormal (test only, n={len(TEi)}, silhouette {sil[n]:.2f})", fontsize=9)
    for c in CLASSES7:
        mk = c7_te == c
        if mk.any():
            ax[r][1].scatter(Z[mk, 0], Z[mk, 1], s=22, label=c, alpha=.85)
    ax[r][1].legend(fontsize=7)
    ax[r][1].set_title(f"{n}: 7 cell classes (test only)", fontsize=9)
plt.tight_layout()
plt.savefig(f"{DIRS['figures']}/tsne_embeddings.png", dpi=150)
plt.show()

pd.DataFrame([dict(model=k, silhouette_normal_vs_abnormal_test=v) for k, v in sil.items()]).to_csv(
    f"{DIRS['results']}/tsne_silhouette.csv", index=False)
print("Saved:", f"{DIRS['figures']}/tsne_embeddings.png", "|", f"{DIRS['results']}/tsne_silhouette.csv")
print("Note: test images only (n=121); no training or validation cells are plotted.")
if USE_CUDA:
    torch.cuda.empty_cache()


# ## Cell 21A: Post-Run Verification & GPU Cache Cleanup for t-SNE

import os
import time
import torch

out_tsne = f"{DIRS['figures']}/tsne_embeddings.png"
os.makedirs(DIRS["figures"], exist_ok=True)

if USE_CUDA:
    torch.cuda.empty_cache()

exists = os.path.exists(out_tsne)
size_kb = (os.path.getsize(out_tsne) / 1024.0) if exists else 0.0
mtime_str = time.ctime(os.path.getmtime(out_tsne)) if exists else "N/A"

print("--- Cell 21 Post-Run Improvements & Verification ---")
print(f"Figure path : {out_tsne}")
print(f"Exists      : {exists}")
print(f"Size (KB)   : {size_kb:.1f}")
print(f"Last updated: {mtime_str}")
print(f"CUDA cache  : {'cleared' if USE_CUDA else 'not applicable (CPU)'}")



# # Cell 22 — Robustness: Gaussian noise (5 draws), Gaussian blur, brightness; 3 training seeds

SIGMAS, BLURS, BRIGHT, N_DRAWS = [0.0, 0.01, 0.05, 0.1], [0, 1, 2, 3], [0.7, 0.85, 1.0, 1.15, 1.3], 5
Xte = X[TE]

@torch.no_grad()
def probs_imgs(model, imgs, bs=64):
    model.eval(); out = []
    for s in range(0, len(imgs), bs):
        xb = torch.stack([prep_cls(im) for im in imgs[s:s + bs]]).to(DEVICE)
        with torch.autocast("cuda", enabled=USE_CUDA):
            lo = model(xb)
        out.append(lo.float().softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)

rows = []
def add(kind, level, draw, seed, prs):
    prs = dict(prs); prs["ensemble"] = (prs["resnet50"] + prs["vit_b_16"]) / 2
    for n_, p in prs.items():
        rows.append(dict(perturbation=kind, level=level, draw=draw, seed=seed, model=n_, **cls_metrics(YTE, p)))

t1 = time.time()
for s in CLS_SEEDS:
    mdl = {n: get_model(n, s) for n in NAMES2}
    for sg in SIGMAS:
        for d in range(1 if sg == 0 else N_DRAWS):
            add("gaussian_noise", sg, d, s, {n: predict_probs(mdl[n], TE, ("orig",), sg, seed=1000 * s + d) for n in NAMES2})
    for bs in BLURS:
        imgs = Xte if bs == 0 else np.stack([cv2.GaussianBlur(im, (0, 0), bs) for im in Xte])
        add("gaussian_blur", bs, 0, s, {n: probs_imgs(mdl[n], imgs) for n in NAMES2})
    for f in BRIGHT:
        imgs = np.clip(Xte.astype(np.float32) * f, 0, 255).astype(np.uint8)
        add("brightness", f, 0, s, {n: probs_imgs(mdl[n], imgs) for n in NAMES2})
    tick(f"seed {s} done")

rob = pd.DataFrame(rows); rob.to_csv(f"{DIRS['results']}/robustness_raw.csv", index=False)
summ = rob.groupby(["perturbation", "level", "model"])[["f1", "recall", "specificity", "auc"]].agg(["mean", "std"])
summ.columns = ["_".join(c) for c in summ.columns]; summ = summ.reset_index(); summ.to_csv(f"{DIRS['results']}/robustness_summary.csv", index=False)
for kind in ["gaussian_noise", "gaussian_blur", "brightness"]:
    d = summ[summ.perturbation == kind]
    print(f"\n== {kind}: F1 mean ± std (over {len(CLS_SEEDS)} seeds" + (f" x {N_DRAWS} draws)" if kind == "gaussian_noise" else ")"))
    print(d.assign(f1=d.f1_mean.round(3).astype(str) + " ± " + d.f1_std.round(3).astype(str)).pivot(index="level", columns="model", values="f1").to_string())
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for a, kind in zip(ax, ["gaussian_noise", "gaussian_blur", "brightness"]):
    for n_ in ["resnet50", "vit_b_16", "ensemble"]:
        d = summ[(summ.perturbation == kind) & (summ.model == n_)]
        a.errorbar(d.level, d.f1_mean, yerr=d.f1_std.fillna(0), marker="o", capsize=3, label=n_)
    a.set_title(f"F1 vs {kind}"); a.set_xlabel("level"); a.set_ylabel("F1 (Abnormal)"); a.legend()
plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/robustness_all.png", dpi=150); plt.show()
tick("robustness done (same 121 test images, mean ± std over seeds and noise draws)")


# #  Cell 22A — Shortcut check: image size / padding / absolute scale (no retraining)

from sklearn.ensemble import RandomForestClassifier
META = {"name", "cls7", "label", "split"}
trm, tem = (df["split"] == "train").values, (df["split"] == "test").values; y_all = df.label.values
pad_frac = 1.0 - VALID.mean((1, 2)); H_, W_ = SZ[:, 0].astype(float), SZ[:, 1].astype(float)
info = pd.DataFrame(dict(cls7=df.cls7, label=df.label, H=H_, W=W_, aspect=np.maximum(H_, W_) / np.minimum(H_, W_), pad_frac=pad_frac))
print("== original size and letterbox padding by class ==\n", info.groupby("cls7")[["H", "W", "aspect", "pad_frac"]].agg(["mean", "std"]).round(2).to_string())
print("\n== by Normal(0)/Abnormal(1) ==\n", info.groupby("label")[["H", "W", "aspect", "pad_frac"]].mean().round(3).to_string())

def auc_dir(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)
FP_ = F_PRED[[c for c in F_PRED.columns if c not in META]].fillna(0)
sets = {"image size only (H, W, aspect)": pd.DataFrame(dict(H=H_, W=W_, aspect=info.aspect)),
        "padding fraction only": pd.DataFrame(dict(pad=pad_frac)),
        "absolute areas only (nuc_area_px, cyto_area_px)": FP_[["nuc_area_px", "cyto_area_px"]],
        "scale-free features only (no *_px)": FP_[[c for c in FP_.columns if not c.endswith("_px")]],
        "all mask features": FP_}
rows = []
for k, Fd in sets.items():
    rf = RandomForestClassifier(300, random_state=SEED, class_weight="balanced", n_jobs=-1).fit(Fd[trm], y_all[trm])
    p = rf.predict_proba(Fd[tem])[:, 1]; pr = (p >= .5).astype(int)
    rows.append(dict(features=k, auc=roc_auc_score(y_all[tem], p), f1=f1_score(y_all[tem], pr), recall=recall_score(y_all[tem], pr)))
fs = pd.DataFrame(rows); fs.to_csv(f"{DIRS['results']}/shortcut_feature_sets.csv", index=False)
print("\n== Random-Forest (train -> test) on shortcut-prone feature sets ==\n", fs.round(3).to_string(index=False))
single = {"pad_frac": pad_frac, "H": H_, "W": W_, "nuc_area_px": FP_["nuc_area_px"].values, "cyto_area_px": FP_["cyto_area_px"].values}
print("\n== single-feature test AUC (direction-free) ==", {k: round(auc_dir(y_all[tem], v[tem]), 3) for k, v in single.items()})

# ---- padding test: replace the replicated border by a constant colour, NO retraining ----
@torch.no_grad()
def probs_imgs(model, imgs, bs=64):
    model.eval(); out = []
    for s in range(0, len(imgs), bs):
        xb = torch.stack([prep_cls(im) for im in imgs[s:s + bs]]).to(DEVICE)
        with torch.autocast("cuda", enabled=USE_CUDA):
            lo = model(xb)
        out.append(lo.float().softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)

Vte = VALID[TE]; print(f"\ntest images with padding: {(Vte.mean((1, 2)) < 0.999).sum()} / {len(TE)} | mean padding fraction {1 - Vte.mean():.3f}")
variants = {"replicate (as trained)": X[TE]}
for nm, col in [("constant gray (ImageNet mean)", (124, 116, 104)), ("constant black", (0, 0, 0))]:
    Xg = X[TE].copy(); Xg[~Vte] = np.array(col, np.uint8); variants[nm] = Xg
rows = []
for s in CLS_SEEDS:
    for n_ in NAMES2:
        m = get_model(n_, s)
        for vn, imgs in variants.items():
            rows.append(dict(model=n_, seed=s, padding=vn, **cls_metrics(YTE, probs_imgs(m, imgs))))
pt = pd.DataFrame(rows); pt.to_csv(f"{DIRS['results']}/shortcut_padding_test.csv", index=False)
g = pt.groupby(["model", "padding"], sort=False)[["f1", "recall", "auc", "FN", "FP"]].agg(["mean", "std"]).round(3)
print("\n== test metrics when the padding colour is changed (3 seeds) ==\n", g.to_string())
base = pt[pt.padding.str.startswith("replicate")].groupby("model").f1.mean()
for n_ in NAMES2:
    worst = pt[(pt.model == n_) & ~pt.padding.str.startswith("replicate")].groupby("padding").f1.mean().min()
    print(f"{n_}: F1 {base[n_]:.3f} -> worst padded variant {worst:.3f} (drop {base[n_] - worst:+.3f}) ->", "reliance on padding is LOW" if base[n_] - worst < 0.03 else "CHECK: noticeable reliance on padding")


# #  Cell 22B — ResNet-50 vs ViT-B/16: McNemar per seed + paired bootstrap of the F1 difference

def f1_rows(pred, y):
    tp = ((pred == 1) & (y == 1)).sum(1); fp = ((pred == 1) & (y == 0)).sum(1); fn = ((pred == 0) & (y == 1)).sum(1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)

B_ = 5000; IDX = np.random.default_rng(SEED).integers(0, len(YTE), (B_, len(YTE))); Yb = YTE[IDX]
def boot_diff(pa, pb):
    return f1_rows((pa >= .5).astype(int)[IDX], Yb) - f1_rows((pb >= .5).astype(int)[IDX], Yb)

rows = []
for a_, b_, lab in [("resnet50", "vit_b_16", "plain"), ("resnet50+tta", "vit_b_16+tta", "TTA")]:
    allb = []
    for s in CLS_SEEDS:
        pa, pb = cfg_probs(a_, s), cfg_probs(b_, s); d = boot_diff(pa, pb); allb.append(d)
        bb, cc, pv = mcnemar(pa, pb)
        rows.append(dict(setting=lab, seed=s, f1_resnet=cls_metrics(YTE, pa)["f1"], f1_vit=cls_metrics(YTE, pb)["f1"], only_resnet_wrong=bb, only_vit_wrong=cc, mcnemar_p=pv,
                         diff_ci_low=np.percentile(d, 2.5), diff_ci_high=np.percentile(d, 97.5)))
    pooled = np.mean(allb, 0)   # same resampled images for every seed, averaged over seeds
    rows.append(dict(setting=lab, seed="pooled (mean of 3 seeds)", f1_resnet=np.nan, f1_vit=np.nan, only_resnet_wrong=np.nan, only_vit_wrong=np.nan, mcnemar_p=np.nan,
                     diff_ci_low=np.percentile(pooled, 2.5), diff_ci_high=np.percentile(pooled, 97.5)))
pt2 = pd.DataFrame(rows); pt2.to_csv(f"{DIRS['results']}/resnet_vs_vit_paired_tests.csv", index=False)
print(pt2.round(4).to_string(index=False))
print("\n(F1 difference = ResNet-50 minus ViT-B/16; McNemar p-values are uncorrected)")
for lab in ["plain", "TTA"]:
    r = pt2[(pt2.setting == lab) & pt2.seed.astype(str).str.startswith("pooled")].iloc[0]
    print(f"[{lab}] pooled 95% CI of the F1 difference: [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}] ->",
          "interval excludes 0 (ResNet-50 higher in this test set)" if r.diff_ci_low > 0 else "interval includes 0: ResNet-50 is numerically higher but the difference is not statistically stable")


# # Cell 22C — Calibration: ECE, Brier score, reliability diagram


from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); ids = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1); tot = 0.0
    for b in range(bins):
        m = ids == b
        if m.any(): tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)

CAL = ["resnet50", "vit_b_16", "ensemble", "ensemble+tta"]; rows = []
for c in CAL:
    for s in CLS_SEEDS:
        p = cfg_probs(c, s); rows.append(dict(config=c, seed=s, ece=ece(YTE, p), brier=brier_score_loss(YTE, p)))
cal = pd.DataFrame(rows); cal.to_csv(f"{DIRS['results']}/calibration_ece_per_seed.csv", index=False)
cal_s = cal.groupby("config", sort=False)[["ece", "brier"]].agg(["mean", "std"]).round(4); cal_s.to_csv(f"{DIRS['results']}/calibration_ece.csv")
print(cal_s.to_string()); print("\nNote: 121 test images -> ECE is a noisy estimate (10 equal-width bins).")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for c in CAL[:3]:
    fr, mp = calibration_curve(YTE, cfg_probs(c, PRIMARY_SEED), n_bins=5, strategy="quantile"); ax[0].plot(mp, fr, marker="o", label=c)
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_xlabel("mean predicted P(Abnormal)"); ax[0].set_ylabel("observed fraction Abnormal"); ax[0].set_title(f"Reliability (test, seed {PRIMARY_SEED})"); ax[0].legend()
for c in CAL[:2]: ax[1].hist(cfg_probs(c, PRIMARY_SEED), bins=20, range=(0, 1), alpha=.55, label=c)
ax[1].set_title("Predicted P(Abnormal) distribution"); ax[1].set_xlabel("P(Abnormal)"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{DIRS['figures']}/calibration_reliability.png", dpi=150); plt.show()


# ## Cell 23: Export models to ONNX (with onnxruntime verification)


import importlib.util
if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
    ok = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], capture_output=True, text=True).returncode == 0
    print("installed onnx + onnxruntime:", ok)

def export_onnx(model, name, size):
    path = f"{DIRS['onnx']}/{name}.onnx"; m = copy.deepcopy(model).cpu().eval(); dummy = torch.randn(1, 3, size, size)
    with torch.no_grad():
        ref = m(dummy).numpy()
    done, last = False, ""
    for kw in (dict(dynamo=False), {}):
        try:
            torch.onnx.export(m, dummy, path, input_names=["input"], output_names=["logits"], opset_version=17, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, **kw); done = True; break
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:160]}"
    if not done:
        print(f" {name}: export FAILED -> {last}"); return
    try:
        import onnxruntime as ort
        o = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"input": dummy.numpy()})[0]
        print(f" {name}.onnx saved ({os.path.getsize(path) / 1e6:.1f} MB) | onnxruntime max|diff| vs PyTorch = {np.abs(o - ref).max():.2e}")
    except Exception as e:
        print(f" {name}.onnx saved ({os.path.getsize(path) / 1e6:.1f} MB) | verification skipped: {type(e).__name__}")

export_onnx(get_model("resnet50", PRIMARY_SEED), "resnet50_classifier", CLS_IMG)
export_onnx(get_model("vit_b_16", PRIMARY_SEED), "vit_b_16_classifier", CLS_IMG)
export_onnx(unet, "unet_segmentation", IMG)
print("ONNX folder:", DIRS["onnx"], "->", sorted(os.listdir(DIRS["onnx"])))


# # Cell 23B — Bonus: ResNet-50 (CNN) vs ViT-B/16 (Transformer) comparison

import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from google.colab import drive
if not os.path.isdir("/content/drive/MyDrive"): drive.mount("/content/drive")
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"; R_, MD_, FD_ = f"{BASE}/results", f"{BASE}/models", f"{BASE}/figures"

arch = pd.DataFrame([
    dict(model="ResNet-50", paradigm="CNN", mechanism="residual convolutions (local texture / shape)", weights=[f"resnet50_s{s}_best.pt" for s in (42, 43, 44)]),
    dict(model="ViT-B/16", paradigm="Vision Transformer", mechanism="16x16 patches + global multi-head self-attention", weights=[f"vit_b_16_s{s}_best.pt" for s in (42, 43, 44)])])
arch["weights_found"] = arch.weights.map(lambda ws: sum(os.path.exists(f"{MD_}/{w}") for w in ws)).astype(str) + "/3"
print(arch.drop(columns="weights").to_string(index=False))

agg = pd.read_csv(f"{R_}/cls_configs_mean_std.csv", header=[0, 1], index_col=0); per = pd.read_csv(f"{R_}/cls_configs_per_seed.csv")
cfgs = ["resnet50", "resnet50+tta", "vit_b_16", "vit_b_16+tta", "ensemble", "ensemble+tta"]; mets = ["accuracy", "precision", "recall", "specificity", "f1", "auc", "pr_auc"]
tab = pd.DataFrame({m.upper(): [f"{agg.loc[c, (m, 'mean')]:.3f} ± {agg.loc[c, (m, 'std')]:.3f}" for c in cfgs] for m in mets}, index=cfgs)
tab["FN (sum of 3 seeds)"] = [int(per[per.config == c].FN.sum()) for c in cfgs]; tab["FP (sum of 3 seeds)"] = [int(per[per.config == c].FP.sum()) for c in cfgs]
tab.index.name = "configuration"; tab.to_csv(f"{R_}/bonus_comparison_table.csv"); print("\n== mean ± std over seeds (test, threshold 0.5) ==\n", tab.to_string())

col = {"resnet50": "tab:blue", "vit_b_16": "tab:orange", "ensemble": "tab:green"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for a, m in zip(ax, ["f1", "recall", "auc"]):
    for i, c in enumerate(cfgs):
        v = per[per.config == c][m].values; cc = col[c.split("+")[0]]
        a.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, s=22, color=cc, alpha=.6)
        a.errorbar(i, v.mean(), yerr=v.std(ddof=1), fmt="D", color="k", capsize=4, ms=6)
    a.set_xticks(range(len(cfgs))); a.set_xticklabels(cfgs, rotation=25, ha="right"); a.set_title(f"{m.upper()} (dots = seeds, diamond = mean ± std)"); a.grid(axis="y", ls="--", alpha=.4)
ax[0].set_ylabel("score (zoomed y-axis)")
plt.suptitle("ResNet-50 vs ViT-B/16 on the Herlev test set (121 cells)", fontweight="bold"); plt.tight_layout()
plt.savefig(f"{FD_}/bonus_resnet_vs_vit.png", dpi=200); plt.show()
p = f"{R_}/resnet_vs_vit_paired_tests.csv"
print("\n== paired tests ==\n", pd.read_csv(p).round(4).to_string(index=False) if os.path.exists(p) else "run Cell 22B first")
print("\nSaved:", f"{R_}/bonus_comparison_table.csv", "|", f"{FD_}/bonus_resnet_vs_vit.png")


# ## Cell 24: Final results summary (reads the saved CSV files only)

import os, io, contextlib, pandas as pd
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"; R_ = f"{BASE}/results"
def T(name, idx=False, **kw):
    p = f"{R_}/{name}"
    return pd.read_csv(p, **kw).round(3).to_string(index=idx) if os.path.exists(p) else f"(missing: {name} - run the cell that creates it)"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    f_ = pd.read_csv(f"{R_}/features_pred_masks.csv")
    print("=" * 80); print("HERLEV PIPELINE - RESULTS SUMMARY"); print("=" * 80)
    print("\n[1] Dataset:", len(f_), "cells | groups = file-ID prefix (proxy for slide, NOT verified patient IDs)")
    print(pd.crosstab(f_.label.map({0: "Normal", 1: "Abnormal"}), f_["split"], margins=True).to_string())
    print("\n[2] U-Net (pooled over pixels):"); print(T("seg_metrics.csv"))
    print("\n[2b] Dice pooled vs per-cell (test):"); print(T("seg_dice_pooled_vs_percell.csv"))
    print("\n[3] Feature Random-Forest baselines (test):"); print(T("feature_rf_baseline.csv"))
    print("\n[3b] Shortcut check - feature sets:"); print(T("shortcut_feature_sets.csv"))
    print("\n[3c] Padding colour test (no retraining):"); print(T("shortcut_padding_test.csv"))
    print("\n[4] Classifiers, mean/std over seeds:"); print(T("cls_configs_mean_std.csv", idx=True, header=[0, 1], index_col=0))
    print("\n[5] Primary seed with 95% bootstrap CI:"); print(T("cls_configs_primary_ci.csv"))
    print("\n[6] ResNet-50 vs ViT-B/16 paired tests:"); print(T("resnet_vs_vit_paired_tests.csv"))
    print("\n[7] Calibration:"); print(T("calibration_ece.csv", idx=True, header=[0, 1], index_col=0))
    print("\n[8] Robustness (F1 mean/std):"); print(T("robustness_summary.csv"))
    print("\n[9] t-SNE silhouette (test only):"); print(T("tsne_silhouette.csv"))
txt = buf.getvalue(); print(txt); open(f"{R_}/final_summary.txt", "w", encoding="utf-8").write(txt)
print("saved:", f"{R_}/final_summary.txt")


# ## Cell 25: requirements.txt


import sys, subprocess, importlib.metadata as md
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"
PKGS = ["torch", "torchvision", "numpy", "pandas", "scikit-learn", "scikit-image", "scipy", "opencv-python", "matplotlib", "pillow"]
OPTIONAL = ["onnx", "onnxruntime", "grad-cam"]   # ONNX export (Cell 23) / optional Grad-CAM library
req = [f"# Python {sys.version.split()[0]} | Google Colab (T4 GPU)"]
for p in PKGS:
    try: req.append(f"{p}=={md.version(p)}")
    except Exception: print("not installed here:", p)
for p in OPTIONAL:
    try: req.append(f"{p}=={md.version(p)}")
    except Exception: req.append(f"{p}   # not installed in this session (needed only for the ONNX export)")
fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
open(f"{BASE}/requirements.txt", "w").write("\n".join(req) + "\n"); open(f"{BASE}/requirements_full_freeze.txt", "w").write("\n".join(fr) + "\n")
print(f"requirements.txt saved ({len(req)} lines) + requirements_full_freeze.txt ({len(fr)} packages)"); print("\n".join(req))


# ## Cell 26: README.md


import os, pandas as pd
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"; R_ = f"{BASE}/results"
DRIVE_LINK = ""   # <- optional: paste the share link of the Drive folder that holds the model weights / ONNX files

def tbl(name, idx=False, filt=None, **kw):
    try:
        d = pd.read_csv(f"{R_}/{name}", **kw)
        if filt is not None: d = d[filt(d)]
        return d.round(3).to_string(index=idx)
    except Exception as e:
        return f"(not available: {type(e).__name__})"
seg_tbl = tbl("seg_metrics.csv", filt=lambda d: d.split == "test")
cls_tbl = tbl("cls_configs_mean_std.csv", idx=True, header=[0, 1], index_col=0)
pair_tbl = tbl("resnet_vs_vit_paired_tests.csv")
w_note = f"Model weights and ONNX files are NOT in this ZIP (about 5 GB). Link: {DRIVE_LINK}" if DRIVE_LINK else "Model weights and ONNX files are NOT in this ZIP (about 5 GB); they are kept on the team's Google Drive."

readme = f"""# Cervical-cancer cell screening on the Herlev Pap-smear dataset

Team: Renad Nahar AL-Otaibi, Lina Eidhah Alnemari, Renad Saad AL-osaimi

Pipeline: preprocessing -> U-Net segmentation (background / cytoplasm / nucleus) -> feature extraction -> ResNet-50 vs ViT-B/16 classification (Normal vs Abnormal) -> evaluation -> error analysis -> explainability (Grad-CAM, attention rollout) -> robustness / calibration / shortcut checks -> ONNX export.

## ZIP structure
report/ final report (PDF)
dataset/ Herlev image dataset used (7 classes; image + mask files)
code/ notebook (.ipynb) and the same code as a .py script
results/ CSV tables, final_summary.txt, segmentation_outputs/ (predicted masks + segmented cells)
figures/ all figures used in the report
requirements.txt, README.md

{w_note}

## How to run (Google Colab, T4 GPU)
1. Put `smear2005.zip` (official Herlev release) in the root of My Drive.
2. Open the notebook in `code/`, choose Runtime > T4 GPU and run the cells in order (Cell 2: `QUICK=True` = fast smoke test).
3. To test one new image without running the notebook: run only the FAST-RUN cell (needs the trained weights on Drive) and upload a cell image.

## Scientific design
- Group-aware stratified split (file-ID prefix used as a proxy for the slide; it is not a verified patient ID), no group shared between train/val/test.
- Augmentation on the training split only; letterbox padding is an ignore label (255) excluded from loss, Dice and IoU.
- Main results at threshold 0.5; any calibrated threshold is chosen on validation only.
- 3 seeds (42, 43, 44): mean ± std; 95% bootstrap CI; McNemar exact test; paired bootstrap of the F1 difference.
- Extras: TTA, soft-voting ensemble, Random-Forest baselines, shortcut/padding checks, calibration (ECE), noise / blur / brightness robustness, t-SNE (test set only).

## Key results (test set, 121 cells)
U-Net (Dice/IoU pooled over pixels; per-cell Dice is in `results/seg_dice_pooled_vs_percell.csv`):
{seg_tbl}

Classifiers (mean/std over 3 seeds):
{cls_tbl}

ResNet-50 vs ViT-B/16 paired tests:
{pair_tbl}

## Limitations
- Single-cell crops only (not whole slides); 917 images; the test set is small (121) and easier than validation.
- Groups are inferred from file names; ViT used the same hyper-parameters as ResNet-50 and may need different ones.
- U-Net trained with one seed; the noise test is on the same 121 images.
- Not a clinical tool.
"""
open(f"{BASE}/README.md", "w", encoding="utf-8").write(readme); print("README.md saved:", f"{BASE}/README.md", f"({len(readme.splitlines())} lines)")


# #  Cell 26B — Tidy: move stale / duplicate / empty files into _archive (nothing is deleted)

import os, re, shutil
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"; ARCH = f"{BASE}/_archive"; moved = []
def mv(sub, f):
    src = f"{BASE}/{sub}/{f}"
    if os.path.isfile(src):
        os.makedirs(f"{ARCH}/{sub}", exist_ok=True); shutil.move(src, f"{ARCH}/{sub}/{f}"); moved.append(f"{sub}/{f}")
for f in ["bonus_chart_metrics_comparison.png", "bonus_chart_metrics_heatmap.png", "bonus_chart_tta_effect.png", "bonus_resnet50_vs_vit_comparison.png", "noise_robustness.png"]: mv("figures", f)
for f in ["bonus_classification_comparison.txt", "bonus_full_comparison_report.txt", "noise_robustness.csv"]: mv("results", f)
for sub in ["figures", "results", "models", "onnx"]:
    d = f"{BASE}/{sub}"
    for f in sorted(os.listdir(d)):
        p = f"{d}/{f}"
        if os.path.isfile(p) and (os.path.getsize(p) == 0 or re.search(r" \(\d+\)\.", f)): mv(sub, f)
print("moved to _archive:"); [print("  ", m) for m in moved] if moved else print("  nothing")


# # Cell 27 — Build the submission folder (code + dataset + results + figures; the report PDF comes in Cell 28)

from google.colab import drive
import os, re, json, shutil, time
if not os.path.isdir("/content/drive/MyDrive"): drive.mount("/content/drive")
ROOT = "/content/drive/MyDrive"; BASE = f"{ROOT}/Herlev_Project_v2_Clean"
DS_SRC = f"{ROOT}/Herlev_Dataset_v2/smear2005/New database pictures"
NB_PATH = f"{ROOT}/Herlev_Cervical_Cancer_Pipeline.ipynb"    # save the notebook (Ctrl+S) BEFORE running this cell
LAST, FIRST, PROJ = "AlOtaibi", "Renad", "CervicalCancer_Herlev"   # ZIP = LastName_FirstName_Projectname.zip
INCLUDE_ONNX = False       # ~535 MB
INCLUDE_WEIGHTS = False    # *_best.pt only, ~1.5 GB
NAME = f"{LAST}_{FIRST}_{PROJ}"; SUB = f"/content/{NAME}"
for p in [DS_SRC, NB_PATH, f"{BASE}/README.md", f"{BASE}/requirements.txt", f"{BASE}/results", f"{BASE}/figures"]:
    assert os.path.exists(p), f"missing: {p}"
if os.path.isdir(SUB): shutil.rmtree(SUB)
[os.makedirs(f"{SUB}/{d}") for d in ["report", "dataset", "code", "results", "figures"]]

t1 = time.time()
shutil.copytree(DS_SRC, f"{SUB}/dataset/Herlev_New_Pap_Smear")
n_ds = sum(len(f) for _, _, f in os.walk(f"{SUB}/dataset")); assert n_ds == 1834, f"dataset files = {n_ds} (expected 1834)"
shutil.copytree(f"{BASE}/results", f"{SUB}/results", dirs_exist_ok=True)
shutil.copytree(f"{BASE}/seg_outputs", f"{SUB}/results/segmentation_outputs", dirs_exist_ok=True)
shutil.copytree(f"{BASE}/figures", f"{SUB}/figures", dirs_exist_ok=True)
shutil.copy2(f"{BASE}/README.md", SUB); shutil.copy2(f"{BASE}/requirements.txt", SUB)
if INCLUDE_ONNX: shutil.copytree(f"{BASE}/onnx", f"{SUB}/onnx")
if INCLUDE_WEIGHTS:
    os.makedirs(f"{SUB}/models"); [shutil.copy2(f"{BASE}/models/{f}", f"{SUB}/models") for f in os.listdir(f"{BASE}/models") if f.endswith("_best.pt")]

# code: notebook + the same code as a .py script (built from the saved notebook)
nb = json.load(open(NB_PATH, encoding="utf-8")); shutil.copy2(NB_PATH, f"{SUB}/code/{NAME}_notebook.ipynb")
out = ["# -*- coding: utf-8 -*-", "# Exported from the Colab notebook (Google Colab only: Drive paths, GPU). Cells appear in notebook order.", ""]
for c in nb["cells"]:
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if c["cell_type"] == "markdown": out += ["# " + l for l in src.splitlines()] + [""]
    else: out += [("# " + l if l.lstrip().startswith(("!", "%")) else l) for l in src.splitlines()] + ["", ""]
open(f"{SUB}/code/{NAME}_script.py", "w", encoding="utf-8").write("\n".join(out))

tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(SUB) for f in fs) / 1e6
print(f"built {SUB} in {time.time() - t1:.0f}s | {tot:.0f} MB uncompressed")
for d in sorted(os.listdir(SUB)):
    p = f"{SUB}/{d}"; print("  ", d + ("/" if os.path.isdir(p) else ""), "" if os.path.isfile(p) else f"({sum(len(f) for _, _, f in os.walk(p))} files)")
print("\nNEXT: run Cell 28 and upload the final report PDF.")


# ## Cell 28: Create the final ZIP


from google.colab import files, drive
import os, shutil, zipfile, time
if not os.path.isdir("/content/drive/MyDrive"): drive.mount("/content/drive")
ROOT = "/content/drive/MyDrive"
assert os.path.isdir(SUB), "Run Cell 27 first (same session)"

print("Select your FINAL REPORT PDF in the upload dialog ...")
up = files.upload()
pdfs = [f for f in up if f.lower().endswith(".pdf")]
assert pdfs, "No PDF uploaded - run this cell again and choose the report PDF"
for f in os.listdir(f"{SUB}/report"): os.remove(f"{SUB}/report/{f}")
for i, f in enumerate(pdfs):
    dst = f"{SUB}/report/{NAME}_Report.pdf" if len(pdfs) == 1 else f"{SUB}/report/{f}"
    shutil.move(f, dst)

# checks against the instructor's requirements
n_ds = sum(len(f) for _, _, f in os.walk(f"{SUB}/dataset"))
checks = {"report PDF in report/": any(f.endswith(".pdf") for f in os.listdir(f"{SUB}/report")),
          "dataset has 1834 files": n_ds == 1834,
          "code/ has .ipynb": any(f.endswith(".ipynb") for f in os.listdir(f"{SUB}/code")),
          "code/ has .py": any(f.endswith(".py") for f in os.listdir(f"{SUB}/code")),
          "README.md + requirements.txt": os.path.exists(f"{SUB}/README.md") and os.path.exists(f"{SUB}/requirements.txt"),
          "results/ and figures/ not empty": len(os.listdir(f"{SUB}/results")) > 0 and len(os.listdir(f"{SUB}/figures")) > 0}
for k, v in checks.items(): print("  ", "OK     " if v else "MISSING", k)
assert all(checks.values()), "Fix the MISSING items above before zipping"

t1 = time.time()
zp = shutil.make_archive(f"/content/{NAME}", "zip", root_dir="/content", base_dir=NAME)
with zipfile.ZipFile(zp) as z:
    assert z.testzip() is None, "ZIP integrity check failed"
    names = z.namelist(); print("ZIP entries:", len(names), "| top folders:", sorted({n.split("/")[1] for n in names if n.count("/") >= 2}))
dest = f"{ROOT}/{NAME}.zip"; shutil.copy2(zp, dest)
print(f"\nDONE: {dest} | {os.path.getsize(dest) / 1e6:.1f} MB | {time.time() - t1:.0f}s")
print("Now upload this ONE file to the Drive folder the instructor asked for.")
print("Old items you can delete manually from My Drive root: AlOtaibi_Renad_and_2Students_* (folder + zip), LastName_FirstName_* (folder + zip).")


# # Cell 30 — FAST-RUN (standalone): run ONLY this cell in a fresh session

from google.colab import drive, files
import os, re, math, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import matplotlib.pyplot as plt
from PIL import Image
if not os.path.isdir("/content/drive/MyDrive"): drive.mount("/content/drive")

DEMO_FROM_TEST = True   # first show one Normal + one Abnormal image from the held-out TEST split
ASK_UPLOAD = True       # then open the upload dialog for your own image
USE_CUDA = torch.cuda.is_available(); DEVICE = "cuda" if USE_CUDA else "cpu"
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if USE_CUDA else "no GPU (works, but slower)")
ROOT = "/content/drive/MyDrive"; BASE = f"{ROOT}/Herlev_Project_v2_Clean"; MD, FD = f"{BASE}/models", f"{BASE}/figures"
DS_SRC = f"{ROOT}/Herlev_Dataset_v2/smear2005/New database pictures"; SEED_I = 42
IMG, CLS_IMG, IGN = 256, 224, 255; VIEWS3 = ("orig", "hflip", "zoom")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
need = [f"{MD}/unet_best.pt", f"{MD}/resnet50_s{SEED_I}_best.pt", f"{MD}/vit_b_16_s{SEED_I}_best.pt", f"{BASE}/results/split.csv"]
miss = [p for p in need if not os.path.exists(p)]; assert not miss, "Missing files:\n" + "\n".join(miss)

def letterbox(img, size=IMG):
    h, w = img.shape[:2]; s = size / max(h, w); nh, nw = max(1, round(h * s)), max(1, round(w * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    t, l = (size - nh) // 2, (size - nw) // 2; img = cv2.copyMakeBorder(img, t, size - nh - t, l, size - nw - l, cv2.BORDER_REPLICATE)
    valid = np.zeros((size, size), bool); valid[t:t + nh, l:l + nw] = True; return img, valid

def to_tensor(im):
    return (torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0 - MEAN) / STD

def prep_cls(im, view="orig"):
    if view == "zoom":
        c = int(round(0.9 * im.shape[0])); o = (im.shape[0] - c) // 2; im = im[o:o + c, o:o + c]
    im = cv2.resize(im, (CLS_IMG, CLS_IMG), interpolation=cv2.INTER_AREA)
    return to_tensor(im[:, ::-1] if view == "hflip" else im)

def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__(); self.c = nn.Sequential(cbr(cin + cskip, cout), cbr(cout, cout))
    def forward(self, x, skip):
        return self.c(torch.cat([F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False), skip], 1))

class UNet(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__(); r = torchvision.models.resnet34(weights=None)
        self.l0 = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool; self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4, self.u3, self.u2, self.u1 = Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 32); self.head = nn.Conv2d(32, n_classes, 1)
    def forward(self, x):
        e0 = self.l0(x); e1 = self.l1(self.pool(e0)); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        d = self.u1(self.u2(self.u3(self.u4(e4, e3), e2), e1), e0); return self.head(F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False))

def build_cls(name):
    if name == "resnet50":
        m = torchvision.models.resnet50(weights=None); m.fc = nn.Linear(2048, 2)
    else:
        m = torchvision.models.vit_b_16(weights=None); m.heads.head = nn.Linear(768, 2)
    return m

def load_weights(model, fname):
    model.load_state_dict(torch.load(f"{MD}/{fname}", map_location=DEVICE, weights_only=False)); return model.to(DEVICE).eval()

unet = load_weights(UNet(), "unet_best.pt"); rn = load_weights(build_cls("resnet50"), f"resnet50_s{SEED_I}_best.pt"); vt = load_weights(build_cls("vit_b_16"), f"vit_b_16_s{SEED_I}_best.pt")
print("loaded: U-Net + ResNet-50 + ViT-B/16 (seed", SEED_I, ")")

def heat_overlay(rgb, cam, alpha=0.45):
    cam = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0])); hm = cv2.cvtColor(cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.clip((1 - alpha) * rgb + alpha * hm, 0, 255).astype(np.uint8)

def make_overlay(rgb, m, alpha=0.4):
    o = rgb.astype(np.float32).copy()
    for k, col in [(1, (0, 200, 255)), (2, (255, 60, 120))]:
        mm = m == k; o[mm] = (1 - alpha) * o[mm] + alpha * np.array(col, np.float32)
    return np.clip(o, 0, 255).astype(np.uint8)

@torch.enable_grad()
def gradcam_resnet(model, x):
    store = {}
    def fwd(m, i, o):
        store["a"] = o; o.register_hook(lambda g: store.__setitem__("g", g))
    h = model.layer4.register_forward_hook(fwd)
    try:
        model.zero_grad(set_to_none=True); out = model(x); out[0, int(out.argmax(1))].backward()
    finally:
        h.remove()
    cam = F.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy(); model.zero_grad(set_to_none=True)
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

@torch.no_grad()
def vit_attention(model, x):   # Attention Rollout over all layers
    atts, hs = [], []
    def pre(m, args, kwargs):
        kwargs = dict(kwargs); kwargs["need_weights"] = True; kwargs["average_attn_weights"] = True; return args, kwargs
    def post(m, args, kwargs, out):
        atts.append(out[1].detach())
    for blk in model.encoder.layers:
        hs.append(blk.self_attention.register_forward_pre_hook(pre, with_kwargs=True)); hs.append(blk.self_attention.register_forward_hook(post, with_kwargs=True))
    try:
        model(x)
    finally:
        for h in hs: h.remove()
    N_ = atts[0].shape[-1]; I_ = torch.eye(N_, device=x.device); R_ = I_.clone()
    for A in atts:
        A = 0.5 * A[0] + 0.5 * I_; A = A / A.sum(-1, keepdim=True); R_ = A @ R_
    c = R_[0, 1:]; g = int(round(math.sqrt(c.numel())))
    m = F.interpolate(c.view(1, 1, g, g), size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return (m - m.min()) / (m.max() - m.min() + 1e-8)

@torch.no_grad()
def tta_prob(model, im):
    xb = torch.stack([prep_cls(im, v) for v in VIEWS3]).to(DEVICE)
    with torch.autocast("cuda", enabled=USE_CUDA):
        lo = model(xb)
    return lo.float().softmax(1)[:, 1].mean().item()

# ---- where does the image come from? (Herlev split lookup) ----
SPLIT = pd.read_csv(f"{BASE}/results/split.csv"); SPLIT["id"] = SPLIT.name.str.rsplit(".", n=1).str[0]; SPLIT_OF = dict(zip(SPLIT.id, SPLIT.split))
DSMAP = {os.path.splitext(f)[0]: os.path.join(dp, f) for dp, _, fs in os.walk(DS_SRC) for f in fs if f.lower().endswith(".bmp") and not f.lower().endswith("-d.bmp")}
def source_of(path):
    m = re.search(r"\d{9}-\d{9}-\d{3}", os.path.basename(path)); sp = SPLIT_OF.get(m.group(0)) if m else None
    if sp is None: return "external image (not in the Herlev split)"
    cls = os.path.basename(os.path.dirname(DSMAP[m.group(0)])) if m.group(0) in DSMAP else "?"
    return f"Herlev {sp.upper()} image, true class: {cls}" + ("" if sp == "test" else "  [seen during training/validation -> NOT a fair test]")

def fast_infer(path):
    raw = np.array(Image.open(path).convert("RGB")); im, valid = letterbox(raw)
    with torch.no_grad():
        pm = unet(to_tensor(im)[None].to(DEVICE)).argmax(1)[0].cpu().numpy().astype(np.uint8)
    pm[~valid] = 0; x = prep_cls(im)[None].to(DEVICE); cam, att = gradcam_resnet(rn, x), vit_attention(vt, x)
    pr, pv = tta_prob(rn, im), tta_prob(vt, im); pe = (pr + pv) / 2; cyt, nuc = int((pm == 1).sum()), int((pm == 2).sum())
    fmt = lambda p: f"{'Abnormal' if p >= .5 else 'Normal':<8} | conf {100 * max(p, 1 - p):5.1f}% | p(Abn) {p:.3f}"
    src = source_of(path)
    txt = "\n".join(["=== CLASSIFICATION (TTA) ===", f"ResNet-50 : {fmt(pr)}", f"ViT-B/16  : {fmt(pv)}", f"Ensemble  : {fmt(pe)}", "",
                     "=== MORPHOMETRY ===", f"Cytoplasm : {cyt:6d} px", f"Nucleus   : {nuc:6d} px", f"N/C ratio : {nuc / max(cyt, 1):6.3f}", "",
                     "=== SOURCE ===", src, f"File: {os.path.basename(path)}"])
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax[0][0].imshow(im); ax[0][0].set_title(f"Input ({raw.shape[1]}x{raw.shape[0]})", fontsize=10, fontweight="bold")
    ax[0][1].imshow(pm, cmap="viridis", vmin=0, vmax=2, interpolation="nearest"); ax[0][1].set_title("Predicted mask (0 BG, 1 Cyto, 2 Nuc)", fontsize=10, fontweight="bold")
    ax[0][2].imshow(make_overlay(im, pm)); ax[0][2].set_title("Overlay (cyan cyto | pink nucleus)", fontsize=10, fontweight="bold")
    ax[1][0].imshow(heat_overlay(im, cam)); ax[1][0].set_title("ResNet-50 Grad-CAM", fontsize=10, fontweight="bold")
    ax[1][1].imshow(heat_overlay(im, att)); ax[1][1].set_title("ViT attention rollout (qualitative)", fontsize=10, fontweight="bold")
    ax[1][2].text(0.02, 0.5, txt, fontsize=9.5, va="center", ha="left", family="monospace", bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#cccccc"))
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    ax[1][2].axis("off"); plt.tight_layout(pad=1.6); os.makedirs(FD, exist_ok=True)
    out = f"{FD}/fastrun_{os.path.splitext(os.path.basename(path))[0]}.png"; plt.savefig(out, dpi=150, bbox_inches="tight"); plt.show()
    print(txt); print("Saved:", out)
    if nuc == 0: print("WARNING: no nucleus detected - the image may not be a single-cell Pap-smear crop.")

def pick_demo(want_abnormal, tries=15):   # first TEST image of that class that the ensemble classifies correctly
    for nm in SPLIT[SPLIT.split == "test"].id:
        if nm not in DSMAP: continue
        is_ab = not os.path.basename(os.path.dirname(DSMAP[nm])).startswith("normal")
        if is_ab != want_abnormal: continue
        im, _ = letterbox(np.array(Image.open(DSMAP[nm]).convert("RGB"))); p = (tta_prob(rn, im) + tta_prob(vt, im)) / 2
        if (p >= .5) == want_abnormal: return DSMAP[nm]
        tries -= 1
        if tries == 0: break
    return None

if DEMO_FROM_TEST:
    for ab in (False, True):
        p = pick_demo(ab)
        print("\n" + "=" * 60 + f"\nDEMO ({'Abnormal' if ab else 'Normal'}) from the TEST split\n" + "=" * 60)
        fast_infer(p) if p else print("no suitable test image found")
if ASK_UPLOAD:
    print("\nUpload your own image ...")
    up = files.upload()
    if up: fast_infer(list(up)[0])
    else: print("No file uploaded.")






# ===== Cell 32 — RESTORE: rebuild the full session state from Drive (no training, no exports, nothing overwritten) =====
from google.colab import drive
import os, io, re, json, glob, time, contextlib, traceback
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.figure as _mf

if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")

ROOT = "/content/drive/MyDrive"
NB_PATH = None  # optional: paste the full path of the saved notebook here if auto-search fails
RUN = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 15, 16, 17, 18, 19]  # replayed cells (training/export/delivery cells are skipped on purpose)

# --- safety: restore must never create a new split or overwrite saved results ---
assert os.path.exists(f"{ROOT}/Herlev_Project_v2_Clean/results/split.csv"), "split.csv missing -> run the Inventory cell first"

def _find_nb():
    if NB_PATH: return NB_PATH
    for pat in [f"{ROOT}/Colab Notebooks/*Herlev*Pipeline*.ipynb", f"{ROOT}/*Herlev*Pipeline*.ipynb",
                f"{ROOT}/Herlev_Project_v2_Clean/*.ipynb", f"{ROOT}/Colab Notebooks/*Herlev*.ipynb",
                f"{ROOT}/**/Herlev_Cervical_Cancer_Pipeline*.ipynb"]:
        hits = sorted(glob.glob(pat, recursive=True), key=os.path.getmtime, reverse=True)
        if hits: return hits[0]
    raise FileNotFoundError("Saved notebook not found on Drive. Set NB_PATH above (see Inventory section 3).")

def _load_cells(path):
    nb = json.load(open(path, encoding="utf-8")); code, cur = {}, None
    for c in nb["cells"]:
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if c["cell_type"] == "markdown":
            m = re.match(r"\s*#+\s*Cell\s+(\d+)", src); cur = int(m.group(1)) if m else None
        elif c["cell_type"] == "code" and cur is not None and cur not in code:
            code[cur] = src
    return code

def _patch(n, s):
    if n == 9:   # use the cached masks, skip the heavy export of 917 + 917 images
        old = "PRED = predict_masks(unet, X, VALID); np.save(f\"{DIRS['cache']}/pred_masks_v2.npy\", PRED)"
        new = ("_pp = f\"{DIRS['cache']}/pred_masks_v2.npy\"\n"
               "PRED = np.load(_pp) if os.path.exists(_pp) else predict_masks(unet, X, VALID)")
        assert old in s, "Cell 9 differs from the expected version - cannot patch safely"
        s = s.replace(old, new); s = s[:s.index('OUT_L = "/content/seg_outputs_local"')]
    if n == 19:  # keep the function definitions, drop the Grad-CAM gallery at the end
        assert "t1 = time.time(); sel =" in s, "Cell 19 differs from the expected version - cannot patch safely"
        s = s[:s.index("t1 = time.time(); sel =")]
    return s

NB = _find_nb(); CODE = _load_cells(NB)
print("notebook used:", NB, "| code cells found:", sorted(CODE))

def _replay():
    for n in RUN:
        if n not in CODE:
            print(f"  skip Cell {n}: not found in notebook"); continue
        t0 = time.time(); buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(_patch(n, CODE[n]), f"<restore-cell-{n}>", "exec"), globals())
            print(f"  OK    Cell {n:>2}  ({time.time() - t0:5.1f}s)")
        except Exception:
            print(f"  FAIL  Cell {n}  - last printed lines:"); print("\n".join(buf.getvalue().splitlines()[-15:]))
            traceback.print_exc(); return n
    return None

_orig = (pd.DataFrame.to_csv, plt.savefig, _mf.Figure.savefig, plt.show)
pd.DataFrame.to_csv = lambda self, *a, **k: None      # nothing gets overwritten during restore
plt.savefig = lambda *a, **k: None
_mf.Figure.savefig = lambda self, *a, **k: None
plt.show = lambda *a, **k: plt.close("all")
_t_all = time.time()
try:
    _failed = _replay()
finally:
    pd.DataFrame.to_csv, plt.savefig, _mf.Figure.savefig, plt.show = _orig   # saving works normally again

print(f"\nrestore finished in {time.time() - _t_all:.0f}s | failed cell: {_failed}")

# ---------- verification ----------
if _failed is None:
    _need = ["df", "X", "Y", "VALID", "PRED", "unet", "TE", "YTE", "VA", "YVA", "DIRS", "tagof", "cls_metrics", "get_model", "probs",
             "cfg_probs", "boot_ci", "analyse_image", "show_analysis", "run_inference", "idx_of", "to_tensor", "prep_cls", "predict_probs"]
    _miss = [v for v in _need if v not in globals()]
    print("missing variables:", _miss if _miss else "none")
    if not _miss:
        print("df:", df.shape, "| split counts:", df.split.value_counts().to_dict(), "| X:", X.shape, "| PRED:", PRED.shape, "| device:", DEVICE)
        ref = pd.read_csv(f"{DIRS['results']}/cls_test_per_seed.csv")
        r = ref[(ref.model == "resnet50") & (ref.seed == 42)].iloc[0]
        m = cls_metrics(YTE, probs("resnet50", 42))
        print(f"resnet50 s42  recomputed: acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f}")
        print(f"resnet50 s42  saved CSV : acc={r['accuracy']:.4f} f1={r['f1']:.4f} auc={r['auc']:.4f}")
        print("MATCH" if abs(m["f1"] - r["f1"]) < 1e-3 and abs(m["accuracy"] - r["accuracy"]) < 1e-3 else "MISMATCH - send me this output")
        print("\nSession restored. You can now run any new or edited cell directly.")


# #  Cell 33 — Pack figures + results for the report (no segmentation masks)

import os, glob, zipfile
from google.colab import files
BASE = "/content/drive/MyDrive/Herlev_Project_v2_Clean"; out = "/content/report_inputs.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for sub, pats in [("figures", ["*.png"]), ("results", ["*.csv", "*.txt"])]:
        for pat in pats:
            for p in sorted(glob.glob(f"{BASE}/{sub}/{pat}")): z.write(p, f"{sub}/{os.path.basename(p)}")
    for f in ["README.md", "requirements.txt"]:
        if os.path.exists(f"{BASE}/{f}"): z.write(f"{BASE}/{f}", f)
print(f"report_inputs.zip: {os.path.getsize(out) / 1e6:.1f} MB | files: {len(zipfile.ZipFile(out).namelist())}")
files.download(out)


ت

