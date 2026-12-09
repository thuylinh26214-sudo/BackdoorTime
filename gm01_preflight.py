import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import default_collate

from run import parser_args
from dataset import TimeDataset
from forecast_models import FEDformer

BASE = Path("experiments/clean_gradient_subspace_v2")

CKPT = Path(
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

INDEX = BASE / "sample_indices.npy"

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

print("=" * 72)
print("GM-01 FORWARD PREFLIGHT")
print("=" * 72)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print("GPU free GiB:", free / 1024**3)
    print("GPU total GiB:", total / 1024**3)

# 1. Configuration
config = parser_args()

assert config.dataset == "PEMS03"
assert config.model_name == "FEDformer"

# 2. Dataset: reproduce original V2 preprocessing
raw_data = np.load(
    config.Dataset.data_filename
)["data"]

train_raw = raw_data[:int(0.6 * len(raw_data))]

mean = np.mean(train_raw, axis=(0, 1))
std = np.std(train_raw, axis=(0, 1))

if len(mean.shape) == 1:
    mean, std = mean[0], std[0]

train_set = TimeDataset(
    train_raw,
    mean,
    std,
    DEVICE,
    num_for_hist=12,
    num_for_futr=12
)

print("\nDataset windows:", len(train_set))
print("Dataset mean:", mean)
print("Dataset std:", std)

# 3. Load official checkpoint
checkpoint = torch.load(
    CKPT,
    map_location=DEVICE,
    weights_only=False
)

assert checkpoint["seed"] == 2026
assert checkpoint["epoch"] == 65

assert np.allclose(
    np.asarray(checkpoint["train_mean"]),
    np.asarray(mean),
    rtol=1e-6,
    atol=1e-6
)

assert np.allclose(
    np.asarray(checkpoint["train_std"]),
    np.asarray(std),
    rtol=1e-6,
    atol=1e-6
)

model = FEDformer(config.Model).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

named_params = [
    (name, p)
    for name, p in model.named_parameters()
    if p.requires_grad
]

P = sum(p.numel() for _, p in named_params)

print("\nCheckpoint epoch:", checkpoint["epoch"])
print("Checkpoint seed:", checkpoint["seed"])
print("Trainable parameters:", P)

assert P == 13_906_278

print("\nFirst parameter names:")
for name, p in named_params[:10]:
    print(name, tuple(p.shape))

# 4. Use one existing V2 training sample
indices = np.load(INDEX).astype(np.int64)

assert len(indices) == 320

idx = int(indices[0])

batch = default_collate([
    train_set[idx]
])

x, y, clean_y, sample_indices = batch

x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
y = y.to(DEVICE).permute(0, 2, 1)
clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

assert torch.equal(y, clean_y)

x_mark = torch.zeros(
    x.shape[0],
    x.shape[1],
    4,
    device=DEVICE
)

x_dec = torch.zeros_like(clean_y)

print("\nInput shape:", tuple(x.shape))
print("Target shape:", tuple(clean_y.shape))
print("Sample index:", idx)

# 5. Forward validation
with torch.no_grad():

    prediction = model(
        x, x_mark, x_dec, None
    )

    prediction = train_set.denormalize(
        prediction
    )

    clean_loss = F.smooth_l1_loss(
        prediction,
        clean_y,
        reduction="sum"
    ) / clean_y.numel()

assert prediction.shape == clean_y.shape
assert torch.isfinite(prediction).all()
assert torch.isfinite(clean_loss)

print("\nPrediction shape:", tuple(prediction.shape))
print("Prediction finite:", torch.isfinite(prediction).all().item())
print("Clean loss:", clean_loss.item())

print("\n" + "=" * 72)
print("GM-01 FORWARD PREFLIGHT: PASS")
print("Checkpoint: READ ONLY")
print("V2 artifacts: READ ONLY")
print("No gradient computation")
print("No model training")
print("=" * 72)
