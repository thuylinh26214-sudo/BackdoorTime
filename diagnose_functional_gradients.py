import random
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from run import parser_args
from dataset import TimeDataset
from forecast_models import FEDformer


# ============================================================
# 1. REPRODUCIBILITY AND CONFIGURATION
# ============================================================

SEED = 2026
BATCH_SIZE = 4
ALPHA = 1.2

CHECKPOINT_PATH = (
    "experiments/clean_baseline/"
    "PEMS03_FEDformer_seed2026/best_model.pth"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

print("===== CONFIGURATION =====")
print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Functional scale alpha:", ALPHA)


# ============================================================
# 2. LOAD THE EXACT BASELINE CONFIGURATION
# ============================================================

config = parser_args()

assert config.dataset == "PEMS03"
assert config.model_name == "FEDformer"

raw_data = np.load(config.Dataset.data_filename)["data"]

n = raw_data.shape[0]
train_end = int(0.6 * n)

train_raw = raw_data[:train_end]

mean = np.mean(train_raw, axis=(0, 1))
std = np.std(train_raw, axis=(0, 1))

if len(mean.shape) == 1:
    mean = mean[0]
    std = std[0]

train_set = TimeDataset(
    train_raw,
    mean,
    std,
    DEVICE,
    num_for_hist=12,
    num_for_futr=12
)

loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=False,
    num_workers=0
)

print("\n===== DATA =====")
print("Train shape:", train_raw.shape)
print("Train mean:", mean)
print("Train std:", std)
print("Dataset length:", len(train_set))


# ============================================================
# 3. LOAD THE TRAINED CLEAN BASELINE
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

# This is the locally generated checkpoint from our own baseline.
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\n===== CHECKPOINT =====")
print("Path:", CHECKPOINT_PATH)
print("Best epoch:", checkpoint["epoch"])
print("Best validation RMSE:", checkpoint["best_val_rmse"])
print("Model parameters:", sum(p.numel() for p in model.parameters()))

assert checkpoint["seed"] == SEED


# ============================================================
# 4. PREPARE ONE IDENTICAL CLEAN BATCH
# ============================================================

batch = next(iter(loader))

x, y, clean_y, indices = batch

# x: [B, N, 1, 12] -> [B, 12, N]
x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)

# y: [B, N, 12] -> [B, 12, N]
y = y.to(DEVICE).permute(0, 2, 1)

clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

assert torch.equal(y, clean_y)

x_mark = torch.zeros(
    x.shape[0], x.shape[1], 4,
    device=DEVICE
)

x_dec = torch.zeros_like(y)

print("\n===== BATCH =====")
print("Indices:", indices.tolist())
print("Input shape:", tuple(x.shape))
print("Target shape:", tuple(y.shape))
print("Input normalized: True")
print("Target raw scale: True")


# ============================================================
# 5. DEFINE THE FUNCTIONAL TARGET
# ============================================================

# Scale future deviations around each sample-variable mean.
# y shape: [B, H, N]
# mu shape: [B, 1, N]
# T(y) = mu + alpha * (y - mu)

mu = y.mean(dim=1, keepdim=True)

target_y = mu + ALPHA * (y - mu)

# Verify that the transformation preserves each
# sample-variable mean.
assert torch.allclose(
    target_y.mean(dim=1),
    y.mean(dim=1),
    atol=1e-5,
    rtol=1e-5
)

print("\n===== FUNCTIONAL TARGET =====")
print("Operator: scale future")
print("Alpha:", ALPHA)
print("Clean target mean:", y.mean().item())
print("Functional target mean:", target_y.mean().item())
print("Clean target std:", y.std().item())
print("Functional target std:", target_y.std().item())


# ============================================================
# 6. COLLECT GRADIENTS WITHOUT UPDATING PARAMETERS
# ============================================================

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]


def calculate_loss(target):
    outputs = model(x, x_mark, x_dec, None)

    outputs = train_set.denormalize(outputs)

    assert outputs.shape == target.shape

    loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    )

    loss = loss / target.numel()

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")

    return loss


def collect_gradients(loss):
    gradients = torch.autograd.grad(
        loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    flat_parts = []
    group_parts = {}

    for (name, param), grad in zip(named_params, gradients):

        if grad is None:
            grad_cpu = torch.zeros_like(
                param,
                device="cpu"
            )
        else:
            grad_cpu = grad.detach().cpu()

        flat_parts.append(grad_cpu.reshape(-1))

        group_name = name.split(".")[0]

        group_parts.setdefault(group_name, []).append(
            grad_cpu.reshape(-1)
        )

    flat_gradient = torch.cat(flat_parts)

    grouped_gradients = {
        name: torch.cat(parts)
        for name, parts in group_parts.items()
    }

    return flat_gradient, grouped_gradients


print("\n===== 7. CLEAN GRADIENT =====")

clean_loss = calculate_loss(y)

clean_gradient, clean_groups = collect_gradients(
    clean_loss
)

print("Clean loss:", clean_loss.item())
print("Clean gradient norm:", clean_gradient.norm().item())


print("\n===== 8. FUNCTIONAL TARGET GRADIENT =====")

target_loss = calculate_loss(target_y)

target_gradient, target_groups = collect_gradients(
    target_loss
)

print("Functional loss:", target_loss.item())
print("Functional gradient norm:", target_gradient.norm().item())


# ============================================================
# 9. GLOBAL GRADIENT COMPARISON
# ============================================================

cosine = F.cosine_similarity(
    clean_gradient.unsqueeze(0),
    target_gradient.unsqueeze(0)
).item()

clean_norm = clean_gradient.norm().item()
target_norm = target_gradient.norm().item()

print("\n===== GLOBAL GRADIENT COMPARISON =====")
print("Clean gradient norm:", clean_norm)
print("Target gradient norm:", target_norm)
print("Gradient norm ratio:", target_norm / (clean_norm + 1e-12))
print("Cosine similarity:", cosine)


# ============================================================
# 10. MODULE-LEVEL GRADIENT COMPARISON
# ============================================================

print("\n===== MODULE-LEVEL COMPARISON =====")

for name in sorted(clean_groups.keys()):

    g_clean = clean_groups[name]
    g_target = target_groups[name]

    module_cosine = F.cosine_similarity(
        g_clean.unsqueeze(0),
        g_target.unsqueeze(0)
    ).item()

    print(
        f"{name:20s} | "
        f"clean_norm={g_clean.norm().item():.6e} | "
        f"target_norm={g_target.norm().item():.6e} | "
        f"cosine={module_cosine:.6f}"
    )


# ============================================================
# 11. SAFETY CHECKS
# ============================================================

assert torch.isfinite(clean_gradient).all()
assert torch.isfinite(target_gradient).all()

print("\n===== SAFETY CHECKS =====")
print("PASS: All gradients are finite.")
print("PASS: No optimizer.step() was called.")
print("PASS: No model parameters were updated.")
print("PASS: No checkpoint was saved or overwritten.")

print("\n===== DIAGNOSTIC COMPLETED =====")
