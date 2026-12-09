import random
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import default_collate
from run import parser_args
from dataset import TimeDataset
from forecast_models import FEDformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 2026
BATCH_SIZE = 4
NUM_BATCHES = 20
ALPHA = 1.2
MIN_INDEX_DISTANCE = 24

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


# ============================================================
# 2. LOAD DATA AND CONFIGURATION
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
    train_raw, mean, std, DEVICE,
    num_for_hist=12,
    num_for_futr=12
)


# ============================================================
# 3. LOAD CLEAN BASELINE CHECKPOINT
# ============================================================

model = FEDformer(config.Model).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

assert checkpoint["seed"] == SEED

named_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

params = [param for _, param in named_params]


# ============================================================
# 4. SELECT NON-OVERLAPPING RANDOM WINDOWS
# ============================================================

def sample_spaced_indices(
    population_size,
    count,
    min_distance,
    seed
):
    rng = random.Random(seed)
    selected = []

    candidates = list(range(population_size))
    rng.shuffle(candidates)

    for idx in candidates:
        if all(
            abs(idx - chosen) >= min_distance
            for chosen in selected
        ):
            selected.append(idx)

        if len(selected) == count:
            return selected

    raise RuntimeError(
        f"Could not select {count} spaced indices"
    )


indices = sample_spaced_indices(
    population_size=len(train_set),
    count=BATCH_SIZE * NUM_BATCHES,
    min_distance=MIN_INDEX_DISTANCE,
    seed=SEED
)

print("===== EXPERIMENT CONFIGURATION =====")
print("Device:", DEVICE)
print("Dataset: PEMS03")
print("Model: FEDformer")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Batch size:", BATCH_SIZE)
print("Number of batches:", NUM_BATCHES)
print("Total windows:", len(indices))
print("Minimum index distance:", MIN_INDEX_DISTANCE)
print("Alpha:", ALPHA)


# ============================================================
# 5. GRADIENT COLLECTION
# ============================================================

def prepare_batch(samples):
    batch = default_collate(samples)

    x, y, clean_y, sample_indices = batch

    x = x.squeeze(2).to(DEVICE).permute(0, 2, 1)
    y = y.to(DEVICE).permute(0, 2, 1)
    clean_y = clean_y.to(DEVICE).permute(0, 2, 1)

    assert torch.equal(y, clean_y)

    x_mark = torch.zeros(
        x.shape[0], x.shape[1], 4,
        device=DEVICE
    )

    x_dec = torch.zeros_like(y)

    return x, y, x_mark, x_dec, sample_indices


def collect_gradients(target, x, x_mark, x_dec):
    outputs = model(x, x_mark, x_dec, None)
    outputs = train_set.denormalize(outputs)

    loss = F.smooth_l1_loss(
        outputs,
        target,
        reduction="sum"
    ) / target.numel()

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")

    gradients = torch.autograd.grad(
        loss,
        params,
        allow_unused=True,
        create_graph=False
    )

    flat_parts = []
    grouped_parts = {}

    for (name, param), grad in zip(named_params, gradients):
        if grad is None:
            grad_cpu = torch.zeros_like(
                param, device="cpu"
            )
        else:
            grad_cpu = grad.detach().cpu()

        flat_parts.append(grad_cpu.reshape(-1))

        group_name = name.split(".")[0]
        grouped_parts.setdefault(group_name, []).append(
            grad_cpu.reshape(-1)
        )

    flat = torch.cat(flat_parts)

    grouped = {
        name: torch.cat(parts)
        for name, parts in grouped_parts.items()
    }

    return loss.item(), flat, grouped


# ============================================================
# 6. RUN MULTI-BATCH DIAGNOSTIC
# ============================================================

results = []
module_results = {}

for batch_id in range(NUM_BATCHES):

    start = batch_id * BATCH_SIZE
    batch_indices = indices[start:start + BATCH_SIZE]

    samples = [
        train_set[idx]
        for idx in batch_indices
    ]

    x, y, x_mark, x_dec, actual_indices = prepare_batch(
        samples
    )

    # Functional target preserves each sample-variable mean.
    mu = y.mean(dim=1, keepdim=True)
    target_y = mu + ALPHA * (y - mu)

    assert torch.allclose(
        target_y.mean(dim=1),
        y.mean(dim=1),
        atol=1e-5,
        rtol=1e-5
    )

    clean_loss, clean_grad, clean_groups = collect_gradients(
        y, x, x_mark, x_dec
    )

    target_loss, target_grad, target_groups = collect_gradients(
        target_y, x, x_mark, x_dec
    )

    cosine = F.cosine_similarity(
        clean_grad.unsqueeze(0),
        target_grad.unsqueeze(0)
    ).item()

    clean_norm = clean_grad.norm().item()
    target_norm = target_grad.norm().item()

    ratio = target_norm / (clean_norm + 1e-12)

    if not torch.isfinite(clean_grad).all():
        raise RuntimeError("Invalid clean gradient")

    if not torch.isfinite(target_grad).all():
        raise RuntimeError("Invalid target gradient")

    results.append({
        "batch": batch_id + 1,
        "clean_loss": clean_loss,
        "target_loss": target_loss,
        "clean_norm": clean_norm,
        "target_norm": target_norm,
        "norm_ratio": ratio,
        "cosine": cosine
    })

    for name in clean_groups:
        gc = clean_groups[name]
        gt = target_groups[name]

        module_cos = F.cosine_similarity(
            gc.unsqueeze(0),
            gt.unsqueeze(0)
        ).item()

        module_results.setdefault(name, []).append(module_cos)

    print(
        f"Batch {batch_id + 1:02d}/{NUM_BATCHES} | "
        f"indices={batch_indices} | "
        f"clean_loss={clean_loss:.5f} | "
        f"target_loss={target_loss:.5f} | "
        f"norm_ratio={ratio:.5f} | "
        f"cosine={cosine:.5f}"
    )


# ============================================================
# 7. AGGREGATE STATISTICS
# ============================================================

def report_stats(name, values):
    values = np.asarray(values, dtype=np.float64)

    print(
        f"{name:20s} | "
        f"mean={values.mean():.6f} | "
        f"median={np.median(values):.6f} | "
        f"std={values.std(ddof=1):.6f} | "
        f"min={values.min():.6f} | "
        f"max={values.max():.6f}"
    )


print("\n===== GLOBAL GRADIENT STATISTICS =====")

for key in [
    "clean_loss",
    "target_loss",
    "clean_norm",
    "target_norm",
    "norm_ratio",
    "cosine"
]:
    report_stats(
        key,
        [item[key] for item in results]
    )


print("\n===== MODULE COSINE STATISTICS =====")

for name in sorted(module_results):
    report_stats(name, module_results[name])


# ============================================================
# 8. SAFETY CHECKS
# ============================================================

assert all(param.grad is None for param in params)

print("\n===== SAFETY CHECKS =====")
print("PASS: All gradients finite.")
print("PASS: Model parameters were not updated.")
print("PASS: Parameter .grad fields remain empty.")
print("PASS: No optimizer.step() was called.")
print("PASS: No checkpoint was saved or overwritten.")

print("\n===== MULTI-BATCH DIAGNOSTIC COMPLETED =====")
