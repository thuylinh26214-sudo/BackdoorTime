import json
import torch
from pathlib import Path

from gm02_functional_targets import ScaleTargetOperator


SEED = 20261208

BATCH = 2
HORIZON = 12
VARIABLES = 358

TARGETS = [0, 17, 100, 357]

OUT = Path(
    "experiments/paper_a_gm02a_functional_target_v1"
)

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUT}"
    )

torch.manual_seed(SEED)

device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

y = torch.randn(
    BATCH,
    HORIZON,
    VARIABLES,
    device=device,
    requires_grad=True,
)

y_before = y.detach().clone()

operator = ScaleTargetOperator(
    num_variables=VARIABLES,
    target_indices=TARGETS,
    initial_scale=1.3,
).to(device)

# Forward test
output = operator(y)

assert output.shape == y.shape
assert torch.isfinite(output).all()

# Verify target variables
torch.testing.assert_close(
    output[..., TARGETS],
    1.3 * y.detach()[..., TARGETS],
    rtol=1e-5,
    atol=1e-6,
)

# Verify non-target variables remain unchanged
non_target_mask = ~operator.target_mask

torch.testing.assert_close(
    output[..., non_target_mask],
    y.detach()[..., non_target_mask],
)

# Verify no in-place modification
assert torch.equal(y.detach(), y_before)

# Verify gradients with respect to y and psi
loss = output.square().mean()

grad_y, grad_psi = torch.autograd.grad(
    loss,
    (y, operator.log_scale),
)

assert torch.isfinite(grad_y).all()
assert torch.isfinite(grad_psi).all()

assert grad_y.norm().item() > 0
assert grad_psi.norm().item() > 0

report = {
    "experiment": "GM02A",
    "status": "PASS",
    "operator": "ScaleTargetOperator",
    "device": str(device),
    "input_shape": list(y.shape),
    "output_shape": list(output.shape),
    "target_indices": TARGETS,
    "initial_scale": float(operator.scale.detach()),
    "target_values_correct": True,
    "non_target_values_unchanged": True,
    "input_unchanged": True,
    "gradient_y_finite": True,
    "gradient_psi_finite": True,
    "gradient_y_norm": float(grad_y.norm()),
    "gradient_psi_norm": float(grad_psi.norm()),
    "optimizer_step": False,
    "victim_training": False,
}

OUT.mkdir(parents=True)

with open(OUT / "report.json", "w") as f:
    json.dump(report, f, indent=2)

print("=" * 72)
print("GM-02A FUNCTIONAL TARGET VALIDATION")
print("=" * 72)

print(json.dumps(report, indent=2))

print("\nOUTPUT:", OUT)
print("GM-02A: PASS")
