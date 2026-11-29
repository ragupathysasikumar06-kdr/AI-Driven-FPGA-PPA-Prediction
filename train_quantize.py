import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets

torch.manual_seed(0)
os.makedirs("hex", exist_ok=True)

# ---------- 1. Load MNIST ----------
tr = datasets.MNIST("data", train=True, download=True)
te = datasets.MNIST("data", train=False, download=True)
Xtr = tr.data.float().div(255).view(-1, 784)
ytr = tr.targets
Xte_u8 = te.data.view(-1, 784).numpy().astype(np.int64)   # raw pixels 0..255
yte = te.targets.numpy()
Xte = torch.tensor(Xte_u8).float().div(255)

# ---------- 2. Train a small float network: 784 -> 32 -> 10 ----------
model = nn.Sequential(nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(20):
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]
        opt.zero_grad()
        loss_fn(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    with torch.no_grad():
        acc = (model(Xte).argmax(1).numpy() == yte).mean()
    print(f"epoch {epoch + 1}: float accuracy = {acc * 100:.2f}%")
float_acc = acc

# ---------- 3. Quantize to INT8 ----------
W1 = model[0].weight.detach().numpy(); b1 = model[0].bias.detach().numpy()
W2 = model[2].weight.detach().numpy(); b2 = model[2].bias.detach().numpy()

def q8(W):
    s = np.abs(W).max() / 127.0          # scale: float value of one integer step
    return np.round(W / s).astype(np.int64), s

W1q, sw1 = q8(W1)
W2q, sw2 = q8(W2)
sx = 1 / 127.0                           # input scale (pixel 255 -> 127)

def quant_input(u8):
    return np.round(u8 / 255.0 * 127).astype(np.int64)

b1q = np.round(b1 / (sx * sw1)).astype(np.int64)   # bias scale = sx * sw1

# choose a power-of-two shift so layer-1 outputs fit in INT8 (hardware-friendly)
cal = quant_input(tr.data.view(-1, 784).numpy()[:2000].astype(np.int64))
acc1 = np.maximum(cal @ W1q.T + b1q, 0)
peak = np.percentile(acc1, 99.9)
shift = max(0, int(np.ceil(np.log2(peak / 127.0))))

sh = sx * sw1 * (2 ** shift)             # scale of hidden activations
b2q = np.round(b2 / (sh * sw2)).astype(np.int64)

# ---------- 4. Integer "golden model" (what the hardware must match) ----------
def golden(u8_batch):
    x = quant_input(u8_batch)
    a1 = x @ W1q.T + b1q                          # INT32 accumulate
    h = np.clip(np.maximum(a1, 0) >> shift, 0, 127)   # ReLU + shift + clip to INT8
    a2 = h @ W2q.T + b2q                          # INT32 accumulate
    return a1, a2, a2.argmax(1)

a1_all, a2_all, pred = golden(Xte_u8)
print(f"\nINT8 golden-model accuracy = {(pred == yte).mean() * 100:.2f}%"
      f"  (float was {float_acc * 100:.2f}%)")
print(f"shift = {shift}")
print(f"max |layer1 acc| = {np.abs(a1_all).max()}  -> needs {int(np.ceil(np.log2(np.abs(a1_all).max()))) + 1} bits")
print(f"max |layer2 acc| = {np.abs(a2_all).max()}  -> needs {int(np.ceil(np.log2(np.abs(a2_all).max()))) + 1} bits")

# ---------- 5. Export .hex files for Verilog ($readmemh) ----------
def write_hex(name, arr, digits):
    mask = (1 << (4 * digits)) - 1
    with open(f"hex/{name}", "w") as f:
        for v in np.asarray(arr).flatten():
            f.write(f"{int(v) & mask:0{digits}x}\n")

write_hex("w1.hex", W1q, 2)     # 32 x 784 INT8, neuron-major
write_hex("b1.hex", b1q, 8)     # 32 x INT32
write_hex("w2.hex", W2q, 2)     # 10 x 32 INT8
write_hex("b2.hex", b2q, 8)     # 10 x INT32

N = 100                          # test vectors for the Verilog testbench
write_hex("test_images.hex", quant_input(Xte_u8[:N]), 2)   # N x 784
write_hex("expected_logits.hex", a2_all[:N], 8)             # N x 10 (bit-exact check)
write_hex("expected_pred.hex", pred[:N], 1)                 # N predicted digits
write_hex("labels.hex", yte[:N], 1)
with open("hex/shift.txt", "w") as f:
    f.write(str(shift))
print("\nWrote files to the 'hex' folder.")