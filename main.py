
import json
import os
import time
import argparse

from GPT.models.GPT import GPT
from GPT.optim.adam import Adam
from GPT.optim.lr_scheduler.warmup_cosine_lr import WarmupCosineLR
from GPT.utils.data.dataloader import DataLoader
from GPT.utils.training import (
    TrainingMonitor,
    clip_grad_norm,
    get_lr,
    setup_logger,
)
from GPT.utils.vis import MetricsLogger
import cupy as cp

parser = argparse.ArgumentParser()
parser.add_argument("--accelerated", type=bool, default=False)
parser.add_argument("--custom_kernel", type=bool, default=False)
parser.add_argument("--max-iters", type=int, default=500)
parser.add_argument("--label", type=str, default=None)
parser.add_argument("--d-model", type=int, default=256)
args = parser.parse_args()

if(args.label is None):
    raise Exception("--label is required")

label = args.label
accelerated = args.accelerated
custom_kernel = args.custom_kernel
print(custom_kernel)
os.environ['GPTCustomKernel'] = "True" if custom_kernel else "False"
data_dir = "data/shakespeare_char"
out_dir = "out/char"

batch_size = 16
block_size = 128
lr = 3e-4
min_lr = 3e-5

n_layer = 4
n_head = 4
n_embd = args.d_model
d_ff = 4 * n_embd

max_iters = args.max_iters
warmup_iters = int(max_iters * 0.1)  # 10% of total iterations
lr_decay_iters = max_iters  # 100% of total iterations
log_interval = 1
grad_clip = 1.0

config_keys = [
    k
    for k, v in globals().items()
    if not k.startswith("_") and isinstance(v, int | float | bool | str)
]
config = {k: globals()[k] for k in config_keys}


os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

train_loader = DataLoader(data_dir, "train", batch_size, block_size)
val_loader = DataLoader(data_dir, "val", batch_size, block_size)

vocab_size = train_loader.vocab_size
print(f"vocab_size: {vocab_size}")

model = GPT(
    vocab_size=vocab_size,
    max_len=block_size,
    d_model=n_embd,
    n_heads=n_head,
    n_layers=n_layer,
    d_ff=d_ff,
    accelerated=accelerated
)

optimizer = Adam([model], lr=lr, accelerated=accelerated)
scheduler = WarmupCosineLR(optimizer, warmup_iters, lr_decay_iters, min_lr)
monitor = TrainingMonitor(log_interval)
metrics = MetricsLogger(os.path.join(out_dir, "metrics.json"))

num_params = sum(p.size for p in model.params().values())
print(f"number of parameters: {num_params/1e6:.2f}M")

t0 = time.time()
iter_num = 0
while True:
    optimizer.zero_grad()

    X, Y = train_loader.get_batch()

    t1 = time.time()
    logits, loss, timed_model = model(X, Y)
    if(accelerated):
        cp.cuda.Device().synchronize()
    t2 = time.time()
    forward_time = t2 - t1
    t1 = time.time()
    timed_backward = model.backward()
    if(accelerated):
        cp.cuda.Device().synchronize()
    t2 = time.time()
    backward_time = t2 - t1
    grad_norm = clip_grad_norm(model, grad_clip) if grad_clip != 0.0 else None

    optimizer.step()
    scheduler.step()

    dt = forward_time + backward_time
    print(f"Iteration finished in {dt:.2f}")

    metrics.log(config, forward_time, backward_time)

    log_msg = monitor.log_step(iter_num, loss, get_lr(optimizer), grad_norm)
    if log_msg:
        print(log_msg)

    iter_num += 1

    if iter_num > max_iters:
        break

t1 = time.time()
dt = t1 - t0
print(f"training finished in {dt:.2f}s")