"""Train a small conditional action-chunk transformer on automatic demonstrations.

The shared 19-axis trajectory is the empirical mean at each phase. A CVAE
predicts the two variable base-axis residuals in 12-frame chunks.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from torch import nn

from perception import ORIGIN, RANGE

K = 12
D = 32
torch.set_num_threads(2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.v = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, D))

    def forward(self, q, context):
        weights = (self.q(q) @ self.k(context).transpose(1, 2) / D**0.5).softmax(-1)
        h = self.norm(q + weights @ self.v(context))
        return h + self.ff(h)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = nn.Linear(21, D)
        self.phase = nn.Embedding(60, D)
        self.gain = nn.Linear(D, 2)
        self.intent = nn.Linear(2, D)
        self.encoder = Attention()
        self.to_stats = nn.Linear(D, 8)
        self.latent = nn.Linear(4, D)
        self.position = nn.Parameter(torch.randn(1, K, D) * 0.1)
        self.decoder = Attention()
        self.readout = nn.Linear(D, 2)

    def decode(self, x, z):
        state = (
            self.obs(x[:, :21]) + self.phase(torch.round(x[:, 21] * 60).long())
        ).unsqueeze(1)
        context = torch.cat([state, self.latent(z).unsqueeze(1)], 1)
        h = self.decoder(state + self.position, context)
        return self.readout(h) * 0.1 + self.gain(h) * x[:, None, 19:21]

    def forward(self, x):
        return self.decode(x, x[:, :4] * 0.0)

    def loss(self, x, y):
        h = self.encoder(
            (
                self.obs(x[:, :21]) + self.phase(torch.round(x[:, 21] * 60).long())
            ).unsqueeze(1),
            self.intent(y) + self.position,
        )
        mu, logv = self.to_stats(h[:, 0]).chunk(2, -1)
        z = mu + torch.randn_like(mu) * torch.exp(logv * 0.5)
        kl = (mu.square() + logv.exp() - 1 - logv).mean() * 0.5
        return (self.decode(x, z) - y).abs().mean() + 0.01 * kl


def samples(paths):
    obs, actions = [], []
    for path in paths:
        with np.load(path) as z:
            if not z["success"]:
                continue
            a = z["action"]
            xy = (z["detected"] - ORIGIN) / RANGE
            obs.append(
                np.column_stack(
                    [
                        z["state"][::K],
                        np.tile(xy, (len(a) // K, 1)),
                        np.arange(0, len(a), K) / 720,
                    ]
                )
            )
            actions.append(a)
    return np.array(obs, dtype="f"), np.array(actions, dtype="f")


def main(folder, out):
    torch.manual_seed(42)
    out.mkdir(exist_ok=True, parents=True)
    train, actions = samples([folder / f"{i:05}.npz" for i in range(80)])
    test, expected = samples([folder / f"{i:05}.npz" for i in range(80, 100)])
    mean = actions.mean(0)
    np.save(out / "mean.npy", mean)
    x = torch.from_numpy(train.reshape(-1, 22))
    y = torch.from_numpy(((actions - mean)[:, :, 16:18] / 0.04).reshape(-1, K, 2))
    policy = Policy()
    opt = torch.optim.AdamW(policy.parameters(), lr=0.003)
    for epoch in range(80):
        if epoch in (45, 65):
            opt.param_groups[0]["lr"] *= 0.25
        for batch in torch.randperm(len(x)).split(256):
            loss = policy.loss(x[batch], y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    policy.eval()
    np.savez_compressed(
        out / "decoder.npz",
        **{
            k: v.numpy().astype("f2")
            for k, v in policy.state_dict().items()
            if not k.startswith(("encoder", "intent", "to_stats"))
        },
    )
    torch.save(policy.state_dict(), out / "weights.pt")
    model = ov.convert_model(torch.export.export(policy, (x[:1],)))
    ov.save_model(model, out / "fp32.xml", compress_to_fp16=False)
    ov.save_model(model, out / "fp16.xml", compress_to_fp16=True)
    import nncf

    dataset = nncf.Dataset([a[None].numpy() for a in x[::16]])
    quant = nncf.quantize(model, dataset, subset_size=256)
    ov.save_model(quant, out / "int8.xml", compress_to_fp16=False)
    core = ov.Core()
    report = {
        "train": len(train),
        "test": len(test),
        "devices": core.available_devices,
        "models": {},
    }
    for name in ("fp32", "fp16", "int8"):
        compiled = core.compile_model(
            out / f"{name}.xml",
            "CPU",
            {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2},
        )
        predictions = []
        timings = []
        for row in test.reshape(-1, 22):
            t = time.perf_counter_ns()
            predictions.append(compiled([row[None]])[0].copy())
            timings.append((time.perf_counter_ns() - t) / 1e6)
        estimate = np.array(predictions).reshape(-1, 720, 2) * 0.04 + mean[:, 16:18]
        report["models"][name] = {
            "cpu_median_ms": float(np.median(timings[20:])),
            "size_bytes": (out / f"{name}.bin").stat().st_size,
            "heldout_base_mae_mm": float(
                np.abs(estimate - expected[:, :, 16:18]).mean() * 1000
            ),
        }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("runs/auto"))
    p.add_argument("--out", type=Path, default=Path("runs/act"))
    args = p.parse_args()
    main(args.data, args.out)
