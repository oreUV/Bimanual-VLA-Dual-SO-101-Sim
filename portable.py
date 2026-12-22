"""NumPy inference for the bundled CPU-only Windows build without OpenVINO."""

import math

import numpy as np


def decoder(folder):
    with np.load(folder / "decoder.npz") as z:
        w = {k: z[k].astype("f") for k in z.files}

    def linear(x, name):
        return x @ w[name + ".weight"].T + w[name + ".bias"]

    def evaluate(inputs):
        x = inputs[0]
        h = (
            linear(x[:, :21], "obs")
            + w["phase.weight"][np.rint(x[:, 21] * 60).astype(int)]
        )
        context = np.stack((h, np.broadcast_to(w["latent.bias"], h.shape)), 1)
        queries = h[:, None] + w["position"]
        a = (
            linear(queries, "decoder.q")
            @ linear(context, "decoder.k").transpose(0, 2, 1)
            / np.sqrt(32.0)
        )
        a = np.exp(a - a.max(-1, keepdims=True))
        h = queries + (a / a.sum(-1, keepdims=True)) @ linear(context, "decoder.v")
        h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)
        h = h * w["decoder.norm.weight"] + w["decoder.norm.bias"]
        z = linear(h, "decoder.ff.0")
        z = 0.5 * z * (1 + np.vectorize(math.erf)(z / np.sqrt(2)))
        h = h + linear(z, "decoder.ff.2")
        return [linear(h, "readout") * 0.1 + linear(h, "gain") * x[:, None, 19:21]]

    return evaluate
