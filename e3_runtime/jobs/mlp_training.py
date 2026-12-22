"""Workload 2: a small MLP trained on synthetic Gaussian clusters (nothing to download).

A reserve tensor makes the job really occupy its declared GPU memory. Trains until the deadline, then prints
"RESULT {json}" with steps, final_loss and accuracy. Needs PyTorch; with --device cpu it falls back to NumPy.
"""
import argparse
import json
import sys
import time


def numpy_train(deadline):
    """Development fallback: a 2-layer net with hand-written gradients. Returns (steps, loss, accuracy)."""
    import numpy as np
    rng = np.random.default_rng(0)
    # 10 cluster centres in 32 dimensions; each sample is its centre plus noise
    centers = rng.normal(0, 3, (10, 32))
    y = rng.integers(0, 10, 4000)
    X = centers[y] + rng.normal(0, 1, (4000, 32))
    W1 = rng.normal(0, 0.1, (32, 64))
    b1 = np.zeros(64)
    W2 = rng.normal(0, 0.1, (64, 10))
    b2 = np.zeros(10)
    steps, loss = 0, 0.0
    while time.time() < deadline:
        idx = rng.integers(0, 4000, 256)
        xb, yb = X[idx], y[idx]
        h = np.maximum(0, xb @ W1 + b1)
        z = h @ W2 + b2
        z -= z.max(1, keepdims=True)  # subtract the max so exp() cannot overflow
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        loss = float(-np.log(p[np.arange(256), yb] + 1e-9).mean())
        # gradient of the loss w.r.t. the scores is (p - one_hot(y)) / batch size; the rest is the chain rule
        g = p
        g[np.arange(256), yb] -= 1
        g /= 256
        gW2 = h.T @ g
        gb2 = g.sum(0)
        gh = (g @ W2.T) * (h > 0)
        gW1 = xb.T @ gh
        gb1 = gh.sum(0)
        # plain gradient descent, learning rate 0.1 (in place, so W1.. are updated)
        for param, grad in ((W1, gW1), (b1, gb1), (W2, gW2), (b2, gb2)):
            param[:] -= 0.1 * grad
        steps += 1
    pred = (np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(1)
    return steps, loss, float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-gb", type=float, required=True)
    ap.add_argument("--deadline-epoch", type=float, required=True)
    ap.add_argument("--overhead-gb", type=float, default=0.4)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = ap.parse_args()

    try:
        import torch
    except ImportError:
        torch = None

    if torch is None:
        steps, loss, acc = numpy_train(a.deadline_epoch)
        print("train on cpu (NumPy fallback, development only)", flush=True)
    else:
        dev = "cuda" if a.device == "cuda" else "cpu"
        if dev == "cuda" and not torch.cuda.is_available():
            print("ERROR: CUDA is not available to PyTorch", flush=True)
            sys.exit(3)
        try:
            torch.manual_seed(0)
            # n samples, d features, k classes
            n, d, k = 20000, 64, 10
            centers = torch.randn(k, d, device=dev) * 3
            y = torch.randint(0, k, (n,), device=dev)
            X = centers[y] + torch.randn(n, d, device=dev)
            model = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(),
                                        torch.nn.Linear(256, 256), torch.nn.ReLU(),
                                        torch.nn.Linear(256, k)).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            lossf = torch.nn.CrossEntropyLoss()
            if dev == "cuda":
                # Hold the declared memory with one big zeroed tensor, leaving 200 MB for the model.
                reserve = max(0, int((a.memory_gb - a.overhead_gb) * 1024 ** 3) - 200 * 1024 ** 2)
                hold = torch.empty(reserve // 4, dtype=torch.float32, device=dev)
                hold.zero_()
            device_name = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
            print(f"train on {dev} ({device_name})", flush=True)
            steps, loss = 0, 0.0
            while time.time() < a.deadline_epoch:
                # one epoch: shuffled mini-batches of 512
                perm = torch.randperm(n, device=dev)
                for i in range(0, n, 512):
                    if time.time() >= a.deadline_epoch:
                        break
                    idx = perm[i:i + 512]
                    opt.zero_grad()
                    out = lossf(model(X[idx]), y[idx])
                    out.backward()
                    opt.step()
                    steps += 1
                    loss = float(out)
            # evaluation on the training data; no gradients needed
            with torch.no_grad():
                acc = float((model(X).argmax(1) == y).float().mean())
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}", flush=True)
            sys.exit(4)

    result = {"workload": "train", "steps": steps, "final_loss": round(loss, 4), "accuracy": round(acc, 3)}
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
