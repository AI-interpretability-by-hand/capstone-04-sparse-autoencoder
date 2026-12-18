"""Batched PyTorch companion. Try python gpu.py --device auto --check."""
import argparse
import json
import math
import time

import numpy as np
import torch

import solution as ref

DTYPE = torch.float64


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        name = "cuda:0"
    if not (name.startswith("cuda:") and name[5:].isdigit()):
        raise ValueError("choose auto, cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Check the driver and PyTorch wheel or select --device cpu.")
    i = int(name[5:])
    if i >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {i} is outside the visible device list")
    return torch.device("cuda", i)


def check_result(result, expected, path="result"):
    """Recurse over the entire NumPy output. Reject missing fields and nonfinite values."""
    if isinstance(expected, dict):
        if not isinstance(result, dict) or result.keys() != expected.keys():
            raise AssertionError(f"field mismatch at {path}")
        return max((check_result(result[k], v, f"{path}.{k}") for k, v in expected.items()), default=0.)
    if isinstance(expected, (list, tuple)):
        if not isinstance(result, (list, tuple)) or len(result) != len(expected):
            raise AssertionError(f"length mismatch at {path}")
        return max((check_result(a, b, f"{path}[{i}]")
                    for i, (a, b) in enumerate(zip(result, expected))), default=0.)
    if isinstance(expected, (float, np.floating)):
        if not math.isfinite(result) or not math.isclose(result, expected, rel_tol=RTOL, abs_tol=ATOL):
            raise AssertionError(f"{path}: torch={result} numpy={expected}")
        return abs(result-expected)
    if result != expected:
        raise AssertionError(f"{path}: torch={result} numpy={expected}")
    return 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=256, help=BATCH_HELP)
    parser.add_argument("--check", action="store_true", help="also run the independent NumPy experiment")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        device = device_for(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    rows = ref.load()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        result = run(rows, device, args.batch_size)
    if cuda:
        torch.cuda.synchronize(device)
    report = dict(device=str(device), gpu=torch.cuda.get_device_name(device) if cuda else None,
                  torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
                  batch_size=args.batch_size, batch_unit=BATCH_HELP, dtype=str(DTYPE),
                  rows=len(rows), elapsed_seconds=time.perf_counter()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)
    if args.check:
        error = check_result(result, ref.run(rows.copy()))
        report["check"] = dict(reference="solution.run", passed=True,
                               max_abs_error=error, rtol=RTOL, atol=ATOL)
    print(json.dumps(dict(runtime=report, result=result), ensure_ascii=False, allow_nan=False, indent=2))



RTOL, ATOL = 2.e-6, 1.e-8
BATCH_HELP = "examples per gradient chunk (one full-data Adam update per step)"
PENALTIES = (0., .035, .12)


def normalized(d):
    return d/torch.linalg.vector_norm(d, dim=-1, keepdim=True).clamp_min(1.e-12)


def train(x, batch, steps=500):
    # NumPy initializes the exact same seed sequences used in the reference.
    raw = [np.random.default_rng(seed).normal(size=(12, 5))
           for _ in PENALTIES for seed in ref.SEEDS]
    D = normalized(torch.as_tensor(np.stack(raw), device=x.device, dtype=DTYPE))
    E = .5*D.transpose(1, 2).contiguous()
    b = x.new_full((len(raw), 1, 12), .02)
    lam = x.new_tensor([v for v in PENALTIES for _ in ref.SEEDS])[:, None, None]
    # Independent seeds and penalties occupy the leading batch axis.
    params = [E, b, D]
    first = [torch.zeros_like(p) for p in params]
    second = [torch.zeros_like(p) for p in params]
    parts = [(u[None].expand(len(raw), -1, -1)) for u in x.split(batch)]
    for step in range(1, steps+1):
        gE, gb, gD = [torch.zeros_like(p) for p in params]
        for u in parts:
            z = torch.relu(torch.bmm(u, E) + b)
            err = torch.bmm(z, D)-u
            dz = (torch.bmm(err, D.transpose(1, 2))+lam)*(z > 0)/len(x)
            gE.add_(torch.bmm(u.transpose(1, 2), dz))
            gb.add_(dz.sum(1, keepdim=True))
            gD.add_(torch.bmm(z.transpose(1, 2), err)/len(x))
        for p, g, m, v in zip(params, (gE, gb, gD), first, second):
            m.mul_(.9).add_(g, alpha=.1)
            v.mul_(.999).addcmul_(g, g, value=.001)
            estimate = m/(1.-.9**step)
            scale = torch.sqrt(v/(1.-.999**step))+1.e-8
            p.addcdiv_(estimate, scale, value=-.012)
        D.copy_(normalized(D))
    return params


def run(rows, device, batch):
    data = torch.as_tensor(rows, device=device, dtype=DTYPE)
    x = data[data[:, 0]==0, 1:]
    test = data[data[:, 0]==1, 1:]
    E, b, D = train(x, batch)
    err = x.new_zeros(len(E))
    counts = torch.zeros((len(E), 12), dtype=torch.long, device=device)
    for part in test.split(batch):
        z = torch.relu(part @ E+b)
        err.add_((torch.bmm(z, D)-part).square().sum((1, 2)))
        counts.add_((z>1.e-6).sum(1))
    live = counts > 0
    atoms = torch.as_tensor(ref.atoms(), dtype=DTYPE, device=device)
    sim = atoms @ D.transpose(1, 2)
    best = sim.masked_fill(~live[:, None, :], -torch.inf).amax(2)
    metric = torch.stack((err/test.square().sum(), counts.sum(1).to(DTYPE)/len(test),
                          (~live).sum(1), (best >= .95).sum(1)), dim=1).tolist()
    it = iter(metric)
    result = {}
    for lam in PENALTIES:
        results = []
        for seed in ref.SEEDS:
            e, l0, dead, covered = next(it)
            results.append(dict(seed=seed, relative_mse=e, mean_l0=l0,
                                dead=int(dead), coverage=int(covered)))
        result[str(lam)] = results
    return result


if __name__ == "__main__":
    main()
