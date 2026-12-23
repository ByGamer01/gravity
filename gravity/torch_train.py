"""Train the K3 block with PyTorch: the same function, much faster on GPU.

    pip install torch
    python -m gravity.torch_train --data data/grande data/mixto --d-model 384 ...

Arguments are those of `gravity.train`, plus `--device` (cuda, mps or cpu).
The model is the same as `gravity/k3.py`: KDA with the delta rule, Stable LatentMoE
with SiTU-GLU and DeepSeek V3's auxiliary-loss-free balancing. Weights have the
same names and are saved to the same .npz, so the Raspberry Pi still uses only
NumPy: PyTorch is needed for training, not for inference.

tests/test_torch.py checks that the loss and gradients match the NumPy ones,
which are verified with finite differences.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import model as M
from .backend import to_numpy
from .data import Corpus, read_bytes
from .io import save
from .k3 import BETA1, BETA2, EPS
from .optim import cosine_lr
from .train import bits_per_byte, build_cfg, parser

B1, B2 = float(BETA1), float(BETA2)


# --------------------------------------------------------------------------- #
# the K3 block, op by op as in k3.py
# --------------------------------------------------------------------------- #
def rmsnorm(x, g):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * g


def situ_glu(x, w_gate, w_up, w_out):
    gp = x @ w_gate
    gate = B1 * torch.tanh(gp / B1) * torch.sigmoid(gp)
    up = B2 * torch.tanh((x @ w_up) / B2)
    return (gate * up) @ w_out


def _l2(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def kda(p, k, x, cfg, C=16):
    """Chunked KDA over blocks of C tokens: the same function as the loop in k3.py.

    Within a chunk, with L_t = Σ log α (cumulative per channel) and the state S0
    entering the chunk, the delta rule unrolls into
        u = (I + diag(β)·A)⁻¹ · diag(β) · (v − (k⊙e^L)·S0)     (A strictly lower)
        o_t = (q_t⊙e^{L_t})·S0 + Σ_{r≤t} P_tr u_r
        S_fin = e^{L_C}⊙S0 + Σ_r (k_r⊙e^{L_C−L_r}) u_rᵀ
    with A_rj = Σ_i k_ri k_ji e^{L_ri−L_ji} and P_tr = Σ_i q_ti k_ri e^{L_ti−L_ri}. The
    exponents are always ≤ 0, so nothing overflows even when α gets close to
    zero (and it does: see the README). Only a loop of T/C steps across chunks remains.
    """
    with torch.autocast(x.device.type, enabled=False):  # exp and solve_triangular in float32
        return _kda(p, k, x.float() if x.dtype in (torch.bfloat16, torch.float16) else x, cfg, C)


def _kda(p, k, x, cfg, C):
    B, T, _ = x.shape
    H, dk = cfg["kda_heads"], cfg["kda_dim"]
    qkv = (x @ p[k + "qkv_w"] + p[k + "qkv_b"]).reshape(B, T, 3, H, dk)
    q, kk, v = _l2(qkv[:, :, 0]), _l2(qkv[:, :, 1]), qkv[:, :, 2]
    la = torch.nn.functional.logsigmoid(x @ p[k + "a_w"] + p[k + "a_b"]).reshape(B, T, H, dk)
    beta = torch.sigmoid(x @ p[k + "b_w"] + p[k + "b_b"]).reshape(B, T, H)
    pad = (-T) % C

    if pad:  # padding tokens at the end: α=1, β=0, they do not affect anything before them
        q, kk, v, la = (torch.nn.functional.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, kk, v, la))
        beta = torch.nn.functional.pad(beta, (0, 0, 0, pad))

    n = (T + pad) // C

    def bloques(t):  # (B, T, H, ...) -> (B, H, n, C, ...)
        return t.reshape(B, n, C, H, *t.shape[3:]).movedim(3, 1)

    q, kk, v, la, beta = map(bloques, (q, kk, v, la, beta))
    L = la.cumsum(-2)
    A, P = decaimientos(kk, q, L)
    Tm = torch.eye(C, dtype=x.dtype, device=x.device) + beta[..., None] * A
    G = torch.exp(L)
    W = torch.linalg.solve_triangular(Tm, beta[..., None] * (kk * G), upper=False,
                                      unitriangular=True)
    Ut = torch.linalg.solve_triangular(Tm, beta[..., None] * v, upper=False, unitriangular=True)
    kfin = kk * torch.exp(L[..., -1:, :] - L)
    S = x.new_zeros(B, H, dk, dk)
    outs = []

    for c in range(n):
        U = Ut[:, :, c] - W[:, :, c] @ S
        outs.append((q[:, :, c] * G[:, :, c]) @ S + P[:, :, c] @ U)
        S = G[:, :, c, -1, :, None] * S + kfin[:, :, c].transpose(-1, -2) @ U

    o = torch.stack(outs, 2).movedim(1, 3).reshape(B, T + pad, H * dk)[:, :T]
    return o @ p[k + "o_w"] + p[k + "o_b"]


def decaimientos(kk, q, L, s=16):
    """A (strict) and P (inclusive) for a chunk without materializing the full C×C×dk tensor.

    Pairwise only within each sub-block of `s`; across sub-blocks, the decay is
    split at the boundary m (last L of the previous sub-block):
    e^{L_r−L_j} = e^{L_r−m}·e^{m−L_j}, both factors ≤ 1, leaving a single matmul.
    """
    # Ed: (…,S,s,s,dk); ojo selects the diagonal blocks.
    C, dk = L.shape[-2], L.shape[-1]
    s = s if C % s == 0 else C
    S = C // s
    pre = L.shape[:-2]
    Ls, ks, qs = (t.reshape(*pre, S, s, dk) for t in (L, kk, q))
    Ed = torch.exp((Ls[..., :, None, :] - Ls[..., None, :, :]).clamp(max=0))
    unos = torch.ones(s, s, dtype=torch.bool, device=L.device)
    Ad = torch.einsum("...ri,...ji,...rji->...rj", ks, ks, Ed) * unos.tril(-1)
    Pd = torch.einsum("...ri,...ji,...rji->...rj", qs, ks, Ed) * unos.tril()
    ojo = torch.eye(S, dtype=L.dtype, device=L.device)[:, None, :, None]
    A = (Ad[..., :, :, None, :] * ojo).reshape(*pre, C, C)
    P = (Pd[..., :, :, None, :] * ojo).reshape(*pre, C, C)

    if S > 1:
        # m: (…,S,dk); der: (…,S,C,dk), only j from earlier sub-blocks.
        m = torch.cat([torch.zeros_like(Ls[..., :1, -1, :]), Ls[..., :-1, -1, :]], -2)
        izq = torch.exp(Ls - m[..., :, None, :])
        antes = (torch.arange(C, device=L.device)[None, :]
                 < (torch.arange(S, device=L.device) * s)[:, None])
        der = (torch.exp((m[..., :, None, :] - L[..., None, :, :]).clamp(max=0))
               * kk[..., None, :, :] * antes[..., None])
        A = A + ((ks * izq) @ der.transpose(-1, -2)).reshape(*pre, C, C)
        P = P + ((qs * izq) @ der.transpose(-1, -2)).reshape(*pre, C, C)

    return A, P


def moe(p, k, x, cfg):
    # DeepSeek V3: the bias decides who enters the top-k, not how much they weigh.
    # All experts in a single bmm: each gets its tokens in a row of `hueco` slots (unused
    # slots are zero and not gathered). Exact, no tokens dropped: the capacity equals the
    # load of the busiest expert. Reading `hueco` is one GPU sync per layer, not one per expert.
    B, T, D = x.shape
    x2 = x.reshape(-1, D)
    N, K = cfg["n_experts"], cfg["moe_topk"]
    out = situ_glu(x2, p[k + "sh_gate_w"], p[k + "sh_up_w"], p[k + "sh_out_w"])
    lat = x2 @ p[k + "down_w"] + p[k + "down_b"]
    logits = x2 @ p[k + "router_w"]
    bias = p.get(k + "route_bias")
    elegir = logits if bias is None else logits + bias
    part = elegir.detach().topk(K, -1).indices
    wsel = torch.softmax(logits.gather(-1, part), -1)
    flat = part.reshape(-1)
    orden = flat.argsort(stable=True)
    e_s = flat[orden]
    tok_s = orden // K
    cuenta = torch.bincount(flat, minlength=N)
    hueco = int(cuenta.max())
    pos = torch.arange(e_s.numel(), device=x.device) - (cuenta.cumsum(0) - cuenta)[e_s]
    buf = lat.new_zeros(N, hueco, lat.shape[-1]).index_put((e_s, pos), lat[tok_s])
    pesos = [torch.stack([p[k + f"e{e}.{n}"] for e in range(N)])
             for n in ("gate_w", "up_w", "out_w")]
    y = situ_glu(buf, *pesos)[e_s, pos]
    acc = torch.zeros_like(lat).index_add(0, tok_s,
                                          (y * wsel.reshape(-1)[orden, None]).to(lat.dtype))
    out = out + acc @ p[k + "up_w"] + p[k + "up_b"]
    carga = cuenta.float()
    return out.reshape(B, T, D), carga


def forward(p, cfg, idx, targets=None, chunk=16):
    """Returns (loss or None, logits, per-layer expert loads)."""
    if cfg.get("arch") != "k3" or cfg.get("hyper"):
        raise SystemExit("torch_train solo entrena el bloque K3 sin mHC (--hyper 0)")

    T = idx.shape[1]
    h = p["wte"][idx] + p["wpe"][:T]
    cargas = []

    for k in (f"l{i}." for i in range(cfg["n_layer"])):
        xn = rmsnorm(h, p[k + "ln1_g"])

        if torch.is_grad_enabled():
            # The per-chunk decay tensors are B·T·C·dk in size: recompute them in
            # the backward pass instead of storing them (6 layers do not fit).
            h = h + checkpoint(kda, p, k, xn, cfg, chunk, use_reentrant=False)
        else:
            h = h + kda(p, k, xn, cfg, chunk)

        z, carga = moe(p, k, rmsnorm(h, p[k + "ln2_g"]), cfg)
        h = h + z
        cargas.append(carga)

    logits = rmsnorm(h, p["lnf_g"]) @ p["wte"].T
    loss = None

    if targets is not None:
        # Sum over the kept targets, not mean: a batch with none kept gives 0, not NaN.
        total = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                  targets.reshape(-1), ignore_index=-1,
                                                  reduction="sum")
        loss = total / (targets >= 0).sum().clamp(min=1)

    return loss, logits, cargas


def equilibrar(p, cfg, cargas):
    """One step of auxiliary-loss-free balancing: γ·sign(mean load − load)."""
    gamma = cfg.get("moe_balance", 0.0)

    if not gamma:
        return

    with torch.no_grad():
        for i, carga in enumerate(cargas):
            p[f"l{i}.route_bias"] += gamma * torch.sign(carga.mean() - carga)


# --------------------------------------------------------------------------- #
# weights: NumPy <-> torch with the same names
# --------------------------------------------------------------------------- #
def a_torch(params, device, dtype=torch.float32):
    p = {}

    for name, v in params.items():
        # route_bias is not learned by gradient: `equilibrar` updates it.
        t = torch.tensor(np.asarray(to_numpy(v)), dtype=dtype, device=device)
        p[name] = t if name.endswith("route_bias") else t.requires_grad_()

    return p


def a_numpy(p):
    return {k: v.detach().float().cpu().numpy() for k, v in p.items()}


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def dispositivo(nombre=None):
    if nombre:
        return torch.device(nombre)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


@torch.no_grad()
def evaluar(p, cfg, corpus, dev, batch=8, iters=6, mixta=None, chunk=16):
    """Mean loss per target byte over a fixed slice of the validation tail."""
    losses, kept = [], []

    for i in range(iters):
        x, y = corpus.val_batch(batch, cfg["ctx"], offset_tokens=i * cfg["ctx"] * batch)

        with torch.autocast(dev.type, mixta or torch.float32, enabled=mixta is not None):
            loss, _, _ = forward(p, cfg, torch.as_tensor(x, device=dev),
                                 torch.as_tensor(y, device=dev), chunk)

        losses.append(float(loss))
        kept.append(int((y >= 0).sum()))

    return float(np.average(losses, weights=kept)) if sum(kept) else float(np.mean(losses))


def train(args):
    # bf16 on A100/H100; fp16 on T4 (no bf16), with loss scaling to avoid gradient underflow
    dev = dispositivo(args.device)
    mixta = ((torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else None)
             if dev.type == "cuda" else None)
    escala = torch.amp.GradScaler("cuda", enabled=mixta is torch.float16)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True  # float32 on tensor cores

    if args.compile:
        global kda  # forward looks it up by name, so the compiled version is picked up
        # Each layer's key prefix is a new guard: past the default 8 recompiles the
        # remaining layers ran uncompiled (40% slower and more memory at 16 layers).
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
        kda = torch.compile(kda, dynamic=False)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    raw = read_bytes(args.data)

    if not raw:
        raise SystemExit(f"no .txt/.md files under {args.data}")

    corpus = Corpus(raw, val_bytes=args.val_bytes, sft=args.sft)

    if args.resume:
        from .io import load

        params, cfg, _ = load(args.resume, gpu=False)
    else:
        cfg = build_cfg(args)
        params = M.init_params(cfg, seed=args.seed)

    p = a_torch(params, dev)

    if cfg.get("nope"):
        p["wpe"].requires_grad_(False)  # NoPE: positions stay at zero, KDA provides ordering

    entrenables = [v for v in p.values() if v.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [v for v in entrenables if v.ndim == 2], "weight_decay": args.weight_decay},
         {"params": [v for v in entrenables if v.ndim != 2], "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log.jsonl").open("a", encoding="utf-8")
    print(f"gravity (torch): {M.n_params(cfg):,} params | {len(corpus.train):,} train bytes | "
          f"ctx {cfg['ctx']} | {dev}", flush=True)

    def guardar(val, step, seen):
        save(out, a_numpy(p), cfg, meta={
            "name": args.name, "val_loss": val, "val_bpb": bits_per_byte(val), "steps": step,
            "tokens_seen": int(seen), "corpus_bytes": len(raw), "lr": args.lr, "trainer": "torch"})

    best, seen, running, step = float("inf"), 0, [], 0
    t0 = time.time()
    deadline = t0 + args.minutes * 60 if args.minutes else None

    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1, args.steps, args.lr, warmup=args.warmup)

        for g in opt.param_groups:
            g["lr"] = lr

        x, y = corpus.batch(rng, args.batch, cfg["ctx"])

        with torch.autocast(dev.type, mixta or torch.float32, enabled=mixta is not None):
            loss, _, cargas = forward(p, cfg, torch.as_tensor(x, device=dev),
                                      torch.as_tensor(y, device=dev), args.chunk)

        opt.zero_grad(set_to_none=True)
        escala.scale(loss).backward()
        escala.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(entrenables, args.clip))
        escala.step(opt)
        escala.update()
        equilibrar(p, cfg, cargas)
        running.append(loss.item())
        seen += x.size

        if step % args.log_every == 0:
            avg = float(np.mean(running[-args.log_every:]))
            rate = seen / max(time.time() - t0, 1e-9)
            print(f"step {step:5d}/{args.steps} | loss {avg:6.3f} | lr {lr:.2e} | "
                  f"{rate/1000:6.1f}k tok/s | grad {gnorm:5.2f} | {time.time()-t0:6.0f}s",
                  flush=True)
            log.write(json.dumps({"step": step, "loss": avg, "lr": lr, "grad_norm": gnorm}) + "\n")
            log.flush()

        if step % args.eval_every == 0 or step == args.steps:
            val = evaluar(p, cfg, corpus, dev, mixta=mixta, chunk=args.chunk)
            print(f"  val loss {val:.3f} | {bits_per_byte(val):.3f} bits/byte", flush=True)
            log.write(json.dumps({"step": step, "val_loss": val,
                                  "val_bpb": bits_per_byte(val)}) + "\n")
            log.flush()

            if val < best:
                best = val
                guardar(val, step, seen)

        if deadline and time.time() > deadline:
            print(f"time budget reached at step {step}", flush=True)
            break

    if not math.isfinite(best):
        best = evaluar(p, cfg, corpus, dev, mixta=mixta, chunk=args.chunk)
        guardar(best, step, seen)

    log.close()
    print(f"saved {out} | best val {best:.3f} | {bits_per_byte(best):.3f} bits/byte | "
          f"{(time.time()-t0)/60:.1f} min", flush=True)
    return out


def main(argv=None):
    ap = parser("gravity.torch_train", __doc__)
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--chunk", type=int, default=64, help="tokens per KDA chunk")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile KDA: fuses the decays without storing them (3x on A100)")
    ap.add_argument("--fp16", action="store_true",
                    help="like --bf16 but float16 with loss scaling (T4 and GPUs without bf16)")
    ap.add_argument("--bf16", action="store_true",
                    help="MoE and projections in bfloat16 (CUDA only); KDA stays in float32")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
