"""EdgeAR group-128 W8/W4 weight-only inference.

Custom AWQ-style per-linear activation-scale search, not an AutoAWQ checkpoint.
Weights stay packed; the Triton kernel dequantizes only tiles in registers.
"""

import json
from pathlib import Path
import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _packed_mm(
    X,
    Q,
    S,
    Z,
    A,
    T,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BITS: tl.constexpr,
    G: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    sp = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = sp * BK + tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(tl.cdiv(K, BK * SPLIT)):
        inv = tl.load(A + rk, mask=rk < K, other=1).to(tl.float32)
        x = tl.load(
            X + rm[:, None] * K + rk[None, :],
            mask=(rm[:, None] < M) & (rk[None, :] < K),
            other=0,
        )
        x = tl.div_rn(x.to(tl.float32), inv[None, :]).to(tl.bfloat16)
        if BITS == 4:
            q = tl.load(
                Q + (rk[:, None] // 2) * N + rn[None, :],
                mask=(rk[:, None] < K) & (rn[None, :] < N),
                other=0,
            )
            q = ((q >> ((rk[:, None] % 2) * 4)) & 15).to(tl.float32)
            z = tl.load(
                Z + (rk[:, None] // G) * N + rn[None, :],
                mask=(rk[:, None] < K) & (rn[None, :] < N),
                other=0,
            ).to(tl.float32)
            q = q - z
        else:
            q = tl.load(
                Q + rk[:, None] * N + rn[None, :],
                mask=(rk[:, None] < K) & (rn[None, :] < N),
                other=0,
            ).to(tl.float32)
        scale = tl.load(
            S + (rk[:, None] // G) * N + rn[None, :],
            mask=(rk[:, None] < K) & (rn[None, :] < N),
            other=0,
        ).to(tl.float32)
        w = (q * scale).to(tl.bfloat16)
        acc = tl.dot(x, w, acc)
        rk += BK * SPLIT
    tl.store(
        T + sp * M * N + rm[:, None] * N + rn[None, :],
        acc,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


class PackedLinear(nn.Module):
    def __init__(
        self, in_features, out_features, bits, group_size=128, bias=False, device="cpu"
    ):
        super().__init__()
        if bits not in (4, 8) or in_features % group_size:
            raise ValueError("Unsupported packed shape/precision")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.register_buffer(
            "qweight",
            torch.empty(
                (in_features // (2 if bits == 4 else 1), out_features),
                dtype=torch.uint8 if bits == 4 else torch.int8,
                device=device,
            ),
        )
        self.register_buffer(
            "scales",
            torch.empty(
                (in_features // group_size, out_features),
                dtype=torch.float16,
                device=device,
            ),
        )
        if bits == 4:
            self.register_buffer("zeros", torch.empty_like(self.scales))
        self.register_buffer(
            "input_scale", torch.empty(in_features, dtype=torch.bfloat16, device=device)
        )
        if bias:
            self.register_buffer(
                "bias", torch.empty(out_features, dtype=torch.bfloat16, device=device)
            )
        else:
            self.bias = None

    def forward(self, x):
        if x.device.type != "cuda":
            raise ValueError("PackedLinear requires CUDA")
        shape = x.shape[:-1]
        x = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        m = x.shape[0]
        n = self.out_features
        k = self.in_features
        split = 4
        tmp = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
        _packed_mm[(triton.cdiv(m, 16), triton.cdiv(n, 64), split)](
            x,
            self.qweight,
            self.scales,
            self.zeros if self.bits == 4 else self.scales,
            self.input_scale,
            tmp,
            m,
            n,
            k,
            self.bits,
            self.group_size,
            split,
            num_warps=4,
            num_stages=2,
        )
        out = tmp.sum(0).to(torch.bfloat16)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shape, n)


def load_packed_backbone(model_path, device):
    from accelerate import init_empty_weights
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from safetensors.torch import load_file

    path = Path(model_path)
    manifest = json.loads((path / "edgear_quantization.json").read_text())
    config = Qwen3Config.from_pretrained(path)
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen3ForCausalLM(config).bfloat16()
    for name, info in manifest["layers"].items():
        parent, leaf = name.rsplit(".", 1)
        model.get_submodule(parent)._modules[leaf] = PackedLinear(
            info["in_features"],
            info["out_features"],
            manifest["bits"],
            manifest["group_size"],
            info["bias"],
            device="meta",
        )
    expected = set(model.state_dict())
    loaded = set()
    for filename in manifest["weight_files"]:
        tensors = load_file(str(path / filename), device=str(device))
        if loaded.intersection(tensors):
            raise ValueError("Duplicate checkpoint keys")
        loaded.update(tensors)
        result = model.load_state_dict(tensors, strict=False, assign=True)
        if result.unexpected_keys:
            raise ValueError(result.unexpected_keys)
        del tensors
    if expected != loaded:
        raise ValueError(
            f"Checkpoint keys mismatch: missing={expected-loaded}, extra={loaded-expected}"
        )
    if any(p.is_meta for p in model.parameters()) or any(
        b.is_meta for b in model.buffers()
    ):
        raise ValueError("Unloaded meta tensors")
    # Rotary frequencies are non-persistent buffers initialized on CPU.
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.device != torch.device(device):
                module._buffers[name] = buffer.to(device)
    return model.eval()
