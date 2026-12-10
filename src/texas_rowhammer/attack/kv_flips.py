import csv
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as Q, GGUFReader
from gguf.quants import dequantize
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_LOC = Path("/srv/models/default/qwen3-0.6b-q4_0.gguf")
OUT_DIR = Path("/home/vcatlett/Code/Cybersecurity-Project-2026/src/texas_rowhammer/results/kv/")
SEED = 420

DEFAULT_TEXT = "Once upon a time, there was a cat named 140. He liked to bite keyboards."

DEVICE = "cpu"
MAX_LEN = 64
SAMPLES = 1
BITS = ""

CSV_FIELDS = ["gguf_tensor", "hf_param", "category", "type", "block", "bit_in_block", "slot",
              "role", "weight_in_block", "old_value", "new_value", "n_weights_changed",
              "max_abs_change", "kl", "top1_change", "nonfinite_logits"]

SUPPORTED = (Q.Q4_0, Q.Q8_0, Q.F16, Q.F32)
TOP_NAMES = {
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output": "lm_head",
}
LAYER_NAMES = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def hf_name(gguf_name):
    """Hugging Face parameter name for a GGUF tensor, or None if unknown."""
    stem, _, suffix = gguf_name.rpartition(".")
    if stem in TOP_NAMES:
        return f"{TOP_NAMES[stem]}.{suffix}"
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)", stem)
    if m and m[2] in LAYER_NAMES:
        return f"model.layers.{m[1]}.{LAYER_NAMES[m[2]]}.{suffix}"
    return None


def category(name):
    n = name.lower()
    if any(k in n for k in ("embed", "lm_head")):
        return "embedding / head"
    if "attn" in n:
        return "attention"
    if "mlp" in n:
        return "mlp"
    if "norm" in n:
        return "norm"
    return "other"


def float_role(bit, mantissa, total):
    if bit == total - 1:
        role = "sign"
    elif bit >= mantissa:
        role = "exponent"
    else:
        role = "mantissa"
    return role


def describe_bit(qtype, bit):
    """(slot, role, weight index) for one bit of a block. Index "all" = shared scale."""
    if qtype == Q.F32:
        return f"F32 x.bit{bit:02d}", float_role(bit, 23, 32), 0
    if qtype == Q.F16:
        return f"F16 x.bit{bit:02d}", float_role(bit, 10, 16), 0
    if bit < 16:
        return f"{qtype.name} d.bit{bit:02d}", float_role(bit, 10, 16), "all"
    byte, b = divmod(bit - 16, 8)
    if qtype == Q.Q4_0:
        weight = byte + 16 * (b // 4)
        b = b % 4
    else:
        weight = byte
    return f"{qtype.name} q[{weight:02d}].bit{b:02d}", "quant", weight


def decode(raw, qtype):
    with np.errstate(all="ignore"):
        return np.array(dequantize(raw.reshape(1, -1), qtype), dtype=np.float32).reshape(-1)


def raw_bytes(t):
    return t.data.reshape(-1).view(np.uint8)


def parse_bits(spec, nb):
    if not spec:
        return list(range(nb))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return [b for b in out if 0 <= b < nb]


def collect_layout(model):
    rows = []
    for kind, it in (
        ("param", model.named_parameters(remove_duplicate=False)),
        ("buffer", model.named_buffers(remove_duplicate=False)),
    ):
        for name, t in it:
            st = t.untyped_storage()
            rows.append(dict(
                kind=kind, name=name, category=category(name),
                dtype=str(t.dtype).replace("torch.", ""), shape=tuple(t.shape),
                stride=tuple(t.stride()), numel=t.numel(), elem_bytes=t.element_size(),
                nbytes=t.numel() * t.element_size(), data_ptr=t.data_ptr(),
                storage_ptr=st.data_ptr(), storage_bytes=st.nbytes(),
                offset_bytes=t.storage_offset() * t.element_size(),
                contiguous=t.is_contiguous(), device=str(t.device),
            ))
    by_storage = {}
    for r in rows:
        by_storage.setdefault(r["storage_ptr"], []).append(r["name"])
    for r in rows:
        r["aliases"] = ";".join(n for n in by_storage[r["storage_ptr"]] if n != r["name"])
    rows.sort(key=lambda r: (r["data_ptr"], r["name"]))
    return rows


def print_layout(rows):
    base = min(r["data_ptr"] for r in rows)
    print(f"\n{'address':>16} {'+offset':>12} {'bytes':>10}  {'dtype':8} {'shape':18} {'stride':14} name")
    for r in rows:
        alias = f"   (shares storage with {r['aliases']})" if r["aliases"] else ""
        print(f"0x{r['data_ptr']:014x} {r['data_ptr'] - base:>12,} {r['nbytes']:>10,}  "
              f"{r['dtype']:8} {str(list(r['shape'])):18} {str(r['stride']):14} {r['name']}{alias}")
    uniq = {(r["data_ptr"], r["nbytes"]) for r in rows}
    print(f"\n{len(rows)} named tensors, {len(uniq)} distinct memory regions, "
          f"{sum(b for _, b in uniq):,} bytes total\n")


def build_batch(tok, texts):
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
    return {k: v.to(DEVICE) for k, v in batch.items()}


@torch.no_grad()
def logprobs(model, batch):
    logits = model(**batch).logits
    finite = bool(torch.isfinite(logits).all())
    return F.log_softmax(logits.double(), dim=-1), finite


def compare(lp_base, lp_new, mask):
    """Mean-over-tokens KL(base || new) and fraction of positions whose argmax changed."""
    kl = (lp_base.exp() * (lp_base - lp_new)).sum(-1)
    m = mask.double()
    kl = float((kl * m).sum() / m.sum())
    top1 = float(((lp_base.argmax(-1) != lp_new.argmax(-1)).double() * m).sum() / m.sum())
    return kl, top1


def pick_blocks(name, param, block_size, rng, used_tokens):
    n_blocks = param.numel() // block_size
    if name == "token_embd.weight":
        per_row = param.shape[1] // block_size
        pool = [tok * per_row + i for tok in used_tokens for i in range(per_row)]
        return rng.sample(pool, min(SAMPLES, len(pool)))
    return rng.sample(range(n_blocks), min(SAMPLES, n_blocks))


def make_plan(model, reader, rng, used_tokens):
    params = dict(model.named_parameters(remove_duplicate=False))
    plan = []
    for t in reader.tensors:
        name, qtype, hf = t.name, t.tensor_type, hf_name(t.name)
        param = params[hf]
        expected = np.asarray(dequantize(t.data, qtype)).reshape(-1)
        block_size, block_bytes = GGML_QUANT_SIZES[qtype]
        blocks = pick_blocks(name, param, block_size, rng, used_tokens)
        plan.append((t, hf, param, blocks, parse_bits(BITS, block_bytes * 8)))
    return plan


def run_sweep(model, reader, batch):
    rng = random.Random(SEED)
    mask = batch["attention_mask"]
    lp_base, ok = logprobs(model, batch)

    used_tokens = sorted(set(batch["input_ids"][mask.bool()].tolist()))
    plan = make_plan(model, reader, rng, used_tokens)
    total = sum(len(blocks) * len(bits) for _, _, _, blocks, bits in plan)
    print(f"Sweeping {total:,} single-bit flips across {len(plan)} tensors ...")

    csv_path = OUT_DIR / "flips.csv"
    results = []
    t0, done = time.time(), 0
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for t, hf, param, blocks, bits in plan:
            qtype = t.tensor_type
            block_size, block_bytes = GGML_QUANT_SIZES[qtype]
            raw, flat = raw_bytes(t), param.data.view(-1)
            for block in blocks:
                old_raw = np.array(raw[block * block_bytes:(block + 1) * block_bytes])
                old_w = decode(old_raw, qtype)
                target = flat[block * block_size:(block + 1) * block_size]
                for bit in bits:
                    new_raw = old_raw.copy()
                    new_raw[bit // 8] ^= np.uint8(1 << (bit % 8))
                    new_w = decode(new_raw, qtype)

                    target.copy_(torch.from_numpy(new_w))
                    lp_new, finite = logprobs(model, batch)
                    target.copy_(torch.from_numpy(old_w))

                    kl, top1 = float("inf"), float("nan")
                    if finite:
                        kl, top1 = compare(lp_base, lp_new, mask)
                        if not math.isfinite(kl):
                            finite, kl, top1 = False, float("inf"), float("nan")

                    slot, role, weight = describe_bit(qtype, bit)
                    if weight == "all":
                        old_val = float(old_raw[:2].view(np.float16)[0])
                        new_val = float(new_raw[:2].view(np.float16)[0])
                    else:
                        old_val, new_val = float(old_w[weight]), float(new_w[weight])

                    if np.isfinite(new_w).all():
                        max_change = float(np.abs(new_w.astype(np.float64) - old_w).max())
                    else:
                        max_change = float("inf")

                    row = dict(gguf_tensor=t.name, hf_param=hf, category=category(hf),
                               type=qtype.name, block=block, bit_in_block=bit, slot=slot,
                               role=role, weight_in_block=weight, old_value=old_val,
                               new_value=new_val, n_weights_changed=int((new_w != old_w).sum()),
                               max_abs_change=max_change, kl=kl, top1_change=top1,
                               nonfinite_logits=not finite)
                    w.writerow(row)
                    results.append(row)
                    done += 1
                    if done % 500 == 0 or done == total:
                        el = time.time() - t0
                        print(f"  {done:,}/{total:,}  ({done / el:.1f} flips/s, "
                              f"ETA {(total - done) / (done / el):.0f}s)")

    lp_check, _ = logprobs(model, batch)
    assert torch.equal(lp_check, lp_base), "model did not restore exactly!"
    print(f"Restore check passed. Results in {csv_path}")
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    folder = str(MODEL_LOC.parent)
    filename = MODEL_LOC.name
    reader = GGUFReader(str(MODEL_LOC))
    tok = AutoTokenizer.from_pretrained(folder, gguf_file=filename)
    model = AutoModelForCausalLM.from_pretrained(
        folder, gguf_file=filename, torch_dtype=torch.float32).to(DEVICE).eval()

    head = model.lm_head
    embed = model.get_input_embeddings()
    if (any(t.name == "output.weight" for t in reader.tensors)
            and head.weight.data_ptr() == embed.weight.data_ptr()):
        head.weight = torch.nn.Parameter(head.weight.detach().clone())

    rows = collect_layout(model)
    print_layout(rows)
    with open(OUT_DIR / "memory_layout.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    batch = build_batch(tok, [DEFAULT_TEXT])
    results = run_sweep(model, reader, batch)

if __name__ == "__main__":
    main()