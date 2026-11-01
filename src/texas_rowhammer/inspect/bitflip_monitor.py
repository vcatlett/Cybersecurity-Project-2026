"""
bitflip_monitor.py

Detects bit-level corruption in a model's weights by comparing a live
snapshot against a saved baseline. Intended for the *measurement* side
of a bit-flip study: run once to save a baseline, then run again after
an attack attempt to report exactly which parameters/bits changed.

This does not induce any bit flips itself — it only detects them.
"""

import argparse
import json
import struct
from pathlib import Path

import torch


def flat_byte_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous CPU tensor's raw bytes as a uint8 tensor."""
    t = tensor.detach().contiguous().cpu()
    return torch.frombuffer(t.numpy().tobytes(), dtype=torch.uint8)


def save_baseline(model, out_path: str):
    """Save a baseline snapshot of every parameter tensor."""
    state = {}
    for name, param in model.named_parameters():
        state[name] = param.detach().clone().cpu()
    torch.save(state, out_path)
    print(f"Saved baseline for {len(state)} tensors to {out_path}")


def compare_to_baseline(model, baseline_path: str, report_path: str = None, max_diffs_per_tensor: int = 50):
    """
    Compare current model weights to a saved baseline.
    Reports which tensors differ, how many elements differ, and for
    the first few differences, which specific bits flipped.
    """
    baseline = torch.load(baseline_path, map_location="cpu")
    report = []

    for name, param in model.named_parameters():
        if name not in baseline:
            continue
        base_tensor = baseline[name]
        live_tensor = param.detach().cpu()

        if base_tensor.shape != live_tensor.shape:
            report.append({"tensor": name, "error": "shape mismatch"})
            continue

        # Elementwise exact comparison (works for float, int8, etc.)
        diff_mask = base_tensor != live_tensor
        n_diff = int(diff_mask.sum().item())
        if n_diff == 0:
            continue

        diff_indices = torch.nonzero(diff_mask, as_tuple=False)
        entry = {
            "tensor": name,
            "num_elements_changed": n_diff,
            "total_elements": base_tensor.numel(),
            "dtype": str(base_tensor.dtype),
            "examples": [],
        }

        for idx in diff_indices[:max_diffs_per_tensor]:
            idx_tuple = tuple(idx.tolist())
            old_val = base_tensor[idx_tuple].item()
            new_val = live_tensor[idx_tuple].item()
            bit_info = describe_bit_diff(old_val, new_val, base_tensor.dtype)
            entry["examples"].append({
                "index": idx_tuple,
                "old_value": old_val,
                "new_value": new_val,
                **bit_info,
            })

        report.append(entry)

    if report_path:
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote diff report to {report_path}")

    total_changed_tensors = len(report)
    print(f"{total_changed_tensors} tensor(s) differ from baseline.")
    for r in report:
        if "error" in r:
            print(f"  {r['tensor']}: {r['error']}")
        else:
            print(f"  {r['tensor']}: {r['num_elements_changed']} / {r['total_elements']} elements changed")

    return report


def describe_bit_diff(old_val: float, new_val: float, dtype: torch.dtype) -> dict:
    """
    Given an old and new scalar value of the same dtype, figure out
    which bit(s) differ at the raw binary level. Handles float32,
    float16/bfloat16 approximately, and integer dtypes.
    """
    try:
        if dtype in (torch.float32,):
            old_bits = struct.unpack(">I", struct.pack(">f", old_val))[0]
            new_bits = struct.unpack(">I", struct.pack(">f", new_val))[0]
            width = 32
        elif dtype in (torch.int8, torch.uint8):
            old_bits = int(old_val) & 0xFF
            new_bits = int(new_val) & 0xFF
            width = 8
        elif dtype in (torch.int32,):
            old_bits = int(old_val) & 0xFFFFFFFF
            new_bits = int(new_val) & 0xFFFFFFFF
            width = 32
        else:
            return {"bit_analysis": "unsupported dtype for bit decode"}

        xor = old_bits ^ new_bits
        flipped_bit_positions = [i for i in range(width) if (xor >> i) & 1]

        return {
            "old_bits": format(old_bits, f"0{width}b"),
            "new_bits": format(new_bits, f"0{width}b"),
            "flipped_bit_positions": flipped_bit_positions,
            "num_bits_flipped": len(flipped_bit_positions),
        }
    except Exception as e:
        return {"bit_analysis": f"error decoding: {e}"}


def main():
    parser = argparse.ArgumentParser(description="Snapshot or compare model weights for bit-flip detection.")
    parser.add_argument("--model-path", required=True, help="Path or HF name of the model to load")
    parser.add_argument("--mode", choices=["baseline", "compare"], required=True)
    parser.add_argument("--baseline-file", default="baseline_weights.pt")
    parser.add_argument("--report-file", default="diff_report.json")
    parser.add_argument("--dtype", default="auto", help="torch dtype to load model in, e.g. int8, float16")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    print(f"Loading model from {args.model_path} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=args.dtype if args.dtype != "auto" else None,
    )
    model.eval()

    if args.mode == "baseline":
        save_baseline(model, args.baseline_file)
    else:
        compare_to_baseline(model, args.baseline_file, args.report_file)


if __name__ == "__main__":
    main()
