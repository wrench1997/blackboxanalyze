"""Evaluation of LogicPairModelV5 on 16 Real-World JavaScript Packages.
====================================================================
Evaluates packages outside the PG-589 primary benchmark suite:
  - undefsafe, y18n, putil-merge, supermixer, deep-get-set,
  - shell-quote, object-path-set, changeset, controlled-merge, bodymen,
  - node-notifier, pdf-image, async-git, connie-lang, copy-props, cookiejar
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from app.anonymous_logic_projection import build_logic_graph
from app.logic_pair_model import LogicPairModelV5
from app.behavior_label_oracle import build_source_slice

TARGET_PKGS = [
    "undefsafe",
    "y18n",
    "putil-merge",
    "supermixer",
    "deep-get-set",
    "shell-quote",
    "object-path-set",
    "changeset",
    "controlled-merge",
    "bodymen",
    "node-notifier",
    "pdf-image",
    "async-git",
    "connie-lang",
    "copy-props",
    "cookiejar",
]

CHECKPOINT_PATH = Path("research/pg588_checkpoint_final.pt")
model = LogicPairModelV5()
ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
state = ckpt.get("state_dict") or ckpt.get("model_state_dict")
model.load_state_dict(state, strict=True)
model.eval()

vuln_dir = Path("artifacts/pg580-train-pairs/vuln")
fixed_dir = Path("artifacts/pg580-train-pairs/fixed")

print("=" * 80)
print(" 🔬 EVALUATION ON 16 REAL-WORLD JAVASCRIPT PACKAGES")
print("=" * 80)
print(f"{'PACKAGE':18s} | {'PAIR STATUS':11s} | {'PV':6s} {'PF':6s} {'MARGIN':7s} | {'SV':6s} {'SF':6s} | {'GUARDS V/F'}")
print("-" * 80)

results = []
for name in TARGET_PKGS:
    v_matches = [m for m in vuln_dir.glob(f"{name}_*") if m.is_dir() and not m.name.endswith(".tgz")]
    f_matches = [m for m in fixed_dir.glob(f"{name}_*") if m.is_dir() and not m.name.endswith(".tgz")]
    if not v_matches or not f_matches:
        continue

    v_root = v_matches[0] / "package" if (v_matches[0] / "package").exists() else v_matches[0]
    f_root = f_matches[0] / "package" if (f_matches[0] / "package").exists() else f_matches[0]

    try:
        slice_v = build_source_slice(v_root, max_bytes=256*1024, max_files=15, selection="public_source_set_or_closure")
        slice_f = build_source_slice(f_root, max_bytes=256*1024, max_files=15, selection="public_source_set_or_closure")

        lg_v = build_logic_graph(slice_v.files, projection="span", allow_unowned=True)
        lg_f = build_logic_graph(slice_f.files, projection="span", allow_unowned=True)

        with torch.no_grad():
            out_v, out_f = model.forward_pair(lg_v, lg_f)
            pv = torch.sigmoid(out_v["logic_logit"]).item()
            pf = torch.sigmoid(out_f["logic_logit"]).item()
            margin = pv - pf

            sv_out_v = model.forward(lg_v, diff_mask=None, is_vulnerable=False)
            sv_out_f = model.forward(lg_f, diff_mask=None, is_vulnerable=False)
            sv = torch.sigmoid(sv_out_v["logic_logit"]).item()
            sf = torch.sigmoid(sv_out_f["logic_logit"]).item()

            gv = len(lg_v.guard_node_indices)
            gf = len(lg_f.guard_node_indices)

            status = "PASS" if pv > pf else "FAIL"
            if margin >= 0.50:
                status += " (>=0.5)"
            print(f"{name:18s} | {status:11s} | {pv:.3f}  {pf:.3f}  {margin:+.3f} | {sv:.3f}  {sf:.3f} | {gv}/{gf}")
            results.append({
                "package": name,
                "pv": round(pv, 4),
                "pf": round(pf, 4),
                "margin": round(margin, 4),
                "sv": round(sv, 4),
                "sf": round(sf, 4),
                "gv": gv,
                "gf": gf,
                "passed": bool(pv > pf),
                "high_conf": bool(margin >= 0.50),
            })
    except Exception as e:
        print(f"{name:18s} | ERROR: {e}")

print("=" * 80)
total = len(results)
pass_count = sum(1 for r in results if r["passed"])
high_count = sum(1 for r in results if r["high_conf"])
avg_margin = sum(r["margin"] for r in results) / total if total > 0 else 0.0
print(f"Summary: {pass_count}/{total} Passed ({pass_count/total:.1%}) | {high_count}/{total} High-Confidence (Margin >= +0.50) | Avg Margin: {avg_margin:+.4f}")
