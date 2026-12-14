#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Stage A1: Train Fresh 102-Cohort CAR-T ExpressionDecoder MLPs.

Why fresh v3.1 decoders (instead of reusing v2's 49-cohort decoders):
  - `v3_1/corpus/mean_delta_global/{car_clinical_t,car_clinical_tumor,car_perturb_t}.json`
    is computed strictly across the 102-cohort v3.1 training split (including GBM, AML, CAR-NKT,
    CAR-NK, CAR-M, 45-drug HGSOC, OverCITE-seq ORFs, and PoKI-seq KIs).
  - Training fresh Stage A1 MLPs on `v3_1/corpus/decoder/<domain>/{train,val,test}.npz` takes only
    ~10-15 min on 1x RTX A6000 (<1.5 GiB VRAM), warm-starting strictly from pristine pretrained
    CellGemma decoders (`./models/cellgemma-e4b/decoders/{jurkat,tisch}`) with ZERO
    cross-version v2/v3.0 leakage!
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from car_cellgemma_utils_v3_1 import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    ExpressionDecoder,
    assert_rule0_safe_output_dir,
    load_expression_decoder,
    load_gene_vocab,
    safe_pearson,
    safe_spearman,
    save_expression_decoder,
    set_seed,
)

DEFAULT_PRETRAINED_MAP: dict[str, str] = {
    "car_perturb_t": "jurkat",
    "car_construct_t": "jurkat",
    "car_clinical_t": "tisch",
    "car_clinical_tumor": "tisch",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 Stage A1: Train 102-Cohort ExpressionDecoder MLPs.")
    p.add_argument("--project-root", type=str, default="./workspace/v3_1")
    p.add_argument("--domain-dir", type=str, default=None)
    p.add_argument("--decoder-name", type=str, default="car_perturb_t")
    p.add_argument("--train-all-domains", action="store_true", help="Train every domain under <project-root>/corpus/decoder/*")
    p.add_argument("--gene-vocab-json", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="./workspace/v3_1/checkpoints/stage_a1_decoders_v3_1")
    p.add_argument("--init-from-decoder", type=str, default=None)
    p.add_argument("--init-from-cellgemma-decoders", type=str, default=f"{DEFAULT_MODEL_PATH}/decoders")
    p.add_argument("--hidden-dims", type=int, nargs="+", default=None)
    p.add_argument("--require-disjoint-patients", action="store_true", default=None)
    p.add_argument("--allow-cross-domain-val", action="store_true")
    p.add_argument("--max-exp-arg", type=float, default=88.0)
    p.add_argument("--loss-type", type=str, default="huber", choices=["mse", "huber"])
    p.add_argument("--huber-beta", type=float, default=0.25)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _load_decoder_npz(path: Path, clean_bio_mask_vocab: np.ndarray | None) -> dict[str, np.ndarray]:
    raw = np.load(path, allow_pickle=True)
    keys = set(raw.files)
    feat_key = next((k for k in ("features", "X", "decoder_features") if k in keys), None)
    ctrl_key = next((k for k in ("control_expression", "baseline_expression", "ctrl_expr", "baseline") if k in keys), None)
    tgt_key = next((k for k in ("target_delta", "target_residual", "residual", "y") if k in keys), None)
    if not (feat_key and ctrl_key and tgt_key):
        raise KeyError(f"{path} missing required keys (found {sorted(keys)}).")

    features = np.asarray(raw[feat_key], dtype=np.float32)
    ctrl_expr = np.asarray(raw[ctrl_key], dtype=np.float32).reshape(-1)
    target_delta = np.asarray(raw[tgt_key], dtype=np.float32).reshape(-1)
    if features.ndim != 2 or not (len(features) == len(ctrl_expr) == len(target_delta)):
        raise ValueError(f"{path}: shape mismatch features={features.shape}, ctrl={ctrl_expr.shape}, tgt={target_delta.shape}")

    finite = np.isfinite(features).all(axis=1) & np.isfinite(ctrl_expr) & np.isfinite(target_delta)
    out: dict[str, np.ndarray] = {
        "features": features[finite],
        "control_expression": np.maximum(0.0, ctrl_expr[finite]),
        "target_delta": target_delta[finite],
        "dropped_nonfinite": np.asarray([int((~finite).sum())], dtype=np.int64),
    }
    for row_key in ("raw_ctrl_expression", "gene_idx", "example_idx", "is_clean_bio"):
        if row_key in keys:
            arr = np.asarray(raw[row_key])
            if len(arr) == len(finite):
                out[row_key] = arr[finite]

    if "is_clean_bio" not in out:
        if "gene_idx" in out and clean_bio_mask_vocab is not None:
            gidx = np.clip(out["gene_idx"].astype(np.int64), 0, len(clean_bio_mask_vocab) - 1)
            out["is_clean_bio"] = clean_bio_mask_vocab[gidx]
        else:
            out["is_clean_bio"] = np.ones((len(out["target_delta"]),), dtype=bool)
    else:
        out["is_clean_bio"] = out["is_clean_bio"].astype(bool)

    for meta_key in ("patient_ids", "cohort_ids", "example_ids", "sample_ids", "split_tags"):
        if meta_key in keys:
            arr = np.asarray(raw[meta_key])
            out[meta_key] = arr[finite] if len(arr) == len(finite) else arr
    return out


def _load_clinical_cohorts_from_manifest(project_root: Path | None, domain_dir: Path) -> set[str] | None:
    cands: list[Path] = []
    if project_root is not None:
        cands.append(project_root / "corpus" / "split_manifest.json")
    cands.append(domain_dir.parent.parent / "split_manifest.json")
    for mp in cands:
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            cohorts_map = m.get("cohorts")
            if isinstance(cohorts_map, dict):
                return {
                    str(cid) for cid, info in cohorts_map.items()
                    if isinstance(info, dict) and bool(info.get("is_clinical", False))
                }
    return None


def _assert_zero_leakage(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray] | None,
    test_data: dict[str, np.ndarray] | None,
    require_disjoint_patients: bool,
    clinical_cohorts: set[str] | None = None,
) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "require_disjoint_patients": require_disjoint_patients,
        "clinical_cohorts_scoped": sorted(clinical_cohorts) if clinical_cohorts is not None else None,
    }
    na_vals = {"", "NA", "nan", "None"}

    def _clean_set(arr: np.ndarray) -> set[str]:
        return {str(x) for x in np.unique(arr) if str(x) not in na_vals}

    def _clinical_patient_set(d: dict[str, np.ndarray]) -> set[str]:
        pids = d["patient_ids"]
        if clinical_cohorts is not None and "cohort_ids" in d and len(d["cohort_ids"]) == len(pids):
            c_mask = np.asarray([str(c) in clinical_cohorts for c in d["cohort_ids"]], dtype=bool)
            return _clean_set(pids[c_mask]) if c_mask.any() else set()
        return _clean_set(pids)

    for id_key in ("example_ids", "sample_ids"):
        present = [
            (nm, _clean_set(d[id_key]))
            for nm, d in (("train", train_data), ("val", val_data), ("test", test_data))
            if d is not None and id_key in d
        ]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                ov = present[i][1] & present[j][1]
                audit[f"{id_key}_{present[i][0]}_vs_{present[j][0]}_overlap"] = len(ov)
                if ov:
                    raise RuntimeError(f"STAGE A1 v3.1 LEAKAGE: {len(ov)} overlapping {id_key} between {present[i][0]} and {present[j][0]}")

    if "cohort_ids" in train_data:
        tr_c = _clean_set(train_data["cohort_ids"])
        va_c = _clean_set(val_data["cohort_ids"]) if val_data is not None and "cohort_ids" in val_data else set()
        audit["train_cohorts"] = sorted(tr_c)
        if test_data is not None and "cohort_ids" in test_data:
            te_c = _clean_set(test_data["cohort_ids"])
            audit["test_cohorts"] = sorted(te_c)
            if "split_tags" in test_data and len(test_data["split_tags"]) == len(test_data["cohort_ids"]):
                loco_mask = np.asarray([str(x).startswith("test_loco") for x in test_data["split_tags"]], dtype=bool)
                loco_c = _clean_set(test_data["cohort_ids"][loco_mask]) if loco_mask.any() else set()
                audit["test_loco_cohorts"] = sorted(loco_c)
                if (loco_c & tr_c) or (loco_c & va_c):
                    raise RuntimeError(f"LOCO LEAKAGE in Stage A1 v3.1: train∩loco={sorted(loco_c & tr_c)}, val∩loco={sorted(loco_c & va_c)}")

    if "patient_ids" in train_data:
        tr_p_all = _clean_set(train_data["patient_ids"])
        tr_p_clin = _clinical_patient_set(train_data)
        for sname, sd in (("val", val_data), ("test", test_data)):
            if sd is None or "patient_ids" not in sd:
                continue
            ov_all = tr_p_all & _clean_set(sd["patient_ids"])
            ov_clin = tr_p_clin & _clinical_patient_set(sd)
            audit[f"all_donor_ids_train_vs_{sname}_overlap"] = len(ov_all)
            audit[f"clinical_patient_ids_train_vs_{sname}_overlap"] = len(ov_clin)
            if ov_clin and require_disjoint_patients:
                raise RuntimeError(f"CLINICAL PATIENT LEAKAGE in Stage A1 v3.1: {len(ov_clin)} overlapping clinical patient_ids train vs {sname}")
    return audit


def _score_subset(ctrl: np.ndarray, target: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    n = len(target)
    if n == 0:
        return {"n_rows": 0, "mse": None, "rmse": None, "mae": None, "pearson": None, "spearman": None, "sign_concordance": None}
    diff = preds - target
    mse = float(np.mean(diff ** 2))
    nz = np.abs(target) > 1e-4
    sign_acc = float(np.mean(np.sign(preds[nz]) == np.sign(target[nz]))) if nz.any() else 0.0
    return {
        "n_rows": int(n), "mse": round(mse, 6), "rmse": round(float(np.sqrt(mse)), 6),
        "mae": round(float(np.mean(np.abs(diff))), 6),
        "pearson": round(safe_pearson(target, preds), 5), "spearman": round(safe_spearman(target, preds), 5),
        "sign_concordance": round(sign_acc, 5),
    }


@torch.no_grad()
def evaluate_decoder(model: ExpressionDecoder, data: dict[str, np.ndarray], device: torch.device, batch_size: int = 8192) -> dict[str, Any]:
    model.eval()
    feats, ctrl, target, bio_mask = data["features"], data["control_expression"], data["target_delta"], data["is_clean_bio"].astype(bool)
    n = len(target)
    preds = np.empty((n,), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        preds[start:end] = model(torch.from_numpy(feats[start:end]).to(device), torch.from_numpy(ctrl[start:end]).to(device)).detach().cpu().numpy().reshape(-1)
    all_m = _score_subset(ctrl, target, preds)
    bio_m = _score_subset(ctrl[bio_mask], target[bio_mask], preds[bio_mask])
    min_recon = float(np.min(ctrl + preds)) if n > 0 else 0.0
    return {
        **all_m,
        "bio_n_rows": bio_m["n_rows"], "bio_mse": bio_m["mse"], "bio_rmse": bio_m["rmse"],
        "bio_pearson": bio_m["pearson"], "bio_spearman": bio_m["spearman"], "bio_sign_concordance": bio_m["sign_concordance"],
        "clean_bio_frac": round(float(np.mean(bio_mask)), 5) if n > 0 else 0.0,
        "min_reconstructed_expr": round(min_recon, 7), "non_negative_invariant_ok": bool(min_recon >= -1e-6),
    }


def train_single_domain(
    domain_dir: Path, decoder_name: str, clean_bio_mask_vocab: np.ndarray | None, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_path, val_path, test_path = domain_dir / "train.npz", domain_dir / "val.npz", domain_dir / "test.npz"
    mean_delta_path, cfg_path = domain_dir / "mean_delta_global.json", domain_dir / "config.json"
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing {train_path}")
    if not mean_delta_path.is_file():
        raise FileNotFoundError(f"Missing train-only {mean_delta_path}")

    in_domain_val, in_domain_test = val_path.is_file(), test_path.is_file()
    if not in_domain_val:
        if not args.allow_cross_domain_val:
            raise FileNotFoundError(f"Missing genuine in-domain val.npz at {val_path} for '{decoder_name}'")
        val_path = domain_dir.parent / "car_clinical_t" / "val.npz"

    domain_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    mean_delta_global = {k.upper(): float(v) for k, v in json.loads(mean_delta_path.read_text(encoding="utf-8")).items()}
    train_data = _load_decoder_npz(train_path, clean_bio_mask_vocab)
    val_data = _load_decoder_npz(val_path, clean_bio_mask_vocab)
    test_data = _load_decoder_npz(test_path, clean_bio_mask_vocab) if in_domain_test else None

    req_disjoint = bool(args.require_disjoint_patients) if args.require_disjoint_patients is not None else ("clinical" in decoder_name.lower())
    project_root = Path(args.project_root) if args.project_root else None
    leak_audit = _assert_zero_leakage(
        train_data, val_data, test_data, require_disjoint_patients=req_disjoint,
        clinical_cohorts=_load_clinical_cohorts_from_manifest(project_root, domain_dir),
    )
    input_dim = int(train_data["features"].shape[1])

    init_dir: Path | None = None
    if args.init_from_decoder:
        init_dir = Path(args.init_from_decoder)
    elif args.init_from_cellgemma_decoders:
        mapped = DEFAULT_PRETRAINED_MAP.get(decoder_name)
        if mapped:
            cand = Path(args.init_from_cellgemma_decoders) / mapped
            if cand.is_dir() and (cand / "model.safetensors").is_file():
                init_dir = cand

    if init_dir is not None and (init_dir / "model.safetensors").is_file():
        model, _, _ = load_expression_decoder(init_dir, device=device)
        if model.input_dim != input_dim:
            raise ValueError(f"Warm-start input_dim={model.input_dim} != {input_dim}")
        hidden_dims = list(model.hidden_dims)
        init_str = str(init_dir)
    else:
        hidden_dims = list(args.hidden_dims) if args.hidden_dims is not None else [int(h) for h in domain_cfg.get("hidden_dims", [32, 32, 32])]
        model = ExpressionDecoder(input_dim=input_dim, hidden_dims=hidden_dims, max_exp_arg=args.max_exp_arg).to(device)
        init_str = None

    train_ds = TensorDataset(
        torch.from_numpy(train_data["features"]),
        torch.from_numpy(train_data["control_expression"]),
        torch.from_numpy(train_data["target_delta"]),
    )
    eff_bs = min(args.batch_size, max(2, len(train_ds) // 2)) if len(train_ds) < args.batch_size else args.batch_size
    train_loader = DataLoader(
        train_ds, batch_size=eff_bs, shuffle=True,
        drop_last=(len(train_ds) > eff_bs) or (len(train_ds) % eff_bs == 1),
        pin_memory=(device.type == "cuda"),
    )

    criterion: nn.Module = nn.SmoothL1Loss(beta=args.huber_beta) if args.loss_type == "huber" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    pre_val = evaluate_decoder(model, val_data, device)
    best_val_mse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad = 0
    history: list[dict[str, Any]] = []

    print(
        f"[A1_v3.1:{decoder_name}] Start | rows(tr/va/te)={len(train_ds)}/{len(val_data['target_delta'])}/"
        f"{len(test_data['target_delta']) if test_data else 0} | init={init_str or f'fresh {hidden_dims}'} | pre_val bio_rho={pre_val['bio_spearman']}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_l, nb = 0.0, 0
        for f_b, c_b, y_b in train_loader:
            if f_b.shape[0] < 2:
                continue
            f_b, c_b, y_b = f_b.to(device, non_blocking=True), c_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True).view(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(f_b, c_b), y_b)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at {decoder_name} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_l += float(loss.item())
            nb += 1
        scheduler.step()
        val_m = evaluate_decoder(model, val_data, device)
        val_key_mse = float(val_m["bio_mse"] if val_m["bio_mse"] is not None else val_m["mse"])
        history.append({
            "epoch": epoch, "train_loss": round(tot_l / max(1, nb), 6),
            "val_mse": val_m["mse"], "val_bio_mse": val_m["bio_mse"],
            "val_spearman": val_m["spearman"], "val_bio_spearman": val_m["bio_spearman"],
        })
        if val_key_mse < best_val_mse - 1e-7:
            best_val_mse = val_key_mse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    tr_m = evaluate_decoder(model, train_data, device)
    va_m = evaluate_decoder(model, val_data, device)
    te_m = evaluate_decoder(model, test_data, device) if test_data is not None else None

    out_dir = Path(args.output_dir) / "decoders" / decoder_name
    save_expression_decoder(
        out_dir, model, mean_delta_global,
        extra_config={
            "decoder_domain": decoder_name, "decoder_name": decoder_name,
            "schema_version": "3.1.0", "gene_vocab_sha256": domain_cfg.get("gene_vocab_sha256", ""),
            "normalization": "log1p_CP10K", "init_from_decoder": init_str,
            "best_epoch": best_epoch, "in_domain_val": in_domain_val, "in_domain_test": in_domain_test,
        },
    )
    reloaded, _, _ = load_expression_decoder(out_dir, device=device)
    rel_va = evaluate_decoder(reloaded, val_data, device)
    assert abs(float(rel_va["mse"]) - float(va_m["mse"])) < 1e-6
    assert rel_va["non_negative_invariant_ok"]

    payload = {
        "schema_version": "3.1.0", "decoder_name": decoder_name, "decoder_dir": str(out_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2), "best_epoch": best_epoch,
        "in_domain_val": in_domain_val, "in_domain_test": in_domain_test,
        "leakage_audit": leak_audit, "pre_train_val": pre_val,
        "train": tr_m, "val": va_m, "test": te_m, "reload_verified": True, "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[A1_v3.1:{decoder_name}] DONE | val all_rho={va_m['spearman']} bio_rho={va_m['bio_spearman']} | "
        f"test all_rho={te_m['spearman'] if te_m else 'N/A'} bio_rho={te_m['bio_spearman'] if te_m else 'N/A'}"
    )
    return payload


def main() -> int:
    args = parse_args()
    assert_rule0_safe_output_dir(args.output_dir)
    set_seed(args.seed)
    device = torch.device(args.device)
    project_root = Path(args.project_root) if args.project_root else None

    vocab_path = Path(args.gene_vocab_json) if args.gene_vocab_json else (project_root / "data" / "processed" / "gene_vocab.json" if project_root else None)
    clean_bio_mask_vocab = None
    if vocab_path and vocab_path.is_file():
        _, _, _, clean_bio_mask_vocab = load_gene_vocab(vocab_path)

    if args.train_all_domains:
        if project_root is None:
            raise ValueError("--train-all-domains requires --project-root.")
        dec_parent = project_root / "corpus" / "decoder"
        summaries = {}
        for d in sorted(dec_parent.iterdir()):
            if d.is_dir() and (d / "train.npz").is_file():
                summaries[d.name] = train_single_domain(d, d.name, clean_bio_mask_vocab, args, device)
        if not summaries:
            raise FileNotFoundError(f"No decoder domains with train.npz found under {dec_parent}")
        out_sum = Path(args.output_dir) / "stage_a1_v3_1_summary.json"
        out_sum.parent.mkdir(parents=True, exist_ok=True)
        out_sum.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    else:
        dom_dir = Path(args.domain_dir) if args.domain_dir else (project_root / "corpus" / "decoder" / args.decoder_name if project_root else None)
        if dom_dir is None or not dom_dir.is_dir():
            raise FileNotFoundError(f"Decoder domain directory not found: {dom_dir}")
        train_single_domain(dom_dir, args.decoder_name, clean_bio_mask_vocab, args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
