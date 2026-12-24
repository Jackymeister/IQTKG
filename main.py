#!/usr/bin/env python3
"""Main training and evaluation entrypoint for IQTKG."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from iqtkg.data import CausalTKGDataset, TimestampSnapshot
from iqtkg.history import CausalHistoryTracker
from iqtkg.metrics import compute_filtered_ranks, full_diagnostic_report
from iqtkg.model import IQTKGModel
from iqtkg.quantizer import build_semantic_codes
from iqtkg.utils import average_state_dicts, load_checkpoint, save_checkpoint, save_json, seed_everything


# Dataset-specific hyperparameters reported in Table 5 of the paper
DATASET_PRESETS: Dict[str, Dict[str, object]] = {
    "ICEWS14": {"k1": 64, "k2": 64, "tau": 5.0, "aux_lambda": 0.3, "chunk_size": 128, "eval_chunk_size": 256},
    "ICEWS18": {"k1": 48, "k2": 48, "tau": 10.0, "aux_lambda": 0.3, "chunk_size": 160, "eval_chunk_size": 192},
    "ICEWS05-15": {"k1": 96, "k2": 96, "tau": 5.0, "aux_lambda": 0.1, "chunk_size": 260, "eval_chunk_size": 260},
    "GDELT": {"k1": 48, "k2": 96, "tau": 5.0, "aux_lambda": 0.1, "chunk_size": 256, "eval_chunk_size": 384},
    "YAGO": {"k1": 12, "k2": 48, "tau": 5.0, "aux_lambda": 0.3, "chunk_size": 256, "eval_chunk_size": 256},
    "WIKI": {"k1": 24, "k2": 48, "tau": 5.0, "aux_lambda": 0.3, "chunk_size": 256, "eval_chunk_size": 256},
}


@torch.no_grad()
def evaluate_split(
    model: IQTKGModel,
    dataset: CausalTKGDataset,
    prior_snapshots: List[TimestampSnapshot],
    eval_snapshots: List[TimestampSnapshot],
    tags: Dict[str, np.ndarray],
    device: torch.device,
    window: int = 7,
    num_loops: int = 3,
    halt_mode: str = "early_halt",
    halt_thresh: float = 0.22,
    halt_kl_thresh: float = 0.008,
    chunk_size: int = 256,
) -> Dict[str, object]:
    """Run strictly causal (< t) evaluation across chronological snapshots."""
    model.eval()
    tracker = CausalHistoryTracker(
        dataset.num_entities,
        dataset.num_directed_relations,
        device=device,
        local_window=window,
        loop_window=window,
    )
    for snap in prior_snapshots:
        tracker.observe_triples(snap.timestamp, snap.directed_triples)

    raw_list: List[np.ndarray] = []
    filt_list: List[np.ndarray] = []
    depth_list: List[np.ndarray] = []

    for snap in eval_snapshots:
        tri = snap.directed_triples
        q_sub = torch.as_tensor(tri[:, 0], dtype=torch.long, device=device)
        q_rel = torch.as_tensor(tri[:, 1], dtype=torch.long, device=device)
        out = model.forward_timestamp(
            query_time=snap.timestamp,
            q_sub=q_sub,
            q_rel=q_rel,
            tracker=tracker,
            num_loops=num_loops,
            halt_mode=halt_mode,
            halt_uncertainty_thresh=halt_thresh,
            halt_kl_thresh=halt_kl_thresh,
            chunk_size=chunk_size,
        )
        raw_r, filt_r = compute_filtered_ranks(
            out["final_logits"], tri, dataset.same_time_filters[snap.timestamp]
        )
        raw_list.append(raw_r)
        filt_list.append(filt_r)
        depth_list.append(out["query_depths"].detach().cpu().numpy())
        tracker.observe_triples(snap.timestamp, tri)

    raw_ranks = np.concatenate(raw_list, axis=0)
    filt_ranks = np.concatenate(filt_list, axis=0)
    depths = np.concatenate(depth_list, axis=0)
    metrics = full_diagnostic_report(filt_ranks, raw_ranks, tags)
    return {
        "metrics": metrics,
        "mean_depth": float(depths.mean()),
        "filtered_ranks": filt_ranks,
        "raw_ranks": raw_ranks,
        "depths": depths,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train and evaluate IQTKG on a TKG benchmark.")
    ap.add_argument("--dataset", type=str, required=True, choices=list(DATASET_PRESETS.keys()))
    ap.add_argument("--data-dir", type=str, default=None, help="Path to dataset folder (default: data/<dataset>).")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory (default: outputs/<dataset>).")
    ap.add_argument("--k1", type=int, default=None, help="Role codebook size K1 (defaults to paper Table 5).")
    ap.add_argument("--k2", type=int, default=None, help="Community codebook size K2 (defaults to paper Table 5).")
    ap.add_argument("--tau", type=float, default=None, help="Lexical profile blending strength tau.")
    ap.add_argument("--beta", type=float, default=0.35, help="Role residual weight beta in community clustering.")
    ap.add_argument("--aux-lambda", type=float, default=None, help="Auxiliary structural loss weight lambda.")
    ap.add_argument("--hidden-dim", type=int, default=200, help="Entity and relation embedding dimension d.")
    ap.add_argument("--relay-dim", type=int, default=64, help="Iterative relay state dimension d_l.")
    ap.add_argument("--window", type=int, default=7, help="Historical snapshot window W.")
    ap.add_argument("--num-loops", type=int, default=3, help="Number of iterative relay steps R_train = R_test.")
    ap.add_argument("--dropout", type=float, default=0.2, help="Dropout rate.")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW.")
    ap.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay for AdamW.")
    ap.add_argument("--epochs", type=int, default=30, help="Maximum training epochs.")
    ap.add_argument("--patience", type=int, default=5, help="Early stopping patience on validation MRR.")
    ap.add_argument("--halt-thresh", type=float, default=0.22, help="Uncertainty stopping threshold tau_u.")
    ap.add_argument("--halt-kl-thresh", type=float, default=0.008, help="KL convergence threshold tau_KL.")
    ap.add_argument("--chunk-size", type=int, default=None, help="Training query chunk size per timestamp.")
    ap.add_argument("--eval-chunk-size", type=int, default=None, help="Evaluation query chunk size per timestamp.")
    ap.add_argument("--seed", type=int, default=2026, help="Random seed.")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (-1 for CPU).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    preset = DATASET_PRESETS[args.dataset]

    k1 = int(preset["k1"]) if args.k1 is None else int(args.k1)
    k2 = int(preset["k2"]) if args.k2 is None else int(args.k2)
    tau = float(preset["tau"]) if args.tau is None else float(args.tau)
    aux_lambda = float(preset["aux_lambda"]) if args.aux_lambda is None else float(args.aux_lambda)
    chunk_size = int(preset["chunk_size"]) if args.chunk_size is None else int(args.chunk_size)
    eval_chunk_size = int(preset["eval_chunk_size"]) if args.eval_chunk_size is None else int(args.eval_chunk_size)

    data_dir = Path(args.data_dir) if args.data_dir is not None else Path("data") / args.dataset
    out_dir = Path(args.out_dir) if args.out_dir is not None else Path("outputs") / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}" if (args.gpu >= 0 and torch.cuda.is_available()) else "cpu")
    seed_everything(args.seed)

    dataset = CausalTKGDataset(data_dir=data_dir)
    code_pack = build_semantic_codes(
        entity_names=dataset.entity_names,
        num_relations=dataset.num_relations,
        train_quads=dataset.train_quads,
        k1=k1,
        k2=k2,
        tau=tau,
        beta=args.beta,
        seed=args.seed,
    )

    seed_everything(args.seed)
    model = IQTKGModel(
        num_entities=dataset.num_entities,
        num_directed_relations=dataset.num_directed_relations,
        code_pack=code_pack,
        hidden_dim=args.hidden_dim,
        relay_dim=args.relay_dim,
        num_loops=args.num_loops,
        aux_lambda=aux_lambda,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[IQTKG] dataset={args.dataset} device={device} N={dataset.num_entities} R={dataset.num_relations} "
        f"K1={k1} K2={k2} tau={tau} lambda={aux_lambda} params={n_params / 1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=1e-4)

    best_val_mrr = -1.0
    best_epoch = 0
    no_improve = 0
    top3_meta: List[Tuple[float, int, str]] = []
    best_ckpt = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tracker = CausalHistoryTracker(
            dataset.num_entities,
            dataset.num_directed_relations,
            device=device,
            local_window=args.window,
            loop_window=args.window,
        )
        snap0 = dataset.train_snapshots[0]
        tracker.observe_triples(snap0.timestamp, snap0.directed_triples)

        loss_sum = 0.0
        n_queries = 0
        for s_idx, snap in enumerate(dataset.train_snapshots[1:], start=1):
            fwd = snap.forward_triples
            if len(fwd) > 0:
                inv = np.stack([fwd[:, 2], fwd[:, 1] + dataset.num_relations, fwd[:, 0]], axis=1)
                for tri in (fwd, inv):
                    q_sub = torch.as_tensor(tri[:, 0], dtype=torch.long, device=device)
                    q_rel = torch.as_tensor(tri[:, 1], dtype=torch.long, device=device)
                    q_obj = torch.as_tensor(tri[:, 2], dtype=torch.long, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss_val = model.forward_and_backward_timestamp(
                        query_time=snap.timestamp,
                        q_sub=q_sub,
                        q_rel=q_rel,
                        q_obj=q_obj,
                        tracker=tracker,
                        chunk_size=chunk_size,
                    )
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    loss_sum += loss_val * len(tri)
                    n_queries += len(tri)
            tracker.observe_triples(snap.timestamp, snap.directed_triples)
            if device.type == "cuda" and s_idx % 25 == 0:
                torch.cuda.empty_cache()

        scheduler.step()
        del tracker
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        val_res = evaluate_split(
            model=model,
            dataset=dataset,
            prior_snapshots=dataset.train_snapshots,
            eval_snapshots=dataset.valid_snapshots,
            tags=dataset.valid_tags,
            device=device,
            window=args.window,
            num_loops=args.num_loops,
            halt_mode="early_halt",
            halt_thresh=args.halt_thresh,
            halt_kl_thresh=args.halt_kl_thresh,
            chunk_size=eval_chunk_size,
        )
        val_mrr = val_res["metrics"]["overall"]["mrr"]
        val_h1 = val_res["metrics"]["overall"]["hits1"]
        if val_mrr > best_val_mrr + 1e-6:
            best_val_mrr = val_mrr
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(best_ckpt, model.state_dict())
        else:
            no_improve += 1

        ep_fn = f"top_ep{epoch}.pt"
        if len(top3_meta) < 3 or val_mrr > min(x[0] for x in top3_meta):
            save_checkpoint(out_dir / ep_fn, model.state_dict())
            top3_meta.append((float(val_mrr), int(epoch), ep_fn))
            top3_meta.sort(key=lambda x: x[0], reverse=True)
            while len(top3_meta) > 3:
                _, _, old_fn = top3_meta.pop()
                old_p = out_dir / old_fn
                if old_p.exists():
                    old_p.unlink()

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] ({time.perf_counter() - ep_t0:.1f}s) "
            f"loss={loss_sum / max(n_queries, 1):.4f} "
            f"val_MRR={100.0 * val_mrr:.2f}% val_H@1={100.0 * val_h1:.2f}% "
            f"best={100.0 * best_val_mrr:.2f}%@ep{best_epoch} pat={no_improve}/{args.patience}",
            flush=True,
        )
        if no_improve >= args.patience:
            break

    # Validation-selected checkpoint averaging (Top-3 SWA)
    final_sd = load_checkpoint(best_ckpt, map_location=str(device))
    top_paths = [out_dir / fn for _, _, fn in top3_meta if (out_dir / fn).exists()]
    if len(top_paths) >= 2:
        swa_sd = average_state_dicts(top_paths, map_location=str(device))
        model.load_state_dict(swa_sd)
        swa_val = evaluate_split(
            model=model,
            dataset=dataset,
            prior_snapshots=dataset.train_snapshots,
            eval_snapshots=dataset.valid_snapshots,
            tags=dataset.valid_tags,
            device=device,
            window=args.window,
            num_loops=args.num_loops,
            halt_mode="early_halt",
            halt_thresh=args.halt_thresh,
            halt_kl_thresh=args.halt_kl_thresh,
            chunk_size=eval_chunk_size,
        )
        if swa_val["metrics"]["overall"]["mrr"] > best_val_mrr:
            final_sd = swa_sd
            save_checkpoint(best_ckpt, swa_sd)

    for _, _, fn in top3_meta:
        p = out_dir / fn
        if p.exists():
            p.unlink()

    model.load_state_dict(final_sd)
    test_res = evaluate_split(
        model=model,
        dataset=dataset,
        prior_snapshots=dataset.train_snapshots + dataset.valid_snapshots,
        eval_snapshots=dataset.test_snapshots,
        tags=dataset.test_tags,
        device=device,
        window=args.window,
        num_loops=args.num_loops,
        halt_mode="early_halt",
        halt_thresh=args.halt_thresh,
        halt_kl_thresh=args.halt_kl_thresh,
        chunk_size=eval_chunk_size,
    )
    ov = test_res["metrics"]["overall"]
    nov = test_res["metrics"]["by_reasoning_difficulty"]["novel_pair"]
    emg = test_res["metrics"]["by_train_frequency"]["emerging"]

    summary = {
        "dataset": args.dataset,
        "hyperparameters": {
            "k1": k1, "k2": k2, "tau": tau, "beta": args.beta, "aux_lambda": aux_lambda,
            "hidden_dim": args.hidden_dim, "relay_dim": args.relay_dim, "window": args.window,
            "num_loops": args.num_loops, "dropout": args.dropout, "lr": args.lr,
            "weight_decay": args.weight_decay, "seed": args.seed,
        },
        "best_epoch": best_epoch,
        "test_overall": {
            "mrr": round(100.0 * ov["mrr"], 2),
            "hits1": round(100.0 * ov["hits1"], 2),
            "hits3": round(100.0 * ov["hits3"], 2),
            "hits10": round(100.0 * ov["hits10"], 2),
        },
        "test_novel_mrr": round(100.0 * nov["mrr"], 2),
        "test_emerging_mrr": round(100.0 * emg["mrr"], 2),
        "mean_inference_depth": round(test_res["mean_depth"], 2),
    }
    save_json(out_dir / "results.json", summary)
    print(
        f"\n[Test | {args.dataset}] MRR={summary['test_overall']['mrr']:.2f}% "
        f"Hits@1={summary['test_overall']['hits1']:.2f}% "
        f"Hits@3={summary['test_overall']['hits3']:.2f}% "
        f"Hits@10={summary['test_overall']['hits10']:.2f}% | "
        f"Novel={summary['test_novel_mrr']:.2f}% Emerging={summary['test_emerging_mrr']:.2f}% "
        f"MeanDepth={summary['mean_inference_depth']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
