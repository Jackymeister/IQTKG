#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import torch

from iqtkg.data import CausalTKGDataset, TimestampSnapshot
from iqtkg.history import CausalHistoryTracker
from iqtkg.metrics import compute_filtered_ranks, full_diagnostic_report
from iqtkg.model import IQTKGModel
from iqtkg.quantizer import build_semantic_codes
from iqtkg.utils import load_checkpoint, save_checkpoint, save_json, seed_everything


DATASET_CONFIG: Dict[str, Dict[str, float | int]] = {
    "ICEWS14": {"k1": 64, "k2": 64, "smoothing": 5.0, "aux_lambda": 0.3},
    "ICEWS18": {"k1": 48, "k2": 48, "smoothing": 10.0, "aux_lambda": 0.3},
    "ICEWS05-15": {"k1": 96, "k2": 96, "smoothing": 5.0, "aux_lambda": 0.1},
    "GDELT": {"k1": 48, "k2": 96, "smoothing": 5.0, "aux_lambda": 0.1},
    "YAGO": {"k1": 12, "k2": 48, "smoothing": 5.0, "aux_lambda": 0.3},
    "WIKI": {"k1": 24, "k2": 48, "smoothing": 5.0, "aux_lambda": 0.3},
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
    chunk_size: int = 256,
) -> Dict[str, object]:
    model.eval()
    tracker = CausalHistoryTracker(
        dataset.num_entities,
        dataset.num_directed_relations,
        device=device,
        window=window,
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
            adaptive_stop=True,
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
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True, choices=list(DATASET_CONFIG.keys()))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--hidden-dim", type=int, default=200)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--num-loops", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]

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
        k1=int(cfg["k1"]),
        k2=int(cfg["k2"]),
        smoothing=float(cfg["smoothing"]),
        seed=args.seed,
    )

    seed_everything(args.seed)
    model = IQTKGModel(
        num_entities=dataset.num_entities,
        num_directed_relations=dataset.num_directed_relations,
        code_pack=code_pack,
        hidden_dim=args.hidden_dim,
        num_loops=args.num_loops,
        aux_lambda=float(cfg["aux_lambda"]),
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[IQTKG] dataset={args.dataset} device={device} "
        f"N={dataset.num_entities} R={dataset.num_relations} params={n_params / 1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_mrr = -1.0
    best_epoch = 0
    no_improve = 0
    best_ckpt = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tracker = CausalHistoryTracker(
            dataset.num_entities,
            dataset.num_directed_relations,
            device=device,
            window=args.window,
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
                        chunk_size=args.chunk_size,
                    )
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    loss_sum += loss_val * len(tri)
                    n_queries += len(tri)
            tracker.observe_triples(snap.timestamp, snap.directed_triples)
            if device.type == "cuda" and s_idx % 25 == 0:
                torch.cuda.empty_cache()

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
            chunk_size=args.chunk_size,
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

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] ({time.perf_counter() - ep_t0:.1f}s) "
            f"loss={loss_sum / max(n_queries, 1):.4f} "
            f"val_MRR={100.0 * val_mrr:.2f}% val_H@1={100.0 * val_h1:.2f}% "
            f"best={100.0 * best_val_mrr:.2f}%@ep{best_epoch} pat={no_improve}/{args.patience}",
            flush=True,
        )
        if no_improve >= args.patience:
            break

    model.load_state_dict(load_checkpoint(best_ckpt, map_location=str(device)))
    test_res = evaluate_split(
        model=model,
        dataset=dataset,
        prior_snapshots=dataset.train_snapshots + dataset.valid_snapshots,
        eval_snapshots=dataset.test_snapshots,
        tags=dataset.test_tags,
        device=device,
        window=args.window,
        num_loops=args.num_loops,
        chunk_size=args.chunk_size,
    )
    ov = test_res["metrics"]["overall"]
    nov = test_res["metrics"]["by_reasoning_difficulty"]["novel_pair"]
    emg = test_res["metrics"]["by_train_frequency"]["emerging"]

    summary = {
        "dataset": args.dataset,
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
