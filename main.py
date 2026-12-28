from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
import warnings

import numpy as np
import torch

if __package__:
    from .iqtkg.data import CausalTKGDataset
    from .iqtkg.history import CausalHistoryTracker
    from .iqtkg.metrics import compute_filtered_ranks, full_diagnostic_report
    from .iqtkg.model import IQTKGModel
    from .iqtkg.quantizer import build_semantic_codes
    from .iqtkg.utils import (dataset_digest, group_by_uncertainty, load_checkpoint,
                              permute_depths, save_checkpoint, save_json, seed_everything)
else:
    from iqtkg.data import CausalTKGDataset
    from iqtkg.history import CausalHistoryTracker
    from iqtkg.metrics import compute_filtered_ranks, full_diagnostic_report
    from iqtkg.model import IQTKGModel
    from iqtkg.quantizer import build_semantic_codes
    from iqtkg.utils import (dataset_digest, group_by_uncertainty, load_checkpoint,
                             permute_depths, save_checkpoint, save_json, seed_everything)


DATASET_PRESETS = {
    "ICEWS14": dict(k1=64, k2=64, tau=5., aux_lambda=.3, chunk_size=128, eval_chunk_size=256),
    "ICEWS18": dict(k1=48, k2=48, tau=10., aux_lambda=.3, chunk_size=160, eval_chunk_size=192),
    "ICEWS05-15": dict(k1=96, k2=96, tau=5., aux_lambda=.1, chunk_size=260, eval_chunk_size=260),
    "GDELT": dict(k1=48, k2=96, tau=5., aux_lambda=.1, chunk_size=256, eval_chunk_size=384),
    "YAGO": dict(k1=12, k2=48, tau=5., aux_lambda=.3, chunk_size=256, eval_chunk_size=256),
    "WIKI": dict(k1=24, k2=48, tau=5., aux_lambda=.3, chunk_size=256, eval_chunk_size=256),
}
SHARED = dict(hidden_dim=200, window=7, num_loops=3, test_loops=3, dropout=.2,
              lr=1e-3, weight_decay=1e-5, epochs=30, patience=5)
IMPLEMENTATION_DEFAULTS = dict(relay_dim=64, spec_dim=64, beta=.35, frontier_topk=32,
                               eta0=.85, rho=.25, halt_thresh=.15, halt_kl_thresh=.008,
                               seed=2026)
ABLATIONS = ("full", "no-role", "no-community", "no-both", "random", "fixed-gate",
             "no-gate-uncertainty", "no-iter", "no-relay", "no-history", "no-name",
             "no-estimate", "no-text")
MODEL_KEYS = ("hidden_dim", "relay_dim", "num_loops", "dropout", "frontier_topk",
              "eta0", "rho", "aux_lambda", "ablation")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    ap.add_argument("--dataset", choices=DATASET_PRESETS, help="Required for a new run.")
    ap.add_argument("--data-dir", help="Defaults to data/<dataset>.")
    ap.add_argument("--out-dir", help="A new directory for this seed and setting.")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index or -1 for CPU.")
    ap.add_argument("--checkpoint", help="Evaluate a trusted best.pt without retraining or refitting.")
    ap.add_argument("--resplit", action="store_true", help="Chronological 5:2:3 timestamp split.")
    holdout = ap.add_mutually_exclusive_group()
    holdout.add_argument("--holdout-ids", help="Text file of whitespace-separated training entity IDs.")
    holdout.add_argument("--holdout-ratio", type=float, help="Fraction of training entities to hold out.")
    ap.add_argument("--holdout-seed", type=int, help="Sampling seed independent of the model seed.")
    ap.add_argument("--ablation", choices=ABLATIONS)
    for key, default in {**DATASET_PRESETS["ICEWS14"], **SHARED, **IMPLEMENTATION_DEFAULTS}.items():
        value = "dataset preset" if key in DATASET_PRESETS["ICEWS14"] else str(default)
        source = "provisional" if key in IMPLEMENTATION_DEFAULTS else "default"
        ap.add_argument("--" + key.replace("_", "-"), type=type(default), help=f"{source} {value}")
    ap.add_argument("--audit-depths", action="store_true", default=False,
                    help="Re-evaluate each fixed depth on the same frozen model.")
    ap.add_argument("--permutations", type=int, default=1000, help="Number of permutations for --audit-depths.")
    ap.add_argument("--timing", action="store_true", default=False,
                    help="Synchronized CUDA test latency at batch size one.")
    ap.add_argument("--validation-only", action="store_true", default=False,
                    help="Score validation only, without computing test predictions or metrics.")
    arg = ap.parse_args(argv)
    if hasattr(arg, "holdout_ratio") != hasattr(arg, "holdout_seed"):
        ap.error("specify --holdout-ratio and --holdout-seed together")
    if hasattr(arg, "checkpoint") and (hasattr(arg, "holdout_ids") or hasattr(arg, "holdout_ratio")):
        ap.error("evaluation uses the held-out IDs saved in the checkpoint")
    if arg.validation_only and (arg.audit_depths or arg.timing):
        ap.error("--audit-depths and --timing are for final evaluation")
    if not hasattr(arg, "dataset") and not hasattr(arg, "checkpoint"):
        ap.error("specify --dataset for training or --checkpoint for evaluation")
    return arg


def resolve_config(cli, checkpoint=None):
    options = vars(cli).copy()
    for key in ("data_dir", "out_dir", "gpu", "checkpoint", "validation_only"):
        options.pop(key, None)
    if checkpoint is None:
        cfg = {**DATASET_PRESETS[cli.dataset], **SHARED, **IMPLEMENTATION_DEFAULTS,
               "resplit": False, "ablation": "full", "holdout_ids": [],
               "holdout_ratio": None, "holdout_seed": None, **options}
        if "test_loops" not in options:
            cfg["test_loops"] = cfg["num_loops"]
        if "holdout_ids" in options:
            ids = Path(cli.holdout_ids).read_text(encoding="utf-8").split()
            if not ids:
                raise ValueError("Empty --holdout-ids file")
            cfg["holdout_ids"] = sorted(int(i) for i in ids)
            if len(set(cfg["holdout_ids"])) != len(ids):
                raise ValueError("Duplicate held-out entity ID")
        if cfg["ablation"] == "no-role":
            cfg["beta"] = 0.
        if cfg["ablation"] in ("no-estimate", "no-text"):
            cfg["tau"] = 0.
        if cfg["ablation"] == "no-iter":
            cfg["num_loops"] = cfg["test_loops"] = 0
    else:
        cfg = checkpoint["args"].copy()
        allowed = {"test_loops", "eval_chunk_size", "halt_thresh", "halt_kl_thresh",
                   "audit_depths", "timing", "permutations"}
        for key, value in options.items():
            if key not in allowed and value != cfg[key]:
                raise ValueError(f"Cannot override checkpoint field {key}")
            cfg[key] = value
    a = argparse.Namespace(**cfg)
    positive = ("hidden_dim", "relay_dim", "window", "frontier_topk", "spec_dim", "epochs",
                "patience", "k1", "k2", "chunk_size", "eval_chunk_size", "lr", "permutations")
    if any(getattr(a, key) <= 0 for key in positive) or not 2 <= a.relay_dim < a.hidden_dim:
        raise ValueError(f"{positive} must be positive and 2 <= relay_dim < hidden_dim")
    if any(isinstance(v, float) and not math.isfinite(v) for v in cfg.values()):
        raise ValueError("All configuration values must be finite")
    if min(a.test_loops, a.num_loops, a.tau, a.beta, a.halt_kl_thresh, a.weight_decay) < 0:
        raise ValueError("Negative depth, smoothing, KL tolerance or decay")
    if getattr(a, "holdout_ratio", None) is not None:
        if not 0 < a.holdout_ratio < 1 or a.holdout_seed < 0:
            raise ValueError("Use 0 < holdout_ratio < 1 and a nonnegative holdout_seed")
    if a.halt_thresh >= .2:
        warnings.warn("With tau_u >= .2 every query in [0,.2) exits at depth zero.")
    if not (0 <= a.aux_lambda <= 1 and 0 <= a.dropout < 1 and 0 < a.eta0 <= 1
            and 0 <= a.halt_thresh <= 1 and 0 <= a.seed < 2**32):
        raise ValueError("Invalid loss weight, dropout, eta0, uncertainty threshold or seed")
    if a.ablation == "no-iter" and a.test_loops:
        raise ValueError("The no-iter variant requires test_loops=0")
    return a


def new_tracker(dataset, device, window):
    return CausalHistoryTracker(dataset.num_entities, dataset.num_directed_relations,
                                device=device, local_window=window, loop_window=window)


@torch.no_grad()
def evaluate_split(model, dataset, prior_snapshots, eval_snapshots, tags, device, *,
                   window=7, num_loops=3, halt_mode="early_halt",
                   halt_uncertainty_thresh=.15, halt_kl_thresh=.008,
                   chunk_size=256, online_timing=False):
    if online_timing and device.type != "cuda":
        raise ValueError("Synchronized timing requires CUDA")
    model.eval()
    tracker = new_tracker(dataset, device, window)
    for snap in prior_snapshots:
        tracker.observe_triples(snap.timestamp, snap.directed_triples)
    raw, filtered, depths, uncertainties = [], [], [], []
    edges, total_time = 0, 0.
    for snap in eval_snapshots:
        tri = snap.directed_triples
        prepared = model.prepare_timestamp(snap.timestamp, tracker)
        filters = None
        batch = 1 if online_timing else max(chunk_size, 32_000_000 // dataset.num_entities)
        for offset in range(0, len(tri), batch):
            rows = tri[offset:offset + batch]
            sub, rel = torch.as_tensor(rows[:, :2], device=device, dtype=torch.long).unbind(1)
            opts = dict(num_loops=num_loops, halt_mode=halt_mode,
                        halt_uncertainty_thresh=halt_uncertainty_thresh,
                        halt_kl_thresh=halt_kl_thresh, chunk_size=chunk_size, prepared=prepared)
            if online_timing:
                if not raw:
                    model.forward_timestamp(snap.timestamp, sub, rel, tracker, **opts)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
            pred = model.forward_timestamp(snap.timestamp, sub, rel, tracker, **opts)
            if online_timing:
                torch.cuda.synchronize(device)
                total_time += time.perf_counter() - started
            if filters is None:
                filters = dataset.same_time_filters[snap.timestamp]
            r, f = compute_filtered_ranks(pred["final_logits"], rows, filters)
            raw.append(r)
            filtered.append(f)
            depths.append(pred["query_depths"].cpu().numpy())
            uncertainties.append(pred["initial_uncertainty"].cpu().numpy())
            edges += int(pred["active_edge_ops"])
            del pred
        del opts, prepared
        tracker.observe_triples(snap.timestamp, tri)
    raw, filtered = np.concatenate(raw), np.concatenate(filtered)
    depth, u = np.concatenate(depths), np.concatenate(uncertainties)
    if np.any((depth < 0) | (depth > num_loops)):
        raise RuntimeError("Invalid refinement depth")
    if not (np.isfinite(u).all() and np.all((u >= 0) & (u <= 1))):
        raise RuntimeError("Invalid uncertainty")
    if halt_mode == "fixed" and (depth != num_loops).any():
        raise RuntimeError("Fixed-depth evaluation halted early")
    if halt_mode == "early_halt" and num_loops and np.any((depth == 0) != (u <= halt_uncertainty_thresh)):
        raise RuntimeError("Unexpected initial stopping decision")
    return dict(metrics=full_diagnostic_report(filtered, raw, tags), raw_ranks=raw,
                filtered_ranks=filtered, depths=depth, initial_uncertainty=u,
                active_edge_ops=edges, mean_depth=float(depth.mean()),
                online_ms_per_query=(1000 * total_time / len(depth)) if online_timing else None)


def inference_options(a):
    return dict(window=a.window, num_loops=a.test_loops,
                halt_uncertainty_thresh=a.halt_thresh, halt_kl_thresh=a.halt_kl_thresh,
                chunk_size=a.eval_chunk_size)


def train_epoch(model, dataset, device, optimizer, a):
    model.train()
    tracker = new_tracker(dataset, device, a.window)
    loss_sum, count = 0., 0
    for snap in dataset.train_snapshots:
        tri = snap.directed_triples
        sub, rel, obj = torch.as_tensor(tri, device=device, dtype=torch.long).unbind(1)
        optimizer.zero_grad(set_to_none=True)
        loss = model.forward_and_backward_timestamp(
            snap.timestamp, sub, rel, obj, tracker, chunk_size=a.chunk_size)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at timestamp {snap.timestamp}")
        optimizer.step()
        loss_sum += loss * len(tri)
        count += len(tri)
        tracker.observe_triples(snap.timestamp, tri)
    return loss_sum / count


def fit(model, dataset, pack, a, device, output, digest):
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    best, best_epoch, log = -math.inf, 0, []
    for epoch in range(1, a.epochs + 1):
        loss = train_epoch(model, dataset, device, optimizer, a)
        val = evaluate_split(model, dataset, dataset.train_snapshots, dataset.valid_snapshots,
                             dataset.valid_tags, device, **inference_options(a))
        score = val["metrics"]["overall"]["mrr"]
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite validation MRR")
        if score > best:
            best, best_epoch = score, epoch
            save_checkpoint(output / "best.pt", dict(
                state_dict=model.state_dict(), model_kwargs={k: vars(a)[k] for k in MODEL_KEYS},
                num_entities=dataset.num_entities, num_directed_relations=dataset.num_directed_relations,
                entity_names=dataset.entity_names, relation_names=dataset.relation_names,
                args=vars(a), code_pack=pack, epoch=epoch, valid_mrr=score, digest=digest))
        log.append(dict(epoch=epoch, train_loss=loss, valid_mrr=score, best_epoch=best_epoch))
        save_json(output / "train.json", log)
        print(f"Epoch {epoch}  loss={loss:.6f}  val MRR={100*score:.4f}%  best={best_epoch}",
              flush=True)
        if epoch - best_epoch >= a.patience:
            break
    return load_checkpoint(output / "best.pt")


def summarize(result, tags):
    summary = dict(result["metrics"])
    for key in ("mean_depth", "active_edge_ops", "online_ms_per_query"):
        summary[key] = result[key]
    for key, mask in (("novel", tags["reasoning_stratum"] == 2),
                      ("emerging", tags["train_freq_stratum"] == 0)):
        summary[f"{key}_mean_depth"] = float(result["depths"][mask].mean()) if mask.any() else None
    return summary


def evaluate_checkpoint(model, dataset, a, device, output, digest):
    shared = (model, dataset, dataset.train_snapshots + dataset.valid_snapshots,
              dataset.test_snapshots, dataset.test_tags, device)
    opts = dict(**inference_options(a), online_timing=a.timing)
    test = evaluate_split(*shared, **opts)
    u, depth = test["initial_uncertainty"], test["depths"]
    scores = {"adaptive": summarize(test, dataset.test_tags)}
    ranks = {"adaptive": test["filtered_ranks"]}
    query = np.concatenate([np.column_stack((np.full(len(s.directed_triples), s.timestamp),
                                             s.directed_triples)) for s in dataset.test_snapshots])
    data = dict(query=query, u=u, depth=depth, raw=test["raw_ranks"], **dataset.test_tags,
                digest=np.asarray(digest))
    if a.audit_depths:
        by_depth = []
        for k in range(a.test_loops + 1):
            opts.update(num_loops=k, halt_mode="fixed")
            fixed = evaluate_split(*shared, **opts)
            np.testing.assert_allclose(fixed["initial_uncertainty"], u, rtol=1e-5, atol=2e-6)
            scores[f"fixed_{k}"] = summarize(fixed, dataset.test_tags)
            ranks[f"fixed_{k}"] = fixed["filtered_ranks"]
            by_depth.append(fixed["filtered_ranks"])
        matrix = np.stack(by_depth)
        chosen = matrix[depth, np.arange(len(depth))]
        discrepancies = int(np.count_nonzero(chosen != ranks["adaptive"]))
        scores["selected_depth_rank_discrepancies"] = discrepancies
        if discrepancies:
            warnings.warn(f"{discrepancies} selected-depth ranks differ. Inspect queries.npz.")
        scores["permuted"] = permute_depths(matrix, depth, a.seed, a.permutations)
        if a.timing:
            baseline = scores[f"fixed_{a.test_loops}"]["online_ms_per_query"]
            for strategy in ranks:
                scores[strategy]["speedup"] = baseline / scores[strategy]["online_ms_per_query"]
    scores["uncertainty_intervals"] = group_by_uncertainty(u, depth, ranks)
    np.savez_compressed(output / "queries.npz", **data, **ranks)
    return scores


def main(argv=None):
    cli = parse_args(argv)
    checkpoint = load_checkpoint(cli.checkpoint) if hasattr(cli, "checkpoint") else None
    a = resolve_config(cli, checkpoint)
    device = torch.device(f"cuda:{cli.gpu}" if cli.gpu >= 0 and torch.cuda.is_available() else "cpu")
    if cli.timing and device.type != "cuda":
        raise ValueError("--timing requires a CUDA device")
    if cli.gpu < -1 or (device.type == "cuda" and cli.gpu >= torch.cuda.device_count()):
        raise ValueError("Invalid device index")
    if cli.gpu >= 0 and device.type != "cuda":
        warnings.warn("CUDA unavailable, using CPU.")
    data_dir = Path(getattr(cli, "data_dir", Path("data") / a.dataset))
    tag = "eval" if checkpoint else "train"
    default = Path("outputs") / a.dataset / a.ablation / f"{tag}_seed_{a.seed}"
    output = Path(getattr(cli, "out_dir", default))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new --out-dir to preserve {output}")
    seed_everything(a.seed)
    if checkpoint is None and a.holdout_ratio is not None:
        dataset = CausalTKGDataset(data_dir, resplit=a.resplit, holdout_ratio=a.holdout_ratio,
                                   holdout_seed=a.holdout_seed)
        a.holdout_ids = np.flatnonzero(dataset.holdout_mask).tolist()
    else:
        dataset = CausalTKGDataset(data_dir, resplit=a.resplit, holdout_ids=a.holdout_ids)
    digest = dataset_digest(dataset)
    if checkpoint:
        if checkpoint["digest"] != digest:
            raise ValueError("Dataset, split or ID mapping differs from the original run")
        pack = checkpoint["code_pack"]
    else:
        pack = build_semantic_codes(
            dataset.entity_names, dataset.num_relations, dataset.train_quads,
            k1=a.k1, k2=a.k2, tau=a.tau, beta=a.beta, spec_dim=a.spec_dim, seed=a.seed,
            use_names=a.ablation not in ("no-estimate", "no-text"), random_codes=a.ablation == "random")
    np.testing.assert_array_equal(pack["train_freq"], dataset.train_entity_freq)
    seed_everything(a.seed)
    kwargs = {k: vars(a)[k] for k in MODEL_KEYS}
    model = IQTKGModel(dataset.num_entities, dataset.num_directed_relations, pack, **kwargs).to(device)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "config.json", vars(a))
    if a.holdout_ids:
        np.savetxt(output / "holdout_ids.txt", a.holdout_ids, fmt="%d")
    print(f"{a.dataset}  seed={a.seed}  device={device}  output={output}  "
          f"tau_u={a.halt_thresh}  tau_KL={a.halt_kl_thresh}", flush=True)
    if checkpoint is None:
        checkpoint = fit(model, dataset, pack, a, device, output, digest)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    selected = inference_options(argparse.Namespace(**checkpoint["args"]))
    current = inference_options(a)
    summary = dict(config=vars(a), digest=digest, best_epoch=checkpoint["epoch"],
                   valid_mrr=checkpoint["valid_mrr"], selection_inference=selected,
                   evaluation_inference=current, evaluation_valid_mrr=checkpoint["valid_mrr"],
                   holdout_count=len(a.holdout_ids), isolated_count=int(dataset.isolated_by_holdout.sum()))
    if cli.validation_only or current != selected:
        validation = evaluate_split(model, dataset, dataset.train_snapshots, dataset.valid_snapshots,
                                    dataset.valid_tags, device, **current)
        scores = summarize(validation, dataset.valid_tags)
        summary["evaluation_valid_mrr"] = scores["overall"]["mrr"]
        save_json(output / "validation.json", dict(summary, scores=scores))
        print(f"Validation MRR={100 * scores['overall']['mrr']:.4f}%  depth={scores['mean_depth']:.4f}")
        if cli.validation_only:
            return
    scores = evaluate_checkpoint(model, dataset, a, device, output, digest)
    summary["scores"] = scores
    if cli.timing:
        summary["timing_scope"] = "CUDA batch 1, synchronized, excludes timestamp preparation and ranking"
    save_json(output / "results.json", summary)
    ov = scores["adaptive"]["overall"]
    print(f"Test  MRR={100*ov['mrr']:.4f}%  Hits@1={100*ov['hits1']:.4f}%  "
          f"Hits@3={100*ov['hits3']:.4f}%  Hits@10={100*ov['hits10']:.4f}%")


if __name__ == "__main__":
    main()
