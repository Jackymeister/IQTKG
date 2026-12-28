from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import unicodedata
import warnings

import numpy as np
import torch

from iqtkg.data import CausalTKGDataset
from iqtkg.model import IQTKGModel
from iqtkg.quantizer import transfer_semantic_codes
from iqtkg.utils import dataset_digest, group_by_uncertainty, load_checkpoint, save_json, seed_everything


def _relation_key(name):
    text = unicodedata.normalize("NFKC", name).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def relation_rows(source_names, target_names):
    exact, normalized = defaultdict(list), defaultdict(list)
    for i, name in enumerate(source_names):
        exact[name].append(i)
        key = _relation_key(name)
        if key:
            normalized[key].append(i)
    forward = np.full(len(target_names), -1, dtype=np.int64)
    for j, name in enumerate(target_names):
        candidates = exact.get(name) or normalized.get(_relation_key(name), [])
        if len(candidates) == 1:
            forward[j] = candidates[0]
    inverse = np.where(forward >= 0, forward + len(source_names), -1)
    return np.concatenate([forward, inverse])


def source_name_coverage(checkpoint, target_names):
    source = checkpoint["entity_names"]
    pack = checkpoint["code_pack"]
    freq = np.asarray(pack["train_freq"])
    if freq.shape != (len(source),) or not np.all(np.isfinite(freq) & (freq >= 0)):
        raise ValueError("Invalid source training frequencies")
    training = tuple(source[i] for i in np.flatnonzero(freq))
    if training != tuple(pack["fit"]["source_names"]):
        raise ValueError("Codebook donors must match training-seen source entities")
    n = len(target_names)
    if not n:
        raise ValueError("Empty target entity vocabulary")

    def coverage(names):
        reference = set(names)
        count = sum(name not in reference for name in target_names)
        return dict(source_entities=len(names), target_entities=n, unseen_names=count,
                    unseen_name_ratio=count / n, unseen_name_percent=100 * count / n)

    return dict(training=coverage(training), vocabulary=coverage(source))


class _FrozenTarget(IQTKGModel):
    def _encode_snapshot(self, query_time, tracker):
        h, r = super()._encode_snapshot(query_time, tracker)
        return h, r.masked_fill(self.unmatched[:, None], 0.0)


@torch.no_grad()
def build_target_model(checkpoint, target):
    pack = transfer_semantic_codes(checkpoint["code_pack"], target.entity_names)
    model = _FrozenTarget(target.num_entities, target.num_directed_relations,
                          pack, **checkpoint["model_kwargs"])
    source = checkpoint["state_dict"]
    rows = relation_rows(checkpoint["relation_names"], target.relation_names)
    model.register_buffer("unmatched", torch.from_numpy(rows < 0))
    matched = torch.from_numpy(np.flatnonzero(rows >= 0))
    origin = torch.from_numpy(rows[rows >= 0])
    relation_params = {"rel_emb.weight", "prior.rel_weights.weight"}
    params = dict(model.named_parameters())
    if not (relation_params | {"ent_emb.weight"}).issubset(params):
        raise ValueError("Unexpected entity or relation parameter names")

    for name, param in params.items():
        if name == "ent_emb.weight":
            param.zero_()
        elif name in relation_params:
            if name == "rel_emb.weight":
                param.zero_()
            param.index_copy_(0, matched, source[name].detach().cpu()[origin])
        else:
            if param.shape != source[name].shape:
                raise ValueError(f"Incompatible source parameter {name}")
            param.copy_(source[name])
    model.requires_grad_(False)
    model.eval()
    return model, rows


def main(argv=None):
    from main import evaluate_split, inference_options, summarize

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Validation-selected source best.pt")
    parser.add_argument("--data-dir", type=Path, required=True, help="Target dataset directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index or -1 for CPU")
    parser.add_argument("--eval-chunk-size", type=int, help="Override only the query chunk size")
    cli = parser.parse_args(argv)
    if cli.out_dir.exists() and any(cli.out_dir.iterdir()):
        raise FileExistsError(f"Choose a new --out-dir to preserve {cli.out_dir}")
    checkpoint = load_checkpoint(cli.checkpoint, map_location="cpu")
    cfg = argparse.Namespace(**checkpoint["args"])
    if cli.eval_chunk_size is not None:
        if cli.eval_chunk_size < 1:
            parser.error("--eval-chunk-size must be positive")
        cfg.eval_chunk_size = cli.eval_chunk_size
    seed_everything(cfg.seed)
    device = torch.device(f"cuda:{cli.gpu}" if cli.gpu >= 0 and torch.cuda.is_available() else "cpu")
    if cli.gpu >= 0 and device.type != "cuda":
        warnings.warn("CUDA unavailable, using CPU.")
    target = CausalTKGDataset(cli.data_dir)
    coverage = source_name_coverage(checkpoint, target.entity_names)
    model, rows = build_target_model(checkpoint, target)
    tags = target.transfer_test_tags()
    opts = inference_options(cfg)
    result = evaluate_split(model.to(device), target, target.train_snapshots + target.valid_snapshots,
                            target.test_snapshots, tags, device, **opts)

    scores = summarize(result, tags)
    config = dict(vars(cfg), protocol="transfer", source_digest=checkpoint["digest"],
                  target=cli.data_dir.resolve().name, audit_depths=False, timing=False)
    intervals = group_by_uncertainty(result["initial_uncertainty"], result["depths"],
                                     {"adaptive": result["filtered_ranks"]})
    summary = dict(source=cfg.dataset, source_digest=checkpoint["digest"],
                   source_epoch=checkpoint["epoch"], seed=cfg.seed, inference=opts,
                   target=config["target"], config=config, digest=dataset_digest(target),
                   source_name_coverage=coverage, target_entities=target.num_entities,
                   directed_source_rows=rows.tolist(),
                   unmatched_relations=[name for j, name in enumerate(target.relation_names)
                                        if rows[j] < 0],
                   scores=dict(adaptive=scores, uncertainty_intervals=intervals))
    cli.out_dir.mkdir(parents=True, exist_ok=True)
    query = np.concatenate([np.column_stack((np.full(len(s.directed_triples), s.timestamp),
                                             s.directed_triples)) for s in target.test_snapshots])
    np.savez_compressed(cli.out_dir / "queries.npz", query=query, u=result["initial_uncertainty"],
                        depth=result["depths"], raw=result["raw_ranks"],
                        adaptive=result["filtered_ranks"], digest=np.asarray(summary["digest"]), **tags)
    save_json(cli.out_dir / "results.json", summary)
    print(f"{cfg.dataset} -> {summary['target']}  "
          f"absent from source vocabulary={coverage['vocabulary']['unseen_name_ratio']:.2%}  "
          f"absent from source training={coverage['training']['unseen_name_ratio']:.2%}  "
          f"MRR={100*scores['overall']['mrr']:.4f}%")


if __name__ == "__main__":
    main()
