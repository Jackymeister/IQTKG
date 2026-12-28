# IQTKG

Official anonymous implementation of **IQTKG: Iterative Evidence Relay via Quantized Semantics for Temporal Knowledge Graph Extrapolation**.

We provide the official implementation of IQTKG as supplementary software to illustrate the core methodology and its underlying design principles in a controlled experimental setting.

## Project Structure

```text
Official anonymous implementation of **IQTKG: Iterative Evidence Relay via Quantized Semantics for Temporal Knowledge Graph Extrapolation**.

## Project Structure

```text
IQTKG/
├── main.py             # Training and time-aware filtered evaluation
├── transfer.py         # Cross-graph transfer evaluation
├── requirements.txt    # Python dependencies
├── iqtkg/
│   ├── __init__.py     # Package initialization
│   ├── data.py         # Chronological TKG dataset loader
│   ├── history.py      # Temporal history and recurrence tracking
│   ├── quantizer.py    # Semantic codebook construction
│   ├── layers.py       # Temporal encoder and decoder layers
│   ├── model.py        # IQTKG model
│   ├── relay.py        # Iterative evidence relay
│   ├── metrics.py      # Time-aware filtered ranking metrics
│   └── utils.py        # Random seeding and checkpoint management
```

## Requirements

- Python 3.9+
- PyTorch 2.0+ (CUDA recommended; all reported experiments were run on a single NVIDIA A100 80GB GPU)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Download the standard public TKG extrapolation benchmarks (`ICEWS14`, `ICEWS18`, `ICEWS05-15`, `GDELT`, `YAGO`, `WIKI`) and place each benchmark under `data/<DATASET>/` with the standard five files:

```text
data/
└── ICEWS14/
    ├── entity2id.txt
    ├── relation2id.txt
    ├── train.txt
    ├── valid.txt
    └── test.txt
```

Each line in `train.txt`, `valid.txt`, and `test.txt` contains tab- or space-separated quadruples `s r o t` using contiguous integer IDs matching `entity2id.txt` and `relation2id.txt`.

## Running Experiments

`main.py` loads the optimal dataset hyperparameters from Table 5 of the paper automatically (`d=200`, `W=7`, `R_train=R_test=3`, `dropout=0.2`, AdamW with `lr=1e-3`, `weight_decay=1e-5`, max 30 epochs, patience 5):

| Dataset | Role ($K_1$) | Community ($K_2$) | $\tau$ | $\lambda$ |
|---|---:|---:|---:|---:|
| ICEWS14 | 64 | 64 | 5 | 0.3 |
| ICEWS18 | 48 | 48 | 10 | 0.3 |
| ICEWS05-15 | 96 | 96 | 5 | 0.1 |
| GDELT | 48 | 96 | 5 | 0.1 |
| YAGO | 12 | 48 | 5 | 0.3 |
| WIKI | 24 | 48 | 5 | 0.3 |

Run any benchmark using its paper configuration:

```bash
# Event graphs
python main.py --dataset ICEWS14 --data-dir data/ICEWS14 --gpu 0
python main.py --dataset ICEWS18 --data-dir data/ICEWS18 --gpu 0
python main.py --dataset ICEWS05-15 --data-dir data/ICEWS05-15 --gpu 0
python main.py --dataset GDELT --data-dir data/GDELT --gpu 0

# Factual graphs
python main.py --dataset YAGO --data-dir data/YAGO --gpu 0
python main.py --dataset WIKI --data-dir data/WIKI --gpu 0
```

Outputs (`best_model.pt` and `results.json`) are written to `outputs/<DATASET>/` (or `--out-dir`).
