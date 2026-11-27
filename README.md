# Refining Norms: A Post-hoc Framework for OOD Detection in Graph Neural Networks

Jiawei Gu, Ziyue Qiao, Zechao Li · NeurIPS 2025 · [Paper](https://neurips.cc/virtual/2025/poster/116328)

Embedding norms of a trained network are a cheap out-of-distribution (OOD) signal, but on a graph a node's norm is only meaningful relative to its context: its neighbours may themselves be OOD, in-distribution (ID) classes or structural roles have different norm scales, and boundary or low-degree nodes have few references. **RAGNOR** (Robust Aggregation Graph Norm for Outlier Recognition) refines the raw norms of a frozen GNN in three post-hoc steps: a global Z-score with ID statistics, a median-based local reference that a minority of OOD neighbours cannot drag, and an optional blend of the 1-hop and 2-hop medians. The OOD score of a node is the gap between its normalized norm and this reference, and the score of a graph is the maximum over its nodes. No retraining or architectural change is needed, and the median reference comes with a detection guarantee under partial neighbourhood contamination.

This repository provides a concise implementation of the method. The detailed version with the full experimental code will be released later.

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 1.12
- NumPy

```bash
pip install -r requirements.txt
```

## Quick start

```bash
python demo.py
```

The demo runs on CPU. It builds a stochastic-block-model graph whose ID classes have different norm scales and plants small clusters of OOD nodes with shifted norms, then a set of small graphs in which OOD graphs carry an anomalous motif. It prints AUROC and FPR95 of raw-norm scoring and of RAGNOR at the node level and at the graph level.

## Usage with any trained GNN

Use the node representations that feed the classifier head of a trained GCN, GAT, GraphSAGE, GIN or graph transformer. Only their norms and the graph structure are needed.

```python
import torch
from ragnor import RAGNOR, quantile_threshold

# node level ------------------------------------------------------------------------------
# h: [N, k] node embeddings of the trained (frozen) GNN, edge_index: [2, E] LongTensor
with torch.no_grad():
    h = model.encode(x, edge_index)                      # whatever returns the last hidden layer

det = RAGNOR(lam=1.0).fit(h[train_mask])                 # mu_ID, sigma_ID from ID training nodes
score = det.score_nodes(h, edge_index)                   # |Delta_v|, larger = more OOD
tau = quantile_threshold(score[val_mask], q=0.95)        # accept 95% of ID validation nodes
is_ood = RAGNOR.predict(score, tau)

# graph level -----------------------------------------------------------------------------
# a mini-batch of graphs stored as one disjoint union; batch[v] = index of the graph of node v
det = RAGNOR(lam=1.0).fit(h_train_nodes)                 # all nodes of the ID training graphs
graph_score = det.score_graphs(h, edge_index, batch)     # Score(G) = max_v |Delta_v|
```

`lam=1.0` (1-hop median) is the setting of the main experiments; `lam=0.5` adds the 2-hop ring for sparse graphs and low-degree nodes. Edges are treated as undirected by default; self-loops and duplicates are removed.

## API

| Name | Description |
|---|---|
| `RAGNOR(lam=1.0, eps=1e-8, undirected=True)` | the detector; `lam` is λ of Eq. 6 |
| `.fit(h_id)` | µ<sub>ID</sub>, σ<sub>ID</sub> from embeddings of known ID nodes |
| `.normalized_norms(h)` | r′<sub>v</sub> = (‖h<sub>v</sub>‖ − µ<sub>ID</sub>) / (σ<sub>ID</sub> + ε) (Eqs. 1, 3) |
| `.discrepancy(h, edge_index)` | Δ<sub>v</sub> = r′<sub>v</sub> − r̄<sub>v</sub> with r̄<sub>v</sub> = λ m<sub>1</sub>(v) + (1 − λ) m<sub>2</sub>(v) (Eqs. 4–7) |
| `.score_nodes(h, edge_index)` | node score \|Δ<sub>v</sub>\| (Eq. 9) |
| `.score_graphs(h, edge_index, batch, reduce="max")` | graph score, max or mean of \|Δ<sub>v</sub>\| (Eq. 10) |
| `RAGNOR.predict(scores, tau)` | OOD decision, score > τ |
| `neighbourhood_median(values, edge_index, num_nodes)` | per-node median over a neighbourhood (Eqs. 4–5) |
| `two_hop_edge_index(edge_index, num_nodes)` | the pairs (v, w) with w exactly two hops from v |
| `graph_scores(node_scores, batch, reduce="max")` | aggregation of node scores per graph |
| `confidence_scaling(logits, delta, alpha)` | optional z′<sub>v</sub> = z<sub>v</sub> / (1 + α\|Δ<sub>v</sub>\|) (Eq. 8) |
| `quantile_threshold(id_scores, q=0.95)` | τ from held-out ID scores |

## Citation

```bibtex
@inproceedings{gu2025refining,
  title     = {Refining Norms: A Post-hoc Framework for OOD Detection in Graph Neural Networks},
  author    = {Gu, Jiawei and Qiao, Ziyue and Li, Zechao},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2025}
}
```

## Contact

Jiawei Gu · gjwcs@outlook.com
