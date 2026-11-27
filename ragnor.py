"""RAGNOR: Robust Aggregation Graph Norm for Outlier Recognition.

Concise PyTorch implementation of the post-hoc out-of-distribution (OOD) detector of

    J. Gu, Z. Qiao, Z. Li. "Refining Norms: A Post-hoc Framework for OOD Detection in Graph
    Neural Networks." Advances in Neural Information Processing Systems 38 (NeurIPS 2025).

RAGNOR works on the node embeddings h_v of an already trained GNN; nothing is retrained:

    r_v      = ||h_v||                                   (Eq. 1)   embedding norm
    r'_v     = (r_v - mu_ID) / (sigma_ID + eps)          (Eq. 3)   global Z-score with ID statistics
    m1(v)    = Median{ r'_u : u in N(v) }                (Eq. 4)   1-hop robust reference
    m2(v)    = Median{ r'_u : u in N^2(v) }              (Eq. 5)   2-hop robust reference
    rbar_v   = lam * m1(v) + (1 - lam) * m2(v)           (Eq. 6)   multi-hop blend, lam = 1 by default
    Delta_v  = r'_v - rbar_v                             (Eq. 7)   norm discrepancy
    score_v  = |Delta_v|,  v is OOD if score_v > tau     (Eq. 9)   node level
    Score(G) = max_v score_v  (or the mean)              (Eq. 10)  graph level

Theory (App. A of the paper): if fewer than half of the nodes in a ring are OOD, the median of the ring stays
inside the ID band [-B, B] (Lemma 6), and so does the blended reference (Lemma 7). ID nodes then score
|Delta_v| <= 2B, while OOD nodes whose reference stays anchored score |Delta_w| >= delta_0 (Theorem 8).

Graphs are given as ``edge_index``, a LongTensor of shape [2, E] (row 0 = node v, row 1 = neighbour u), the
format of PyTorch Geometric; no graph library is required.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

__all__ = [
    'RAGNOR', 'embedding_norms', 'zscore', 'clean_edge_index', 'two_hop_edge_index', 'neighbourhood_median',
    'blended_reference', 'graph_scores', 'confidence_scaling', 'quantile_threshold',
]


# ---------------------------------------------------------------------------------------------- norms
def embedding_norms(h: Tensor) -> Tensor:
    """Euclidean norm of every node embedding, r_v = ||h_v|| (Eq. 1). ``h`` has shape [N, k]."""
    return torch.linalg.vector_norm(h, ord=2, dim=-1)


def zscore(r: Tensor, mu: float, sigma: float, eps: float = 1e-8) -> Tensor:
    """Global Z-score with ID statistics, r'_v = (r_v - mu_ID) / (sigma_ID + eps) (Eq. 3 / Eq. 11)."""
    return (r - mu) / (sigma + eps)


# ---------------------------------------------------------------------------------------------- graph rings
def clean_edge_index(edge_index: Tensor, num_nodes: int, undirected: bool = True) -> Tensor:
    """Remove self-loops and duplicate edges; optionally add the reverse of every edge.

    N(v) in the paper is the set of immediate neighbours of v, without v itself. The returned edges are
    sorted by source node.
    """
    row, col = edge_index[0].long(), edge_index[1].long()
    if undirected:
        row, col = torch.cat([row, col]), torch.cat([col, row])
    keep = row != col
    key = torch.unique(row[keep] * num_nodes + col[keep])
    return torch.stack([torch.div(key, num_nodes, rounding_mode='floor'), torch.remainder(key, num_nodes)])


def two_hop_edge_index(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Pairs (v, w) with w in N^2(v), the set of nodes exactly two hops away from v (Eq. 5).

    w is reachable from v by a path of length two, w != v, and w is not a 1-hop neighbour of v.
    ``edge_index`` must be clean (see :func:`clean_edge_index`). Memory grows with sum_v deg(v)^2, which is
    fine for citation-size graphs and for mini-batches of small graphs.
    """
    row, col = edge_index[0], edge_index[1]
    if row.numel() == 0:
        return edge_index
    ones = torch.ones(row.numel(), dtype=torch.float32, device=row.device)
    adj = torch.sparse_coo_tensor(edge_index, ones, (num_nodes, num_nodes)).coalesce()
    r2, c2 = torch.sparse.mm(adj, adj).coalesce().indices()
    keep = r2 != c2
    r2, c2 = r2[keep], c2[keep]
    keep = ~torch.isin(r2 * num_nodes + c2, row * num_nodes + col)
    return torch.stack([r2[keep], c2[keep]])


def neighbourhood_median(values: Tensor, edge_index: Tensor, num_nodes: int) -> Tuple[Tensor, Tensor]:
    """Per-node median of ``values`` over the neighbours listed in ``edge_index`` (Eqs. 2, 4, 5 / Eq. 13).

    For an even number of neighbours the two middle values are averaged (App. A.1). Returns
    ``(median, has_neighbours)``; a node without neighbours gets 0, the ID mean after Z-scoring.

    Lemma 6: if every ID value satisfies |x| <= B, every OOD value |x| >= B + delta_0 and fewer than half of
    the values are OOD, then |median| <= B, however large the OOD values are. A mean has no such bound.
    """
    row, col = edge_index[0], edge_index[1]
    med = values.new_zeros(num_nodes)
    deg = torch.bincount(row, minlength=num_nodes)
    has = deg > 0
    if row.numel() == 0:
        return med, has
    vals = values[col]
    # sort by value, then stably by node: the neighbour values of every node form one sorted, contiguous segment
    order = torch.sort(vals).indices
    order = order[torch.sort(row[order], stable=True).indices]
    vals = vals[order]
    start = torch.cumsum(deg, 0) - deg
    lo = start + torch.div(deg - 1, 2, rounding_mode='floor')   # lower middle position
    hi = start + torch.div(deg, 2, rounding_mode='floor')       # upper middle position (= lo for odd degree)
    idx = has.nonzero(as_tuple=True)[0]
    med[idx] = 0.5 * (vals[lo[idx]] + vals[hi[idx]])
    return med, has


def blended_reference(z: Tensor, edge_index: Tensor, num_nodes: int, lam: float = 1.0,
                      two_hop_index: Optional[Tensor] = None) -> Tensor:
    """Robust multi-hop reference rbar_v = lam * m1(v) + (1 - lam) * m2(v) (Eq. 6 / Eq. 14).

    ``z`` holds the normalized norms r'. lam = 1 uses the 1-hop median only, the default of the main
    experiments (App. D.3); lam < 1 adds the 2-hop ring, which stabilises boundary and low-degree nodes
    (challenge C3; lam = 0.5 in the paper's low-degree study). If one ring is empty the other ring is used,
    and a node with neither falls back to 0 (the global ID mean). Lemma 7: |rbar_v| <= B whenever both rings
    are less than half OOD.
    """
    m1, has1 = neighbourhood_median(z, edge_index, num_nodes)
    if lam >= 1.0:
        return m1
    if two_hop_index is None:
        two_hop_index = two_hop_edge_index(edge_index, num_nodes)
    m2, has2 = neighbourhood_median(z, two_hop_index, num_nodes)
    ref = lam * m1 + (1.0 - lam) * m2
    ref = torch.where(has1 & ~has2, m1, ref)
    ref = torch.where(has2 & ~has1, m2, ref)
    return torch.where(has1 | has2, ref, torch.zeros_like(ref))


# ---------------------------------------------------------------------------------------------- scores
def graph_scores(node_scores: Tensor, batch: Tensor, num_graphs: Optional[int] = None,
                 reduce: str = 'max') -> Tensor:
    """Graph-level score Score(G) = max_v score_v (default) or mean_v score_v (Eq. 10 / Eqs. 42-43).

    ``batch[v]`` is the graph id of node v (a mini-batch stored as one disjoint union of graphs).
    """
    batch = batch.long()
    num_graphs = int(batch.max()) + 1 if num_graphs is None else num_graphs
    if reduce == 'max':
        out = node_scores.new_full((num_graphs,), float('-inf'))
        return out.scatter_reduce(0, batch, node_scores, reduce='amax', include_self=True)
    if reduce == 'mean':
        total = node_scores.new_zeros(num_graphs).index_add_(0, batch, node_scores)
        count = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(node_scores.dtype)
        return total / count
    raise ValueError("reduce must be 'max' or 'mean'")


def confidence_scaling(logits: Tensor, delta: Tensor, alpha: float) -> Tensor:
    """Optional logit rescaling z'_v = Psi(Delta_v) z_v with Psi = 1 / (1 + alpha |Delta_v|) (Eq. 8).

    It tempers overconfident predictions on suspicious nodes; alpha = 0 (the setting of the main results)
    leaves the logits unchanged. It does not change the OOD score.
    """
    return logits / (1.0 + alpha * delta.abs()).unsqueeze(-1)


def quantile_threshold(id_scores: Tensor, q: float = 0.95) -> float:
    """A practical threshold tau: the q-quantile of the scores of held-out ID nodes or graphs.

    Theorem 8 places a separating tau in (2B, delta_0) when delta_0 > 2B; in practice tau is chosen on
    validation data, e.g. so that a fraction q of the ID data is accepted.
    """
    return float(torch.quantile(id_scores.double(), q))


class RAGNOR:
    """Post-hoc OOD detector on the frozen node embeddings of a trained GNN.

    Example::

        det = RAGNOR(lam=1.0).fit(h[train_mask])            # ID statistics mu_ID, sigma_ID
        s = det.score_nodes(h, edge_index)                  # |Delta_v|, larger = more OOD
        g = det.score_graphs(h, edge_index, batch)          # max_v |Delta_v| for every graph

    Args:
        lam: blend weight lambda of Eq. 6 (1 = 1-hop median only, 0 = 2-hop median only).
        eps: stability constant of the Z-score (Eq. 3); 1e-8 in the paper.
        undirected: add reverse edges before building the neighbourhoods.
    """

    def __init__(self, lam: float = 1.0, eps: float = 1e-8, undirected: bool = True):
        if not 0.0 <= lam <= 1.0:
            raise ValueError('lam must lie in [0, 1]')
        self.lam, self.eps, self.undirected = float(lam), float(eps), undirected
        self.mu: Optional[float] = None
        self.sigma: Optional[float] = None

    @torch.no_grad()
    def fit(self, h_id: Tensor) -> 'RAGNOR':
        """Estimate mu_ID and sigma_ID, the mean and standard deviation of the norms of known ID nodes (Sec. 2.1).

        Pass the embeddings of the ID training nodes (node level) or of all nodes of the ID training graphs
        (graph level), as in App. D.3.
        """
        r = embedding_norms(h_id).double()
        mu = r.mean()
        self.mu = float(mu)
        self.sigma = float((r - mu).pow(2).mean().sqrt())
        if self.sigma <= 0:
            raise ValueError('sigma_ID must be positive (Sec. 2.1): the ID norms are all equal')
        return self

    def _check_fitted(self) -> None:
        if self.mu is None:
            raise RuntimeError('call fit() with ID reference embeddings first')

    @torch.no_grad()
    def normalized_norms(self, h: Tensor) -> Tensor:
        """r'_v, the Z-scored embedding norms (Eqs. 1 and 3)."""
        self._check_fitted()
        return zscore(embedding_norms(h), self.mu, self.sigma, self.eps)

    @torch.no_grad()
    def discrepancy(self, h: Tensor, edge_index: Tensor, num_nodes: Optional[int] = None) -> Tensor:
        """Signed norm discrepancy Delta_v = r'_v - rbar_v (Eq. 7 / Eq. 15)."""
        num_nodes = h.size(0) if num_nodes is None else num_nodes
        ei = clean_edge_index(edge_index.to(h.device), num_nodes, self.undirected)
        z = self.normalized_norms(h)
        return z - blended_reference(z, ei, num_nodes, self.lam)

    def score_nodes(self, h: Tensor, edge_index: Tensor, num_nodes: Optional[int] = None) -> Tensor:
        """Node-level OOD score |Delta_v| (Eq. 9); node v is flagged as OOD when its score exceeds tau."""
        return self.discrepancy(h, edge_index, num_nodes).abs()

    def score_graphs(self, h: Tensor, edge_index: Tensor, batch: Tensor, num_graphs: Optional[int] = None,
                     reduce: str = 'max') -> Tensor:
        """Graph-level OOD score (Eq. 10): the max (default, App. D.3) or mean of |Delta_v| over each graph."""
        return graph_scores(self.score_nodes(h, edge_index), batch, num_graphs, reduce)

    @staticmethod
    def predict(scores: Tensor, tau: float) -> Tensor:
        """Boolean OOD decision, score > tau (Eq. 9; the graph-level threshold tau_graph likewise)."""
        return scores > tau
