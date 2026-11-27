"""Synthetic demo of RAGNOR on CPU (a few seconds).

Node level: a 4-block stochastic block model whose in-distribution (ID) classes have different norm scales
(challenge C2), plus small clusters of planted out-of-distribution (OOD) nodes with shifted norms, each wired
mostly to ID nodes of one community (challenge C1). One round of propagation h = x + 0.5 * mean_{u in N(v)} x_u
stands in for a trained GNN encoder.

Graph level: small random graphs from three ID graph classes with different norm scales; every OOD graph
carries a planted 3-node motif with shifted norms. Graph scores are max_v |Delta_v|.

The script prints AUROC and FPR95 (computed here) of raw-norm scoring and of RAGNOR.
"""
import numpy as np
import torch

from ragnor import RAGNOR, embedding_norms, graph_scores

DIM = 32


# ---------------------------------------------------------------------------------------------- metrics
def auroc(score, is_ood):
    """Area under the ROC curve with OOD as the positive class (larger score = more OOD); ties get average rank."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(is_ood, dtype=bool)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fpr95(score, is_ood):
    """Fraction of ID samples flagged as OOD at the threshold that detects 95% of the OOD samples."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(is_ood, dtype=bool)
    tau = np.quantile(s[y], 0.05)
    return float((s[~y] >= tau).mean())


# ---------------------------------------------------------------------------------------------- data
def propagate(x, edges, n):
    """One message-passing round on the undirected graph: h = x + 0.5 * mean of the neighbours' features."""
    agg = np.zeros_like(x)
    deg = np.zeros(n)
    for a, b in ((edges[0], edges[1]), (edges[1], edges[0])):
        np.add.at(agg, a, x[b])
        np.add.at(deg, a, 1.0)
    return x + 0.5 * agg / np.maximum(deg, 1.0)[:, None]


def unit_rows(rng, n):
    u = rng.normal(size=(n, DIM))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def node_level_data(rng, k=4, n_per=500, n_clusters=40, size=4, shift=2.2):
    scales = np.array([0.8, 1.0, 1.2, 1.6])[:k]          # class-wise norm scales (C2)
    protos = unit_rows(rng, k)
    y = np.repeat(np.arange(k), n_per)
    n_id = k * n_per
    x = [4.0 * scales[y, None] * protos[y] + 0.6 * rng.normal(size=(n_id, DIM))]
    p = np.where(y[:, None] == y[None, :], 0.02, 0.0006)  # stochastic block model among ID nodes
    iu = np.triu_indices(n_id, k=1)
    hit = rng.random(iu[0].size) < p[iu]
    edges = [np.stack([iu[0][hit], iu[1][hit]])]
    n = n_id
    for _ in range(n_clusters):                           # small OOD clusters inside ID communities (C1)
        c = rng.integers(k)
        members = np.arange(n, n + size)
        x.append(4.0 * shift * scales[c] * unit_rows(rng, size) + 0.6 * rng.normal(size=(size, DIM)))
        edges.append(np.stack([members[:-1], members[1:]]))
        for m in members:                                 # mostly ID neighbours: OOD share < 1/2
            nb = rng.choice(np.flatnonzero(y == c), size=5, replace=False)
            edges.append(np.stack([np.full(5, m), nb]))
        n += size
    x = np.concatenate(x)
    edges = np.concatenate(edges, axis=1)
    is_ood = np.r_[np.zeros(n_id, bool), np.ones(n - n_id, bool)]
    return propagate(x, edges, n), edges, is_ood


def graph_level_data(rng, n_graphs=300, ood_frac=1 / 3, shift=2.2):
    scales = np.array([0.8, 1.0, 1.5])                    # ID graph classes with different norm scales
    protos = unit_rows(rng, 3)
    hs, edges, batch, is_ood = [], [], [], []
    offset = 0
    for g in range(n_graphs):
        c = rng.integers(3)
        n = int(rng.integers(20, 41))
        x = 4.0 * scales[c] * protos[c] + 0.6 * rng.normal(size=(n, DIM))
        iu = np.triu_indices(n, k=1)
        hit = rng.random(iu[0].size) < 0.2
        e = [np.stack([iu[0][hit], iu[1][hit]])]
        ood = bool(rng.random() < ood_frac)
        if ood:                                           # planted 3-node motif with shifted norms
            x = np.concatenate([x, 4.0 * shift * scales[c] * unit_rows(rng, 3) + 0.6 * rng.normal(size=(3, DIM))])
            motif = np.arange(n, n + 3)
            e.append(np.stack([motif[:-1], motif[1:]]))
            for m in motif:                               # each motif node also wired to 3 regular nodes
                e.append(np.stack([np.full(3, m), rng.choice(n, size=3, replace=False)]))
            n += 3
        e = np.concatenate(e, axis=1)
        hs.append(propagate(x, e, n))
        edges.append(e + offset)
        batch.append(np.full(n, g))
        is_ood.append(ood)
        offset += n
    return np.concatenate(hs), np.concatenate(edges, axis=1), np.concatenate(batch), np.array(is_ood)


# ---------------------------------------------------------------------------------------------- runs
def report(title, rows, is_ood):
    print(title)
    for name, s in rows:
        print(f'  {name:30s} AUROC {auroc(s, is_ood):.3f}   FPR95 {fpr95(s, is_ood):.3f}')


def run_node_level(seed=0):
    rng = np.random.default_rng(seed)
    h, edges, is_ood = node_level_data(rng)
    h_t = torch.tensor(h, dtype=torch.float32)
    ei = torch.tensor(edges, dtype=torch.long)
    id_nodes = np.flatnonzero(~is_ood)
    train = rng.choice(id_nodes, size=id_nodes.size // 2, replace=False)  # ID reference set for mu_ID, sigma_ID
    test = np.setdiff1d(np.arange(is_ood.size), train)
    r = embedding_norms(h_t).numpy()
    rows = [('raw norm r_v', r), ("|r_v - mu_ID|  (ranks as |r'_v|)", np.abs(r - r[train].mean()))]
    for lam in (1.0, 0.5):
        det = RAGNOR(lam=lam).fit(h_t[train])
        rows.append((f'RAGNOR |Delta_v|, lambda = {lam:g}', det.score_nodes(h_t, ei).numpy()))
    report(f'Node level: {is_ood.size} nodes, {is_ood.sum()} OOD; scores on {test.size} test nodes',
           [(name, s[test]) for name, s in rows], is_ood[test])


def run_graph_level(seed=1):
    rng = np.random.default_rng(seed)
    h, edges, batch, is_ood = graph_level_data(rng)
    h_t = torch.tensor(h, dtype=torch.float32)
    ei = torch.tensor(edges, dtype=torch.long)
    b = torch.tensor(batch, dtype=torch.long)
    id_graphs = np.flatnonzero(~is_ood)
    train = rng.choice(id_graphs, size=id_graphs.size // 2, replace=False)  # ID training graphs
    test = np.setdiff1d(np.arange(is_ood.size), train)
    det = RAGNOR(lam=1.0).fit(h_t[torch.from_numpy(np.isin(batch, train))])
    r = embedding_norms(h_t)
    rows = [('max_v r_v  (raw norm)', graph_scores(r, b).numpy()),
            ('mean_v r_v (raw norm)', graph_scores(r, b, reduce='mean').numpy()),
            ('RAGNOR max_v |Delta_v|', det.score_graphs(h_t, ei, b).numpy())]
    report(f'Graph level: {is_ood.size} graphs, {is_ood.sum()} OOD; scores on {test.size} test graphs',
           [(name, s[test]) for name, s in rows], is_ood[test])


if __name__ == '__main__':
    run_node_level()
    run_graph_level()
