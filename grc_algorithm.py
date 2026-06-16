"""
grc_algorithm.py - Gene-Relation Clustering (Algorithm 1)
"""

import numpy as np
from sklearn.cluster import kmeans_plusplus


def cosine_distances(E, centroids):
    E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    C_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)
    sim = E_norm @ C_norm.T
    return 1.0 - sim


def ppi_distances(ppi_matrix, clusters, G, K):
    D = np.ones((G, K), dtype=np.float32)
    for k in range(K):
        members = clusters.get(k, [])
        if len(members) == 0:
            continue
        D[:, k] = 1.0 - ppi_matrix[:, members].mean(axis=1)
    return D


def balanced_rounding(pi, G, K, cluster_size):
    assignments = np.full(G, -1, dtype=int)
    cluster_counts = np.zeros(K, dtype=int)
    max_vals = np.max(pi, axis=1)
    order = np.argsort(-max_vals)
    for i in order:
        prefs = np.argsort(-pi[i])
        for k in prefs:
            if cluster_counts[k] < cluster_size:
                assignments[i] = k
                cluster_counts[k] += 1
                break
    unassigned = np.where(assignments == -1)[0]
    for i in unassigned:
        for k in range(K):
            if cluster_counts[k] < cluster_size:
                assignments[i] = k
                cluster_counts[k] += 1
                break
    return assignments


def assignments_to_clusters(assignments, K):
    clusters = {k: [] for k in range(K)}
    for i, k in enumerate(assignments):
        clusters[k].append(i)
    return clusters


def gene_relation_clustering(embeddings, ppi_matrix, K=4, T=10, epsilon=0.1):
    import ot
    G, d = embeddings.shape
    cluster_size = G // K
    assert G % K == 0, "G=%d must be divisible by K=%d" % (G, K)
    print("GRC: %d genes -> %d clusters, each size %d" % (G, K, cluster_size))
    print("  iterations=%d, Sinkhorn epsilon=%.2f" % (T, epsilon))

    init_centroids, _ = kmeans_plusplus(embeddings, n_clusters=K, random_state=42)
    centroids = init_centroids.copy()

    D_sem = cosine_distances(embeddings, centroids)
    init_assignments = np.argmin(D_sem, axis=1)
    clusters = assignments_to_clusters(init_assignments, K)
    print("\n  [Init] clusters:", [len(clusters[k]) for k in range(K)])

    a = np.ones(G) / G
    b = np.ones(K) / K
    history = []

    for t in range(1, T + 1):
        D_sem_t = cosine_distances(embeddings, centroids)
        D_ppi_t = ppi_distances(ppi_matrix, clusters, G, K)
        C = D_sem_t + D_ppi_t
        pi_star = ot.sinkhorn(a, b, C, reg=epsilon)
        assignments = balanced_rounding(pi_star, G, K, cluster_size)
        new_clusters = assignments_to_clusters(assignments, K)

        for k in range(K):
            members = new_clusters[k]
            if len(members) > 0:
                centroids[k] = embeddings[members].mean(axis=0)

        total_cost = np.sum(C * pi_star)
        record = {
            "iter": t,
            "cost_matrix": C.copy(),
            "transport_plan": pi_star.copy(),
            "assignments": assignments.copy(),
            "clusters": {k: list(v) for k, v in new_clusters.items()},
            "total_cost": total_cost,
            "D_sem": D_sem_t.copy(),
            "D_ppi": D_ppi_t.copy(),
        }
        history.append(record)
        print("  [Iter %2d] cost=%.4f  clusters=%s" % (t, total_cost, [len(new_clusters[k]) for k in range(K)]))

        if t > 1 and np.array_equal(history[-1]["assignments"], history[-2]["assignments"]):
            print("  -> Converged at iteration %d" % t)
            break
        clusters = new_clusters

    return clusters, centroids, history


def evaluate_clustering(clusters, ppi_matrix, embeddings, gene_names=None, K=4):
    G = len(embeddings)
    results = {}
    intra_density = []
    for k in range(K):
        members = clusters[k]
        if len(members) < 2:
            intra_density.append(0.0)
            continue
        sub = ppi_matrix[np.ix_(members, members)]
        n = len(members)
        density = (sub.sum() - n) / (n * (n - 1))
        intra_density.append(density)
    results["intra_ppi_density"] = intra_density
    results["mean_intra_ppi_density"] = np.mean(intra_density)

    inter_edges = 0
    inter_possible = 0
    for k1 in range(K):
        for k2 in range(k1 + 1, K):
            m1, m2 = clusters[k1], clusters[k2]
            sub = ppi_matrix[np.ix_(m1, m2)]
            inter_edges += sub.sum()
            inter_possible += len(m1) * len(m2)
    results["inter_ppi_density"] = inter_edges / max(inter_possible, 1)

    intra_sim = []
    for k in range(K):
        members = clusters[k]
        if len(members) < 2:
            intra_sim.append(0.0)
            continue
        E_sub = embeddings[members]
        E_norm = E_sub / (np.linalg.norm(E_sub, axis=1, keepdims=True) + 1e-8)
        sim_mat = E_norm @ E_norm.T
        n = len(members)
        avg_sim = (sim_mat.sum() - n) / (n * (n - 1))
        intra_sim.append(avg_sim)
    results["intra_semantic_sim"] = intra_sim
    results["mean_intra_semantic_sim"] = np.mean(intra_sim)
    return results


def print_cluster_summary(clusters, gene_names, K=4):
    from data_utils import GENE_TO_PATHWAY
    for k in range(K):
        members = clusters[k]
        genes = [gene_names[i] for i in members]
        pathways = [GENE_TO_PATHWAY.get(g, "?") for g in genes]
        print("\n  Cluster %d: %s" % (k, genes))
        print("    Pathways: %s" % pathways)
