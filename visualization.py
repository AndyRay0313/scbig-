"""
visualization.py — GRC 结果的 5 种可视化
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── 颜色配置 ──────────────────────────────────────────────────
CLUSTER_COLORS = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12"]  # 红蓝绿橙
PATHWAY_COLORS = {
    "Cell Cycle":       "#9B59B6",
    "DNA Repair":       "#1ABC9C",
    "Apoptosis":        "#E67E22",
    "Growth Signaling": "#2C3E50",
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# ── 1. Cost Matrix 热力图 ─────────────────────────────────────
def plot_cost_matrix(history, gene_names, K, fig_dir):
    rec = history[-1]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    cluster_labels = ["C%d" % k for k in range(K)]

    sns.heatmap(rec["D_sem"], ax=axes[0], cmap="YlOrRd",
                xticklabels=cluster_labels, yticklabels=gene_names,
                annot=False, linewidths=0.5)
    axes[0].set_title("D_sem (Semantic)")

    sns.heatmap(rec["D_ppi"], ax=axes[1], cmap="YlOrRd",
                xticklabels=cluster_labels, yticklabels=gene_names,
                annot=False, linewidths=0.5)
    axes[1].set_title("D_PPI (PPI)")

    sns.heatmap(rec["cost_matrix"], ax=axes[2], cmap="YlOrRd",
                xticklabels=cluster_labels, yticklabels=gene_names,
                annot=False, linewidths=0.5)
    axes[2].set_title("Cost Matrix")

    plt.suptitle("GRC Cost Matrix (Iteration %d)" % rec["iter"], fontsize=14)
    plt.tight_layout()
    path = os.path.join(fig_dir, "01_cost_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % path)


# ── 2. Transport Plan 热力图 ──────────────────────────────────
def plot_transport_plan(history, gene_names, K, fig_dir):
    rec = history[-1]
    fig, ax = plt.subplots(figsize=(8, 8))
    cluster_labels = ["C%d" % k for k in range(K)]

    sns.heatmap(rec["transport_plan"], ax=ax, cmap="Blues",
                xticklabels=cluster_labels, yticklabels=gene_names,
                annot=True, fmt=".3f", linewidths=0.5)
    ax.set_title("OT Transport Plan (Iteration %d)" % rec["iter"])
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Gene")
    plt.tight_layout()
    path = os.path.join(fig_dir, "02_transport_plan.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % path)


# ── 3. 基因嵌入 2D 散点图 ─────────────────────────────────────
def plot_cluster_scatter(embeddings, clusters, gene_names, K, fig_dir):
    from sklearn.decomposition import PCA
    from data_utils import GENE_TO_PATHWAY

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    pathway_list = sorted(set(GENE_TO_PATHWAY.values()))
    markers = ["o", "s", "D", "^"]

    fig, ax = plt.subplots(figsize=(10, 8))

    for k in range(K):
        members = clusters[k]
        for pw_idx, pw in enumerate(pathway_list):
            idx = [i for i in members if GENE_TO_PATHWAY.get(gene_names[i]) == pw]
            if not idx:
                continue
            ax.scatter(coords[idx, 0], coords[idx, 1],
                       c=CLUSTER_COLORS[k], marker=markers[pw_idx],
                       s=120, edgecolors="black", linewidths=0.5)

    for i, name in enumerate(gene_names):
        ax.annotate(name, (coords[i, 0], coords[i, 1]),
                    fontsize=7, ha="center", va="bottom",
                    xytext=(0, 5), textcoords="offset points")

    cluster_patches = [mpatches.Patch(color=CLUSTER_COLORS[k], label="Cluster %d" % k)
                       for k in range(K)]
    pathway_handles = []
    for pw_idx, pw in enumerate(pathway_list):
        pathway_handles.append(plt.Line2D([0], [0], marker=markers[pw_idx], color="gray",
                                          linestyle="None", markersize=8, label=pw))

    leg1 = ax.legend(handles=cluster_patches, loc="upper left", title="Cluster")
    ax.add_artist(leg1)
    ax.legend(handles=pathway_handles, loc="lower left", title="Pathway")

    ax.set_xlabel("PC1 (%.1f%%)" % (pca.explained_variance_ratio_[0] * 100))
    ax.set_ylabel("PC2 (%.1f%%)" % (pca.explained_variance_ratio_[1] * 100))
    ax.set_title("Gene Embedding PCA (colored=cluster, marker=pathway)")
    plt.tight_layout()
    path = os.path.join(fig_dir, "03_cluster_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % path)


# ── 4. 迭代过程条形图 ─────────────────────────────────────────
def plot_iteration_flow(history, gene_names, K, fig_dir):
    n_iters = len(history)
    G = len(gene_names)
    fig, ax = plt.subplots(figsize=(14, 6))

    data = np.zeros((G, n_iters), dtype=int)
    for t, rec in enumerate(history):
        data[:, t] = rec["assignments"]

    for i in range(G):
        for t in range(n_iters):
            k = data[i, t]
            ax.add_patch(plt.Rectangle((t, G - 1 - i), 1, 1,
                                       facecolor=CLUSTER_COLORS[k],
                                       edgecolor="white", linewidth=0.5))

    ax.set_xlim(0, n_iters)
    ax.set_ylim(0, G)
    ax.set_xticks(np.arange(n_iters) + 0.5)
    ax.set_xticklabels(["Iter %d" % h["iter"] for h in history], fontsize=8)
    ax.set_yticks(np.arange(G) + 0.5)
    ax.set_yticklabels(list(reversed(gene_names)), fontsize=8)

    patches = [mpatches.Patch(color=CLUSTER_COLORS[k], label="Cluster %d" % k)
               for k in range(K)]
    ax.legend(handles=patches, loc="upper right", bbox_to_anchor=(1.12, 1))

    ax.set_title("Gene Cluster Assignment Across Iterations")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Gene")
    plt.tight_layout()
    path = os.path.join(fig_dir, "04_iteration_flow.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % path)


# ── 5. PPI 网络图 ─────────────────────────────────────────────
def plot_ppi_network(ppi_matrix, clusters, gene_names, K, fig_dir):
    import networkx as nx
    from data_utils import GENE_TO_PATHWAY

    G_nx = nx.Graph()
    for i, name in enumerate(gene_names):
        cluster_id = None
        for k in range(K):
            if i in clusters[k]:
                cluster_id = k
                break
        G_nx.add_node(name, cluster=cluster_id,
                      pathway=GENE_TO_PATHWAY.get(name, "?"))

    n = len(gene_names)
    for i in range(n):
        for j in range(i + 1, n):
            if ppi_matrix[i, j] > 0:
                G_nx.add_edge(gene_names[i], gene_names[j])

    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G_nx, seed=42, k=2)

    node_colors = []
    for node in G_nx.nodes():
        c = G_nx.nodes[node].get("cluster", 0)
        node_colors.append(CLUSTER_COLORS[c] if c is not None else "gray")

    nx.draw_networkx_edges(G_nx, pos, alpha=0.3, ax=ax)
    nx.draw_networkx_nodes(G_nx, pos, node_color=node_colors,
                           node_size=400, edgecolors="black",
                           linewidths=1, ax=ax)
    nx.draw_networkx_labels(G_nx, pos, font_size=8, ax=ax)

    patches = [mpatches.Patch(color=CLUSTER_COLORS[k], label="Cluster %d" % k)
               for k in range(K)]
    ax.legend(handles=patches, loc="upper left", title="GRC Cluster")

    ax.set_title("PPI Network (nodes colored by GRC cluster)")
    ax.axis("off")
    plt.tight_layout()
    path = os.path.join(fig_dir, "05_ppi_network.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % path)


# ── Cost 下降曲线 ─────────────────────────────────────────────
def plot_cost_convergence(history, fig_dir):
    fig, ax = plt.subplots(figsize=(8, 4))
    iters = [h["iter"] for h in history]
    costs = [h["total_cost"] for h in history]
    ax.plot(iters, costs, "o-", color="#E74C3C", linewidth=2, markersize=8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total OT Cost")
    ax.set_title("GRC Convergence")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(fig_dir, "00_cost_convergence.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % path)


def generate_all_plots(history, embeddings, ppi_matrix, clusters, gene_names, K, fig_dir):
    ensure_dir(fig_dir)
    print("\nGenerating visualizations ...")
    plot_cost_convergence(history, fig_dir)
    plot_cost_matrix(history, gene_names, K, fig_dir)
    plot_transport_plan(history, gene_names, K, fig_dir)
    plot_cluster_scatter(embeddings, clusters, gene_names, K, fig_dir)
    plot_iteration_flow(history, gene_names, K, fig_dir)
    plot_ppi_network(ppi_matrix, clusters, gene_names, K, fig_dir)
    print("All figures saved to %s/" % fig_dir)
