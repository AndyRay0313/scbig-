"""
run_grc.py — 主入口：获取数据 → 运行 GRC → 可视化 → 评估
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_utils import ALL_GENES, GENE_TO_PATHWAY, fetch_string_ppi, build_go_embeddings
from grc_algorithm import gene_relation_clustering, evaluate_clustering, print_cluster_summary
from visualization import generate_all_plots


def main():
    K = 4
    T = 10
    epsilon = 0.1
    genes = ALL_GENES
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

    print("=" * 60)
    print("scBIG Gene-Relation Clustering (GRC) Demo")
    print("=" * 60)
    print("\nGenes (%d): %s" % (len(genes), genes))
    print("K=%d, T=%d, epsilon=%.2f" % (K, T, epsilon))

    # 1. Fetch PPI
    print("\n[1/4] Fetching PPI network from STRING ...")
    t0 = time.time()
    ppi_matrix = fetch_string_ppi(genes, score_threshold=700)
    print("  PPI matrix: %s, edges (excl diag): %d, time: %.1fs" %
          (ppi_matrix.shape, int(ppi_matrix.sum()) - len(genes), time.time() - t0))

    # 2. Build GO embeddings
    print("\n[2/4] Building GO-based gene embeddings ...")
    t0 = time.time()
    embeddings, go_terms, annotations = build_go_embeddings(genes, n_components=32)
    print("  Embedding shape: %s, time: %.1fs" % (embeddings.shape, time.time() - t0))

    for g in genes:
        n_go = len(annotations.get(g, set()))
        print("    %s: %d GO terms" % (g, n_go))

    # 3. Run GRC
    print("\n[3/4] Running Gene-Relation Clustering ...")
    t0 = time.time()
    clusters, centroids, history = gene_relation_clustering(
        embeddings, ppi_matrix, K=K, T=T, epsilon=epsilon
    )
    print("\n  GRC finished in %.1fs, %d iterations" % (time.time() - t0, len(history)))

    print("\n  === Final Clustering Result ===")
    print_cluster_summary(clusters, genes, K)

    # 4. Evaluate
    print("\n  === Clustering Quality ===")
    metrics = evaluate_clustering(clusters, ppi_matrix, embeddings, genes, K)
    print("  Intra-cluster PPI density (mean): %.4f" % metrics["mean_intra_ppi_density"])
    print("  Inter-cluster PPI density:        %.4f" % metrics["inter_ppi_density"])
    print("  Intra-cluster semantic sim (mean): %.4f" % metrics["mean_intra_semantic_sim"])
    print("  Per-cluster PPI density: %s" %
          [round(d, 3) for d in metrics["intra_ppi_density"]])

    # 5. Visualize
    generate_all_plots(history, embeddings, ppi_matrix, clusters, genes, K, fig_dir)

    # 6. Save
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grc_result.npz")
    np.savez(result_path,
             embeddings=embeddings,
             ppi_matrix=ppi_matrix,
             assignments=history[-1]["assignments"],
             centroids=centroids)
    print("\nResults saved to %s" % result_path)
    print("\nDone!")


if __name__ == "__main__":
    main()
