"""
data_utils.py
"""

import requests
import numpy as np
import time


GENE_PATHWAYS = {
    "Cell Cycle":       ["CDK1", "CDK2", "CCNB1", "CDC20", "PLK1"],
    "DNA Repair":       ["TP53", "BRCA1", "ATM", "CHEK1", "MDM2"],
    "Apoptosis":        ["BAX", "BCL2", "CASP3", "CASP8", "CYCS"],
    "Growth Signaling": ["MYC", "EGFR", "KRAS", "AKT1", "RAF1"],
}

ALL_GENES = [g for genes in GENE_PATHWAYS.values() for g in genes]
GENE_TO_PATHWAY = {g: pw for pw, genes in GENE_PATHWAYS.items() for g in genes}


def fetch_string_ppi(genes=None, species=9606, score_threshold=700):
    if genes is None:
        genes = ALL_GENES
    gene_set = set(genes)
    url = "https://string-db.org/api/json/network"
    params = {
        "identifiers": "\r".join(genes),
        "species": species,
        "required_score": score_threshold,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    interactions = resp.json()
    n = len(genes)
    gene_idx = {g: i for i, g in enumerate(genes)}
    A = np.zeros((n, n), dtype=np.float32)
    for edge in interactions:
        a = edge["preferredName_A"]
        b = edge["preferredName_B"]
        if a in gene_set and b in gene_set:
            i, j = gene_idx[a], gene_idx[b]
            A[i, j] = 1.0
            A[j, i] = 1.0
    np.fill_diagonal(A, 1.0)
    return A


def fetch_go_annotations_uniprot(genes=None, taxon_id=9606, max_retries=3):
    """Fetch GO annotations from UniProt REST API."""
    if genes is None:
        genes = ALL_GENES
    annotations = {}
    for gene in genes:
        url = "https://rest.uniprot.org/uniprotkb/search"
        params = {
            "query": "gene:%s AND organism_id:%d AND reviewed:true" % (gene, taxon_id),
            "format": "json",
            
            "size": 1,
        }
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, params=params, timeout=15)
                if resp.status_code == 200:
                    data = resp.json()
                    results = data.get("results", [])
                    if results:
                        xrefs = results[0].get("uniProtKBCrossReferences", [])
                        go_ids = set()
                        for xref in xrefs:
                            if xref.get("database") == "GO":
                                go_ids.add(xref["id"])
                        annotations[gene] = go_ids
                    else:
                        annotations[gene] = set()
                    break
                elif resp.status_code == 429:
                    time.sleep(2)
            except Exception as e:
                print("  Warning: %s failed (%s), retry %d" % (gene, e, attempt))
                time.sleep(1)
        else:
            annotations[gene] = set()
        time.sleep(0.3)
    return annotations


def build_go_embeddings(genes=None, n_components=32):
    if genes is None:
        genes = ALL_GENES
    print("Fetching GO annotations from UniProt ...")
    annotations = fetch_go_annotations_uniprot(genes)
    all_go = sorted(set().union(*annotations.values()))
    go_index = {go: j for j, go in enumerate(all_go)}
    M = np.zeros((len(genes), len(all_go)), dtype=np.float32)
    for i, gene in enumerate(genes):
        for go in annotations.get(gene, set()):
            M[i, go_index[go]] = 1.0
    print("GO annotation matrix: %d genes x %d GO terms" % (M.shape[0], M.shape[1]))
    if M.shape[1] <= n_components:
        return M, all_go, annotations
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    embeddings = svd.fit_transform(M)
    explained = svd.explained_variance_ratio_.sum()
    print("SVD %d dims, explained variance: %.2f%%" % (n_components, explained * 100))
    return embeddings, all_go, annotations
