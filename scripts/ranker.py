"""
Standard ranker: BM25 (text relevance) + graph proximity.

Uses fixed weights α=0.7, β=0.3 per SCORING_FORMULAS.md.
"""

import re
import math
from typing import List, Dict, Optional

# BM25 params (typical values)
K1 = 1.2
B = 0.75

# Final score weights
ALPHA = 0.7  # BM25
BETA = 0.3   # graph


def _tokenize(text: str) -> List[str]:
    """Lowercase, split on non-alphanumeric, filter empty."""
    if not text:
        return []
    tokens = re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())
    return [t for t in tokens if len(t) > 1]


def _bm25_scores(query_tokens: List[str], docs: List[Dict]) -> Dict[str, float]:
    """
    Compute BM25 for each doc. docs have 'full_name' and 'doc' (text).
    Returns {full_name: bm25_score}.
    """
    if not query_tokens or not docs:
        return {}

    N = len(docs)
    doc_tokens = []
    doc_lengths = []
    for d in docs:
        toks = _tokenize(d.get("doc", ""))
        doc_tokens.append(toks)
        doc_lengths.append(len(toks))

    avgdl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
    if avgdl == 0:
        return {d["full_name"]: 0.0 for d in docs}

    # IDF
    df = {}
    for t in query_tokens:
        df[t] = sum(1 for toks in doc_tokens if t in toks)
    idf = {}
    for t in query_tokens:
        idf[t] = math.log((N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1)

    # BM25 per doc
    scores = {}
    for i, d in enumerate(docs):
        toks = doc_tokens[i]
        dl = doc_lengths[i]
        score = 0.0
        for t in query_tokens:
            tf = toks.count(t)
            if tf == 0:
                continue
            num = tf * (K1 + 1)
            denom = tf + K1 * (1 - B + B * dl / avgdl)
            score += idf[t] * (num / denom)
        scores[d["full_name"]] = score

    return scores


def _extract_seed_class_names(bug_text: str) -> List[str]:
    """Extract class names from stack trace and Suspected Location."""
    seeds = []
    # Stack trace: "at org.apache.commons.compress.archivers.tar.TarUtils.verifyCheckSum"
    for m in re.finditer(r"at\s+([\w.]+)\.\w+", bug_text):
        fqcn = m.group(1)
        seeds.append(fqcn)
    # "Suspected Location: org.apache.commons.compress.archivers.tar.TarUtils.verifyCheckSum"
    for m in re.finditer(r"Suspected\s+Location:\s*([\w.]+)", bug_text, re.I):
        fqcn = m.group(1).strip()
        seeds.append(fqcn)
    # Also simple class names from "Class.method" patterns
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9_]*)\.[a-zA-Z0-9_]+\s*\(", bug_text):
        seeds.append(m.group(1))
    return list(dict.fromkeys(seeds))  # dedupe preserving order


def rank_candidates(
    bug_text: str,
    candidates: List[Dict],
    kg,
    all_docs: Optional[List[Dict]] = None,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> List[Dict]:
    """
    Rank candidates using BM25 + graph proximity.

    candidates: list of dicts with at least full_name, file_path (from Cypher or fallback)
    kg: Neo4jKnowledgeGraph instance
    all_docs: optional pre-fetched class documents; if None, fetched from kg

    Returns list of dicts: class_name, file_path, score, bm25_norm, graph_norm
    """
    if not candidates:
        return []

    query_tokens = _tokenize(bug_text)
    if all_docs is None:
        all_docs = kg.get_all_class_documents()

    # Build doc lookup by full_name
    doc_by_fqcn = {d["full_name"]: d for d in all_docs}

    # BM25 only over candidates (subset of all_docs)
    cand_docs = []
    for c in candidates:
        fqcn = c.get("class_name") or c.get("full_name")
        if not fqcn:
            continue
        doc = doc_by_fqcn.get(fqcn)
        if doc:
            cand_docs.append(doc)
        else:
            cand_docs.append({"full_name": fqcn, "doc": fqcn})

    bm25_raw = _bm25_scores(query_tokens, cand_docs)
    max_bm25 = max(bm25_raw.values()) if bm25_raw else 1.0
    bm25_norm = {k: v / max_bm25 if max_bm25 > 0 else 0 for k, v in bm25_raw.items()}

    # Graph scores
    seed_names = _extract_seed_class_names(bug_text)
    # Resolve simple names to FQCNs via kg
    seed_fqcns = []
    for s in seed_names:
        if "." in s:
            seed_fqcns.append(s)
        else:
            matches = kg.query_classes_by_name(s, limit=1)
            if matches:
                seed_fqcns.append(matches[0]["full_name"])

    graph_rows = kg.query_neighborhood_scores(seed_fqcns, max_depth=2, limit=200) if seed_fqcns else []
    graph_by_fqcn = {r["fqcn"]: r["graph_score"] for r in graph_rows}
    # Seeds themselves get graph_score 1.0 (distance 0)
    for s in seed_fqcns:
        graph_by_fqcn[s] = 1.0
    max_graph = max(graph_by_fqcn.values()) if graph_by_fqcn else 1.0
    graph_norm = {k: v / max_graph if max_graph > 0 else 0 for k, v in graph_by_fqcn.items()}

    # Combine scores for candidates
    results = []
    for c in candidates:
        fqcn = c.get("class_name") or c.get("full_name")
        file_path = c.get("file_path", "")
        bm25 = bm25_norm.get(fqcn, 0.0)
        graph = graph_norm.get(fqcn, 0.0)
        score = alpha * bm25 + beta * graph
        results.append({
            "class_name": fqcn,
            "file_path": file_path,
            "score": round(score, 4),
            "bm25_norm": round(bm25, 4),
            "graph_norm": round(graph, 4),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results
