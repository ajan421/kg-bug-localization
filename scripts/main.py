"""
Bug localization pipeline: parse code → Neo4j KG → LLM Cypher → validate → rank (BM25 + graph).

Usage:
    python main.py
    python scripts/main.py
"""

import json
from pathlib import Path

import requests

from code_parser import CodeParser
from neo4j_loader import Neo4jKnowledgeGraph
from llm_cypher import generate_cypher_from_bug, regenerate_cypher_with_error
from query_validator import run_cypher_safe
from ranker import rank_candidates


PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "aspectj" / "weaver"
PARSED_FILE = PROJECT_ROOT / "outputs" / "json" / "code_structure.json"
BUG_REPORTS_DIR = PROJECT_ROOT / "bug_reports"
MAX_SELF_HEAL_RETRIES = 1


def build_kg() -> Neo4jKnowledgeGraph:
    """Parse code (if needed) and load it into Neo4j as a knowledge graph."""
    if not PARSED_FILE.exists():
        parser = CodeParser(str(SRC_DIR))
        parsed = parser.parse_directory()
        PARSED_FILE.parent.mkdir(parents=True, exist_ok=True)
        PARSED_FILE.write_text(json.dumps(parsed, indent=2))

    with PARSED_FILE.open(encoding="utf-8") as f:
        parsed_data = json.load(f)

    kg = Neo4jKnowledgeGraph()
    if not kg.driver:
        raise RuntimeError("Neo4j not available. Please start the database first.")

    kg.clear_database()
    kg.create_indexes()
    kg.load_parsed_data(parsed_data)
    return kg


def _get_candidates_from_cypher(bug_text: str, kg: Neo4jKnowledgeGraph) -> list:
    """Get candidate classes via LLM Cypher with validation and self-heal."""
    try:
        cypher, params = generate_cypher_from_bug(bug_text)
    except (ValueError, json.JSONDecodeError, requests.exceptions.RequestException) as e:
        print(f"[!] LLM failed: {e}")
        return _fallback_candidates(kg)
    for attempt in range(MAX_SELF_HEAL_RETRIES + 1):
        records, err = run_cypher_safe(kg.driver, cypher, params)
        if err is None:
            break
        if attempt < MAX_SELF_HEAL_RETRIES:
            cypher, params = regenerate_cypher_with_error(bug_text, cypher, err)
        else:
            print(f"[!] Cypher failed after retries: {err}")
            return _fallback_candidates(kg)
    return [dict(r) for r in records] if records else _fallback_candidates(kg)


def _fallback_candidates(kg: Neo4jKnowledgeGraph) -> list:
    """Fallback: return all classes when Cypher fails or returns nothing."""
    docs = kg.get_all_class_documents()
    return [{"class_name": d["full_name"], "file_path": d["file_path"]} for d in docs]


def run_bug_report(bug_file: Path, kg: Neo4jKnowledgeGraph) -> None:
    """Load bug report, get candidates via Cypher, rank with BM25+graph, print results."""
    bug_text = bug_file.read_text(encoding="utf-8")
    candidates = _get_candidates_from_cypher(bug_text, kg)

    if not candidates:
        print(f"\n[!] No candidates for {bug_file.name}")
        return

    ranked = rank_candidates(bug_text, candidates, kg)

    print("\n============================================================")
    print(f"BUG REPORT: {bug_file.name}")
    print("------------------------------------------------------------")
    print(f"Ranked {len(ranked)} candidate(s) (BM25 + graph, α=0.7 β=0.3):")
    for i, r in enumerate(ranked[:15], 1):
        print(f"  {i}. {r['class_name']} | {r['file_path']} | score={r['score']} (bm25={r['bm25_norm']} graph={r['graph_norm']})")


def main() -> None:
    kg = build_kg()
    try:
        bug_files = sorted(BUG_REPORTS_DIR.glob("*.txt"))
        if not bug_files:
            print(f"No .txt bug reports in {BUG_REPORTS_DIR}")
            return

        for bf in bug_files:
            run_bug_report(bf, kg)
    finally:
        kg.close()


if __name__ == "__main__":
    main()
