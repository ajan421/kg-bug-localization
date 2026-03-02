"""
Query validation layer between LLM output and Neo4j execution.

- Syntax check (EXPLAIN or driver error handling)
- Schema check (whitelist labels and relationships)
- Forbidden constructs (CREATE, MERGE, DELETE, SET, CALL, APOC.*)
- Timeout (5s)
- Self-heal: on failure, send error + bad query back to LLM and regenerate
"""

import re
from typing import Tuple, Optional

# Whitelist
ALLOWED_LABELS = {"Class", "Method", "Field", "File", "Package"}
ALLOWED_RELS = {"EXTENDS", "IMPLEMENTS", "HAS_METHOD", "HAS_FIELD", "DEFINED_IN", "BELONGS_TO", "CALLS"}

# Forbidden patterns (case-insensitive)
FORBIDDEN_PATTERNS = [
    r"\bCREATE\b",
    r"\bMERGE\b",
    r"\bDELETE\b",
    r"\bDETACH\b",
    r"\bSET\b",
    r"\bREMOVE\b",
    r"\bCALL\s+",
    r"\bAPOC\.",
    r"\bdbms\.",
    r"\badmin\.",
    r"\bDROP\b",
    r"\bFOREACH\b",
]

QUERY_TIMEOUT_MS = 5000


def validate_cypher(cypher: str) -> Tuple[bool, Optional[str]]:
    """
    Validate Cypher query for safety and schema compliance.
    Returns (is_valid, error_message).
    """
    if not cypher or not cypher.strip():
        return False, "Empty query"

    upper = cypher.upper()

    # Forbidden constructs
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, cypher, re.IGNORECASE):
            return False, f"Forbidden construct: {pat}"

    # Schema check: labels in MATCH patterns
    # Match (n:Label) or (n:Label1:Label2)
    label_matches = re.findall(r"\([^)]*:(\w+)[^)]*\)", cypher)
    for lbl in label_matches:
        if lbl not in ALLOWED_LABELS:
            return False, f"Label '{lbl}' not in whitelist: {ALLOWED_LABELS}"

    # Relationship types in patterns like -[:REL_TYPE]- or -[:REL1|REL2]-
    rel_matches = re.findall(r"\[:([^\]]+)\]", cypher)
    for rel_block in rel_matches:
        for rel in rel_block.split("|"):
            rel = rel.strip()
            if rel and rel not in ALLOWED_RELS:
                return False, f"Relationship '{rel}' not in whitelist: {ALLOWED_RELS}"

    return True, None


def run_cypher_safe(driver, cypher: str, params: dict, timeout_ms: int = QUERY_TIMEOUT_MS):
    """
    Run Cypher with timeout and return (records, error).
    On success: (list of records, None)
    On failure: (None, error_message)
    """
    if not driver:
        return None, "No Neo4j driver"

    is_valid, err = validate_cypher(cypher)
    if not is_valid:
        return None, err

    try:
        with driver.session() as session:
            result = session.run(cypher, parameters=params, timeout=timeout_ms / 1000.0)
            records = list(result)
        return records, None
    except Exception as e:
        return None, str(e)
