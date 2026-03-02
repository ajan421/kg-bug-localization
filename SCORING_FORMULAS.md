### Scoring formulas (IR + graph)

This file records the **standard, non‑LLM** formulas we will use to score how suspicious each class is for a given bug report.

---

### 1. Text relevance (BM25)

We treat the bug report as a query q and each class (with its name, full name, methods, etc.) as a document d.  
For each term t in the query:


\text{BM25}(d, q) = \sum_{t \in q} \text{idf}(t) \cdot
  \frac{tf_{t,d} \cdot (k_1 + 1)}
       {tf_{t,d} + k_1 \cdot \bigl(1 - b + b \cdot |d| / \text{avgdl}\bigr)}


Where:

- tf_{t,d}: term frequency of t in document d  
- |d|: length of document d in terms  
- \text{avgdl}: average document length over all classes  
- k_1, b: BM25 hyper‑parameters (typical: k_1 = 1.2, b = 0.75)  
- \text{idf}(t): inverse document frequency of term t


\text{idf}(t) =
  \ln\left(
    \frac{N - df_t + 0.5}{df_t + 0.5} + 1
  \right)


Where:

- N: total number of documents (classes)  
- df_t: number of documents containing term t

We will normalize BM25 scores to [0, 1] per query by dividing by the maximum BM25 over all candidates.

---

### 2. Graph proximity score

Given a set of **seed classes** S (e.g., from stack traces or strongly matching names) and the code graph in Neo4j, we define the **shortest path distance** from a candidate class c to any seed:


\text{dist}(c) = \min_{s \in S}  \text{shortestpathlength}(c, s)


using the edges:

- `EXTENDS`, `IMPLEMENTS`, `CALLS`, and `BELONGS_TO` (via `Package`)

The graph score is:


\text{graphscore}(c) =
  \begin{cases}
    0, & \text{if no path found} 
    \dfrac{1}{1 + \text{dist}(c)}, & \text{otherwise}
  \end{cases}


This maps distance 0 \rightarrow 1.0, distance 1 \rightarrow 0.5, distance 2 \rightarrow 0.33, etc.

We can also normalize graph scores to [0, 1] across candidates per bug if needed.

---

### 3. Final suspiciousness score

For each candidate class c, we combine text and graph evidence with **fixed weights**:


\text{score}(c) =
  \alpha \cdot \text{bm25norm}(c)

- \beta \cdot \text{graphscorenorm}(c)


Where:

- \text{bm25norm}(c) \in [0, 1]: BM25 score normalized over candidates  
- \text{graphscorenorm}(c) \in [0, 1]: graph score normalized over candidates  
- \alpha, \beta \ge 0, \alpha + \beta = 1

Initial default (to be tuned later on a validation set):

- \alpha = 0.7  (text relevance dominates)  
- \beta = 0.3   (graph proximity as secondary signal)

These formulas are **deterministic and reproducible**; the LLM is only used to:

1. Select or filter the candidate set via Cypher queries over the KG.
2. (Optionally) suggest better seed classes or query refinements.

