"""
Neo4j Knowledge Graph Loader

Creates and queries a knowledge graph from parsed Java (or any language) code
in Neo4j.  The graph stores:
  - Class / Interface nodes with file paths
  - Method and Field nodes linked to their owning class
  - Structural edges: EXTENDS, IMPLEMENTS, BELONGS_TO, DEFINED_IN
  - Call-graph edges: CALLS (class-to-class, derived from method bodies)

Query helpers expose graph-proximity scoring used by the multi-agent pipeline.
"""

from neo4j import GraphDatabase
import json
from typing import Dict, List, Optional, Tuple
import os


class Neo4jKnowledgeGraph:
    """Build and query a code knowledge graph in Neo4j."""

    def __init__(self, uri: str = "neo4j://127.0.0.1:7687",
                 user: str = "neo4j",
                 password: str = "password"):
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
            self.verify_connectivity()
            print("[+] Connected to Neo4j")
        except Exception as e:
            print(f"[-] Could not connect to Neo4j: {e}")
            print("\nTo start Neo4j:")
            print("1. Download Neo4j Desktop: https://neo4j.com/download/")
            print("2. Create a database with password 'password'")
            print("3. Start the database")
            self.driver = None

    def verify_connectivity(self):
        with self.driver.session() as session:
            result = session.run("RETURN 1")
            result.single()

    def close(self):
        if self.driver:
            self.driver.close()

    def clear_database(self):
        if not self.driver:
            return
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            print("[+] Cleared database")

    def create_indexes(self):
        if not self.driver:
            return
        with self.driver.session() as session:
            session.run("CREATE INDEX IF NOT EXISTS FOR (c:Class) ON (c.full_name)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (c:Class) ON (c.name)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (m:Method) ON (m.signature)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (f:Field) ON (f.name)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (p:Package) ON (p.name)")
            session.run("CREATE INDEX IF NOT EXISTS FOR (file:File) ON (file.path)")
            print("[+] Created indexes")

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_parsed_data(self, parsed_data: Dict):
        """Load parsed code data into Neo4j including CALLS edges."""
        if not self.driver:
            print("[-] No Neo4j connection available")
            return

        calls_count = 0
        with self.driver.session() as session:
            for file_info in parsed_data['files']:
                self._create_file_node(session, file_info)

                if file_info.get('package'):
                    self._create_package_node(session, file_info['package'])

                for cls_info in file_info['classes']:
                    self._create_class_node(session, cls_info)

                    for method_info in cls_info.get('methods', []):
                        self._create_method_node(session, method_info)

                    for field_info in cls_info.get('fields', []):
                        self._create_field_node(session, field_info)

                    for called_fqcn in cls_info.get('calls', []):
                        self._create_calls_edge(session, cls_info['full_name'], called_fqcn)
                        calls_count += 1

        print(f"[+] Loaded {parsed_data['total_classes']} classes, "
              f"{parsed_data['total_methods']} methods, "
              f"{parsed_data['total_fields']} fields, "
              f"{calls_count} CALLS edges into Neo4j")
    
    def _create_file_node(self, session, file_info: Dict):
        """Create a file node"""
        session.run("""
            MERGE (f:File {path: $path})
            SET f.package = $package
        """, path=file_info['file_path'], package=file_info['package'])
    
    def _create_package_node(self, session, package_name: str):
        """Create a package node"""
        session.run("""
            MERGE (p:Package {name: $name})
        """, name=package_name)
    
    def _create_class_node(self, session, cls_info: Dict):
        """Create a class node with relationships"""
        # Skip if missing required fields
        if not cls_info.get('full_name') or not cls_info.get('name'):
            return
        
        # Create class node
        session.run("""
            MERGE (c:Class {full_name: $full_name})
            SET c.name = $name,
                c.type = $type,
                c.package = $package,
                c.file_path = $file_path,
                c.modifiers = $modifiers,
                c.javadoc = $javadoc
        """, 
            full_name=cls_info.get('full_name', ''),
            name=cls_info.get('name', ''),
            type=cls_info.get('type', 'class'),
            package=cls_info.get('package', ''),
            file_path=cls_info.get('file_path', ''),
            modifiers=cls_info.get('modifiers', []),
            javadoc=cls_info.get('javadoc', '')
        )
        
        # Link to file
        session.run("""
            MATCH (c:Class {full_name: $full_name})
            MATCH (f:File {path: $file_path})
            MERGE (c)-[:DEFINED_IN]->(f)
        """, full_name=cls_info['full_name'], file_path=cls_info['file_path'])
        
        # Link to package
        if cls_info['package']:
            session.run("""
                MATCH (c:Class {full_name: $full_name})
                MATCH (p:Package {name: $package})
                MERGE (c)-[:BELONGS_TO]->(p)
            """, full_name=cls_info['full_name'], package=cls_info['package'])
        
        # Create inheritance relationship
        if cls_info.get('extends'):
            parent_full_name = f"{cls_info['package']}.{cls_info['extends']}" if '.' not in cls_info['extends'] else cls_info['extends']
            session.run("""
                MATCH (c:Class {full_name: $full_name})
                MERGE (parent:Class {full_name: $parent_full_name})
                MERGE (c)-[:EXTENDS]->(parent)
            """, full_name=cls_info['full_name'], parent_full_name=parent_full_name)
        
        # Create implementation relationships
        for interface in cls_info.get('implements', []):
            interface_full_name = f"{cls_info['package']}.{interface}" if '.' not in interface else interface
            session.run("""
                MATCH (c:Class {full_name: $full_name})
                MERGE (i:Class {full_name: $interface_full_name})
                MERGE (c)-[:IMPLEMENTS]->(i)
            """, full_name=cls_info['full_name'], interface_full_name=interface_full_name)
    
    def _create_method_node(self, session, method_info: Dict):
        """Create a method node"""
        signature = self._create_method_signature(method_info)
        param_types = [p['type'] for p in method_info['parameters']]
        
        session.run("""
            MERGE (m:Method {signature: $signature})
            SET m.name = $name,
                m.return_type = $return_type,
                m.class = $class_name,
                m.modifiers = $modifiers,
                m.param_types = $param_types,
                m.javadoc = $javadoc
        """,
            signature=signature,
            name=method_info['name'],
            return_type=method_info['return_type'],
            class_name=method_info['class'],
            modifiers=method_info['modifiers'],
            param_types=param_types,
            javadoc=method_info.get('javadoc', '')
        )
        
        # Link to class
        session.run("""
            MATCH (m:Method {signature: $signature})
            MATCH (c:Class {full_name: $class_name})
            MERGE (c)-[:HAS_METHOD]->(m)
        """, signature=signature, class_name=method_info['class'])
    
    def _create_field_node(self, session, field_info: Dict):
        """Create a field node"""
        field_id = f"{field_info['class']}.{field_info['name']}"
        
        session.run("""
            MERGE (f:Field {id: $id})
            SET f.name = $name,
                f.type = $type,
                f.class = $class_name,
                f.modifiers = $modifiers
        """,
            id=field_id,
            name=field_info['name'],
            type=field_info['type'],
            class_name=field_info['class'],
            modifiers=field_info['modifiers']
        )
        
        # Link to class
        session.run("""
            MATCH (f:Field {id: $id})
            MATCH (c:Class {full_name: $class_name})
            MERGE (c)-[:HAS_FIELD]->(f)
        """, id=field_id, class_name=field_info['class'])
    
    def _create_calls_edge(self, session, caller_fqcn: str, callee_fqcn: str):
        """Create a CALLS edge between two classes."""
        if not caller_fqcn or not callee_fqcn or caller_fqcn == callee_fqcn:
            return
        session.run("""
            MATCH (a:Class {full_name: $caller})
            MERGE (b:Class {full_name: $callee})
            MERGE (a)-[:CALLS]->(b)
        """, caller=caller_fqcn, callee=callee_fqcn)

    def _create_method_signature(self, method_info: Dict) -> str:
        params = ', '.join([p['type'] for p in method_info['parameters']])
        return f"{method_info['class']}.{method_info['name']}({params})"

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def query_classes_by_name(self, class_name: str, limit: int = 10) -> List[Dict]:
        """Search for classes whose simple name matches *class_name*."""
        if not self.driver:
            return []
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Class)
                WHERE c.name = $class_name
                RETURN c.full_name as full_name, c.name as name,
                       c.file_path as file_path, c.javadoc as javadoc
                LIMIT $limit
            """, class_name=class_name, limit=limit)
            records = [dict(r) for r in result]

        if not records:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (c:Class)
                    WHERE c.name CONTAINS $class_name
                    RETURN c.full_name as full_name, c.name as name,
                           c.file_path as file_path, c.javadoc as javadoc
                    LIMIT $limit
                """, class_name=class_name, limit=limit)
                records = [dict(r) for r in result]
        return records

    def query_class_by_fqcn(self, full_name: str) -> Optional[Dict]:
        """Look up a single class by its fully-qualified name."""
        if not self.driver:
            return None
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Class {full_name: $full_name})
                RETURN c.full_name as full_name, c.name as name,
                       c.file_path as file_path
            """, full_name=full_name)
            record = result.single()
            return dict(record) if record else None

    def query_class_source_path(self, full_name: str) -> Optional[str]:
        """Return the source file path for a class (or None)."""
        info = self.query_class_by_fqcn(full_name)
        if info:
            return info.get('file_path') or None
        return None

    def query_methods_by_name(self, method_name: str) -> List[Dict]:
        if not self.driver:
            return []
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Class)-[:HAS_METHOD]->(m:Method)
                WHERE m.name CONTAINS $method_name
                RETURN m.signature as signature, m.name as name,
                       m.return_type as return_type, c.full_name as class_name,
                       c.file_path as file_path
                LIMIT 10
            """, method_name=method_name)
            return [dict(record) for record in result]

    def query_related_classes(self, class_name: str) -> List[Dict]:
        """Find classes related to *class_name* via structural edges."""
        if not self.driver:
            return []
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Class {full_name: $class_name})
                OPTIONAL MATCH (c)-[r:EXTENDS|IMPLEMENTS|CALLS]-(related:Class)
                RETURN DISTINCT related.full_name as full_name,
                       related.name as name, type(r) as relationship
                LIMIT 30
            """, class_name=class_name)
            return [dict(record) for record in result]

    def get_all_class_documents(self) -> List[Dict]:
        """Return all classes with full_name, file_path, and doc text for BM25.
        doc = class name + full_name + method names + javadoc.
        """
        if not self.driver:
            return []
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Class)
                OPTIONAL MATCH (c)-[:HAS_METHOD]->(m:Method)
                WITH c, collect(DISTINCT m.name) AS method_names
                RETURN c.full_name AS full_name,
                       c.name AS name,
                       c.file_path AS file_path,
                       c.javadoc AS javadoc,
                       method_names
            """)
            rows = []
            for r in result:
                doc_parts = [
                    r["name"] or "",
                    r["full_name"] or "",
                    (r["javadoc"] or "")[:500],
                    " ".join(r["method_names"] or []),
                ]
                rows.append({
                    "full_name": r["full_name"],
                    "file_path": r["file_path"],
                    "doc": " ".join(doc_parts).strip(),
                })
            return rows

    def query_neighborhood_scores(
        self,
        seed_fqcns: List[str],
        max_depth: int = 2,
        limit: int = 100
    ) -> List[Dict]:
        """Graph-proximity scoring: BFS from *seed_fqcns* up to *max_depth* hops.

        Returns candidates ranked by inverse shortest-path distance from any
        seed class.  Score = 1 / (1 + min_distance).

        The traversal follows EXTENDS, IMPLEMENTS, CALLS and
        BELONGS_TO->Package<-BELONGS_TO (same-package) edges.
        """
        if not self.driver or not seed_fqcns:
            return []

        with self.driver.session() as session:
            result = session.run("""
                UNWIND $seeds AS seed_name
                MATCH (seed:Class {full_name: seed_name})
                CALL {
                    WITH seed
                    MATCH path = (seed)-[:EXTENDS|IMPLEMENTS|CALLS|BELONGS_TO*1..""" + str(max_depth) + """]-(neighbor:Class)
                    WHERE neighbor.full_name <> seed.full_name
                    RETURN neighbor.full_name AS fqcn,
                           neighbor.name       AS name,
                           neighbor.file_path   AS file_path,
                           length(path)         AS dist
                }
                RETURN fqcn, name, file_path, min(dist) AS min_dist
                ORDER BY min_dist ASC
                LIMIT $limit
            """, seeds=seed_fqcns, limit=limit)
            rows = [dict(r) for r in result]

        for row in rows:
            row['graph_score'] = 1.0 / (1.0 + row['min_dist'])
        return rows

    def query_test_classes(self) -> List[Dict]:
        """Return classes that look like test classes (name contains 'Test')."""
        if not self.driver:
            return []
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Class)
                WHERE c.name CONTAINS 'Test'
                OPTIONAL MATCH (c)-[:CALLS]->(target:Class)
                RETURN c.full_name as test_fqcn, c.name as test_name,
                       collect(DISTINCT target.name) as tested_classes
            """)
            return [dict(r) for r in result]

    def graph_stats(self) -> Dict:
        """Return basic graph statistics for logging."""
        if not self.driver:
            return {}
        with self.driver.session() as session:
            nodes = session.run("MATCH (n) RETURN count(n) as cnt").single()['cnt']
            edges = session.run("MATCH ()-[r]->() RETURN count(r) as cnt").single()['cnt']
            classes = session.run("MATCH (c:Class) RETURN count(c) as cnt").single()['cnt']
            calls = session.run(
                "MATCH ()-[r:CALLS]->() RETURN count(r) as cnt"
            ).single()['cnt']
        return {
            'total_nodes': nodes,
            'total_edges': edges,
            'classes': classes,
            'calls_edges': calls,
        }


if __name__ == "__main__":
    kg = Neo4jKnowledgeGraph()

    if kg.driver:
        if os.path.exists('parsed_code.json'):
            with open('parsed_code.json', 'r') as f:
                parsed_data = json.load(f)

            print("\nClearing database...")
            kg.clear_database()

            print("\nCreating indexes...")
            kg.create_indexes()

            print("\nLoading data into Neo4j...")
            kg.load_parsed_data(parsed_data)

            stats = kg.graph_stats()
            print(f"\n[+] Knowledge graph created: {stats}")
        else:
            print("[-] parsed_code.json not found. Run code_parser.py first.")

    kg.close()

