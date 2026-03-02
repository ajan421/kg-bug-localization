"""
Code Parser for Java Projects

Extracts classes, methods, fields, call references, and structural
relationships from Java source files.  Language-agnostic by design:
give it any source directory and it produces a uniform JSON structure
consumed by the Neo4j loader and the bug-localisation pipeline.
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Set
import javalang


class CodeParser:
    """Parse Java source code and extract structured information."""

    def __init__(self, source_dir: str):
        self.source_dir = Path(source_dir)
        self.classes: List[Dict] = []
        self.methods: List[Dict] = []
        self.fields: List[Dict] = []
        self.relationships: List[Dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_directory(self, max_files: int = None) -> Dict:
        """Parse all Java files in *source_dir* (recursively)."""
        java_files = list(self.source_dir.rglob('*.java'))

        if max_files:
            java_files = java_files[:max_files]

        print(f"Found {len(java_files)} Java files to parse")

        parsed_data: Dict = {
            'files': [],
            'total_classes': 0,
            'total_methods': 0,
            'total_fields': 0,
        }

        for i, java_file in enumerate(java_files):
            if i % 50 == 0:
                print(f"Parsing file {i+1}/{len(java_files)}: {java_file.name}")

            file_info = self.parse_java_file(java_file)
            if file_info:
                parsed_data['files'].append(file_info)
                for cls in file_info['classes']:
                    parsed_data['total_classes'] += 1
                    parsed_data['total_methods'] += len(cls.get('methods', []))
                    parsed_data['total_fields'] += len(cls.get('fields', []))

        print(f"\nParsing complete!")
        print(f"Total classes: {parsed_data['total_classes']}")
        print(f"Total methods: {parsed_data['total_methods']}")
        print(f"Total fields: {parsed_data['total_fields']}")

        return parsed_data

    def parse_java_file(self, file_path: Path) -> Dict:
        """Parse a single Java file and return its structure."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            try:
                tree = javalang.parse.parse(content)
            except Exception:
                return self._fallback_parse(file_path, content)

            package = tree.package.name if tree.package else ''
            imports = [imp.path for imp in tree.imports] if tree.imports else []

            file_info: Dict = {
                'file_path': str(file_path.relative_to(self.source_dir)),
                'package': package,
                'imports': imports,
                'classes': [],
            }

            import_map = self._build_import_map(imports, package)

            for _, node in tree.filter(javalang.tree.ClassDeclaration):
                cls = self._extract_class_info(node, package, file_path, content)
                cls['calls'] = self._extract_calls(node, package, import_map)
                file_info['classes'].append(cls)

            for _, node in tree.filter(javalang.tree.InterfaceDeclaration):
                cls = self._extract_interface_info(node, package, file_path, content)
                cls['calls'] = self._extract_calls(node, package, import_map)
                file_info['classes'].append(cls)

            return file_info

        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return None

    # ------------------------------------------------------------------
    # Call extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_import_map(imports: List[str], package: str) -> Dict[str, str]:
        """Map simple class names to FQCNs using import statements."""
        mapping: Dict[str, str] = {}
        for imp in imports:
            simple = imp.rsplit('.', 1)[-1]
            if simple != '*':
                mapping[simple] = imp
        return mapping

    def _extract_calls(self, class_node, package: str,
                       import_map: Dict[str, str]) -> List[str]:
        """Extract FQCNs of classes referenced in method bodies.

        Uses two heuristics:
          1. ``new Foo(...)`` / ``Foo.method(...)`` patterns found by
             walking the javalang AST for MemberReference / MethodInvocation.
          2. Field / parameter / return types.
        """
        referenced: Set[str] = set()

        try:
            for _, node in class_node:
                if isinstance(node, javalang.tree.MemberReference):
                    qualifier = getattr(node, 'qualifier', None)
                    if qualifier and qualifier[0].isupper():
                        referenced.add(qualifier)
                elif isinstance(node, javalang.tree.MethodInvocation):
                    qualifier = getattr(node, 'qualifier', None)
                    if qualifier and isinstance(qualifier, str) and qualifier[0].isupper():
                        referenced.add(qualifier)
                elif isinstance(node, javalang.tree.ClassCreator):
                    type_node = getattr(node, 'type', None)
                    if type_node and hasattr(type_node, 'name'):
                        referenced.add(type_node.name)
                elif isinstance(node, javalang.tree.ReferenceType):
                    if hasattr(node, 'name') and node.name and node.name[0].isupper():
                        referenced.add(node.name)
        except Exception:
            pass

        own_name = class_node.name if hasattr(class_node, 'name') else ''
        fqcns: List[str] = []
        for simple in referenced:
            if simple == own_name:
                continue
            fqcn = import_map.get(simple)
            if fqcn is None and package:
                fqcn = f"{package}.{simple}"
            elif fqcn is None:
                fqcn = simple
            fqcns.append(fqcn)

        return sorted(set(fqcns))

    # ------------------------------------------------------------------
    # Fallback regex parser
    # ------------------------------------------------------------------

    def _fallback_parse(self, file_path: Path, content: str) -> Dict:
        file_info: Dict = {
            'file_path': str(file_path.relative_to(self.source_dir)),
            'package': '',
            'imports': [],
            'classes': [],
        }

        package_match = re.search(r'package\s+([\w.]+);', content)
        if package_match:
            file_info['package'] = package_match.group(1)

        imports = re.findall(r'import\s+([\w.]+);', content)
        file_info['imports'] = imports
        import_map = self._build_import_map(imports, file_info['package'])

        class_matches = re.finditer(
            r'(public|private|protected)?\s*(abstract|final)?\s*(class|interface)\s+(\w+)',
            content,
        )
        for match in class_matches:
            class_name = match.group(4)
            fqcn = (f"{file_info['package']}.{class_name}"
                    if file_info['package'] else class_name)
            calls = self._extract_calls_regex(content, class_name, import_map,
                                              file_info['package'])
            file_info['classes'].append({
                'name': class_name,
                'type': match.group(3),
                'package': file_info['package'],
                'full_name': fqcn,
                'file_path': str(file_path.relative_to(self.source_dir)),
                'modifiers': [],
                'extends': None,
                'implements': [],
                'methods': [],
                'fields': [],
                'calls': calls,
            })

        return file_info

    @staticmethod
    def _extract_calls_regex(content: str, own_name: str,
                             import_map: Dict[str, str],
                             package: str) -> List[str]:
        """Regex-based call extraction used when javalang fails."""
        referenced: Set[str] = set()
        for m in re.finditer(r'new\s+([A-Z]\w+)\s*\(', content):
            referenced.add(m.group(1))
        for m in re.finditer(r'([A-Z]\w+)\s*\.\s*\w+\s*\(', content):
            referenced.add(m.group(1))

        fqcns: List[str] = []
        for simple in referenced:
            if simple == own_name:
                continue
            fqcn = import_map.get(simple)
            if fqcn is None and package:
                fqcn = f"{package}.{simple}"
            elif fqcn is None:
                fqcn = simple
            fqcns.append(fqcn)
        return sorted(set(fqcns))

    # ------------------------------------------------------------------
    # AST-based extractors
    # ------------------------------------------------------------------

    def _extract_class_info(self, node, package: str, file_path: Path,
                            content: str) -> Dict:
        class_info: Dict = {
            'name': node.name,
            'type': 'class',
            'package': package,
            'full_name': f"{package}.{node.name}" if package else node.name,
            'file_path': str(file_path.relative_to(self.source_dir)),
            'modifiers': list(node.modifiers) if node.modifiers else [],
            'extends': node.extends.name if node.extends else None,
            'implements': ([impl.name for impl in node.implements]
                           if node.implements else []),
            'methods': [],
            'fields': [],
            'calls': [],
            'javadoc': (node.documentation
                        if hasattr(node, 'documentation') else None),
        }

        for method in node.methods or []:
            class_info['methods'].append(
                self._extract_method_info(method, class_info['full_name']))

        for field_decl in node.fields or []:
            for declarator in field_decl.declarators:
                class_info['fields'].append({
                    'name': declarator.name,
                    'type': (field_decl.type.name
                             if hasattr(field_decl.type, 'name')
                             else str(field_decl.type)),
                    'modifiers': (list(field_decl.modifiers)
                                  if field_decl.modifiers else []),
                    'class': class_info['full_name'],
                })

        return class_info

    def _extract_interface_info(self, node, package: str, file_path: Path,
                                content: str) -> Dict:
        info: Dict = {
            'name': node.name,
            'type': 'interface',
            'package': package,
            'full_name': f"{package}.{node.name}" if package else node.name,
            'file_path': str(file_path.relative_to(self.source_dir)),
            'modifiers': list(node.modifiers) if node.modifiers else [],
            'extends': ([ext.name for ext in node.extends]
                        if node.extends else []),
            'implements': [],
            'methods': [],
            'fields': [],
            'calls': [],
            'javadoc': (node.documentation
                        if hasattr(node, 'documentation') else None),
        }

        for method in node.methods or []:
            info['methods'].append(
                self._extract_method_info(method, info['full_name']))

        return info

    @staticmethod
    def _extract_method_info(method, class_full_name: str) -> Dict:
        return_type = 'void'
        if method.return_type:
            return_type = (method.return_type.name
                           if hasattr(method.return_type, 'name')
                           else str(method.return_type))

        parameters: List[Dict] = []
        for param in method.parameters or []:
            param_type = (param.type.name
                          if hasattr(param.type, 'name')
                          else str(param.type))
            parameters.append({'name': param.name, 'type': param_type})

        return {
            'name': method.name,
            'return_type': return_type,
            'parameters': parameters,
            'modifiers': list(method.modifiers) if method.modifiers else [],
            'class': class_full_name,
            'javadoc': (method.documentation
                        if hasattr(method, 'documentation') else None),
        }


if __name__ == "__main__":
    import json, sys

    source = sys.argv[1] if len(sys.argv) > 1 else "."
    parser = CodeParser(source)
    parsed_data = parser.parse_directory()

    out_file = sys.argv[2] if len(sys.argv) > 2 else "parsed_code.json"
    with open(out_file, 'w') as f:
        json.dump(parsed_data, f, indent=2)
    print(f"\nSaved parsed data to {out_file}")
