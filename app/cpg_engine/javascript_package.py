"""Package-level JavaScript / TypeScript CPG Builder and Cross-Module Graph.

Resolves package.json metadata, ESM/CommonJS imports/exports, re-export chains,
public API entrypoints, callbacks, promises, event listeners, and inter-module
call/DFG edges while strictly failing closed on dynamic or opaque constructs.

Lifecycle script execution (preinstall/postinstall) is strictly prohibited.
"""

from __future__ import annotations

import json
import os
import posixpath
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Set, Tuple

import tree_sitter
import tree_sitter_javascript
import tree_sitter_typescript

from app.cpg_engine.ast_dataflow import CPGEdge, CPGGraph, CPGNode, NodeType
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder

TS_EXTRACTOR_SCRIPT = Path(__file__).resolve().parent / "ts_api_extractor.cjs"


def run_offline_ts_extractor(package_dir: Path | str, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
    """Runs the offline TypeScript Compiler API extractor subprocess on a package directory.
    
    Fails closed and returns None if Node.js or the offline typescript compiler module is missing.
    """
    pkg_p = Path(package_dir).resolve()
    if not pkg_p.exists() or not pkg_p.is_dir():
        return None
    if not TS_EXTRACTOR_SCRIPT.exists():
        return None
    cmd = ["node", str(TS_EXTRACTOR_SCRIPT), "--dir", str(pkg_p)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            if isinstance(data, dict) and "public_api" in data:
                return data
    except Exception:
        return None
    return None


SUPPORTED_JS_EXTENSIONS = (
    ".js",
    ".cjs",
    ".mjs",
    ".ts",
    ".cts",
    ".mts",
    ".json",
)

INDEX_CANDIDATES = (
    "index.js",
    "index.cjs",
    "index.mjs",
    "index.ts",
    "index.cts",
    "index.mts",
)


@dataclass
class PackageJsonMetadata:
    """Parsed package.json specification."""
    name: str = ""
    version: str = "0.0.0"
    main: str = "index.js"
    module: Optional[str] = None
    types: Optional[str] = None
    browser: Optional[Any] = None
    exports: Dict[str, Any] = field(default_factory=dict)
    browser_map: Dict[str, Any] = field(default_factory=dict)
    entry_files: List[str] = field(default_factory=list)
    raw_dict: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: str | Dict[str, Any]) -> PackageJsonMetadata:
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)

        # Enforce security rule: strictly ignore lifecycle scripts
        scripts = data.get("scripts", {})
        if any(k in scripts for k in ("preinstall", "install", "postinstall", "prepublish")):
            pass

        name = str(data.get("name", "unnamed-package"))
        version = str(data.get("version", "1.0.0"))
        main = str(data.get("main", "index.js"))
        module = str(data["module"]) if "module" in data else None
        types = str(data.get("types", data.get("typings", ""))) or None
        browser = data.get("browser")
        raw_exports = data.get("exports", {})

        entry_files: List[str] = []
        browser_map: Dict[str, Any] = {}

        def _normalize_entry(p: str) -> str:
            p = p.strip()
            while p.startswith("./"):
                p = p[2:]
            return p

        # 1. Parse browser field
        if isinstance(browser, str):
            norm_b = _normalize_entry(browser)
            entry_files.append(norm_b)
            browser_map["."] = norm_b
            browser_map["./"] = norm_b
        elif isinstance(browser, dict):
            for k, v in browser.items():
                k_norm = _normalize_entry(k)
                if isinstance(v, str):
                    v_norm = _normalize_entry(v)
                    browser_map[k] = v_norm
                    browser_map[f"./{k_norm}"] = v_norm
                    browser_map[k_norm] = v_norm
                    entry_files.append(v_norm)
                elif v is False:
                    browser_map[k] = False
                    browser_map[f"./{k_norm}"] = False
                    browser_map[k_norm] = False

        # 2. Parse exports field if available (supports conditions & subpaths)
        normalized_exports: Dict[str, Any] = {}
        if isinstance(raw_exports, str):
            normalized_exports["."] = raw_exports
            entry_files.append(_normalize_entry(raw_exports))
        elif isinstance(raw_exports, dict):
            # A Node exports object is either a condition map or a subpath map;
            # mixing condition keys and './...' keys is invalid. Treat it as a
            # root condition map only when every key is a condition key.
            condition_names = {"import", "require", "types", "default", "node", "browser"}
            is_root_conditional = bool(raw_exports) and all(k in condition_names for k in raw_exports)
            if is_root_conditional:
                for cond in ("import", "require", "types", "default", "node", "browser"):
                    if cond in raw_exports and isinstance(raw_exports[cond], str):
                        target_entry = _normalize_entry(raw_exports[cond])
                        entry_files.append(target_entry)
                        if "." not in normalized_exports:
                            normalized_exports["."] = raw_exports[cond]
                        normalized_exports[f"._{cond}"] = raw_exports[cond]
            else:
                for subpath, target in raw_exports.items():
                    normalized_exports[subpath] = target
                    if isinstance(target, str):
                        entry_files.append(_normalize_entry(target))
                    elif isinstance(target, dict):
                        for cond in ("import", "require", "types", "default", "node", "browser"):
                            if cond in target and isinstance(target[cond], str):
                                entry_files.append(_normalize_entry(target[cond]))

        # 3. Main and module entrypoints
        if main:
            entry_files.append(_normalize_entry(main))
        if module:
            entry_files.append(_normalize_entry(module))

        # Dedup entry files while preserving order, excluding non-runtime .d.ts declaration files
        unique_entries = [
            f for f in dict.fromkeys(entry_files)
            if not f.endswith(".d.ts")
        ]
        if not unique_entries:
            unique_entries = ["index.js"]

        return cls(
            name=name,
            version=version,
            main=main,
            module=module,
            types=types,
            browser=browser,
            exports=normalized_exports,
            browser_map=browser_map,
            entry_files=unique_entries,
            raw_dict=data,
        )


@dataclass
class ExportSymbol:
    """An exported symbol from a module or package entrypoint."""
    name: str                   # Exported name (e.g. 'parse', 'default', 'Client')
    local_name: str             # Local identifier in defining module
    defining_file: str          # File where symbol is actually implemented
    defining_node_id: Optional[int] = None
    is_default: bool = False
    is_reexport: bool = False
    reexport_source_file: Optional[str] = None
    is_class: bool = False
    is_function: bool = False
    is_public_api: bool = False # Reachable from package entrypoint
    # Enhanced signature & contract fields (populated via TS Compiler API or AST):
    arity: int = 0
    required_arity: int = 0
    parameters: List[str] = field(default_factory=list)
    has_callback: bool = False
    prototype_methods: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ImportSymbol:
    """An imported symbol in a module."""
    imported_name: str          # Name in source module (or 'default', '*')
    local_name: str             # Bound name in this module
    source_module_specifier: str
    resolved_file: Optional[str] = None
    line_num: int = 1


@dataclass
class CallArgumentBinding:
    """Exact AST argument-to-parameter binding with index and arity."""
    arg_index: int
    argument_node_id: Optional[int]
    argument_expression: str
    callee_param_name: str
    callee_param_node_id: Optional[int] = None
    is_default_fallback: bool = False
    is_rest: bool = False
    is_destructured: bool = False
    argument_source_node_ids: List[int] = field(default_factory=list)

    @property
    def source_node_ids(self) -> List[int]:
        return self.argument_source_node_ids or ([self.argument_node_id] if self.argument_node_id is not None else [])


@dataclass
class InterModuleCallEdge:
    """Call edge connecting a caller node in one file to a callee node in another."""
    caller_file: str
    caller_node_id: int
    callee_file: str
    callee_function_node_id: int
    call_expression: str
    argument_node_ids: List[int] = field(default_factory=list)
    argument_expressions: List[str] = field(default_factory=list)
    argument_bindings: List[CallArgumentBinding] = field(default_factory=list)
    return_target_node_id: Optional[int] = None
    return_source_node_ids: List[int] = field(default_factory=list)
    has_arity_or_binding_ambiguity: bool = False


class JavaScriptPackageGraph:
    """Multi-file package graph for JavaScript and TypeScript libraries."""

    def __init__(self, package_meta: Optional[PackageJsonMetadata] = None) -> None:
        self.metadata = package_meta or PackageJsonMetadata()
        self.file_subgraphs: Dict[str, CPGGraph] = {}
        self.file_raw_codes: Dict[str, str] = {}
        self.exports_by_file: Dict[str, Dict[str, ExportSymbol]] = {}
        self.imports_by_file: Dict[str, List[ImportSymbol]] = {}
        self.public_api_table: Dict[str, ExportSymbol] = {}
        self.inter_module_call_edges: List[InterModuleCallEdge] = []
        self.cross_module_dfg_edges: List[CPGEdge] = []
        self.has_dynamic_opaque_construct: bool = False
        self.dynamic_construct_details: List[str] = []
        self.unresolved_dependencies: List[str] = []

    @classmethod
    def build_from_files(
        cls,
        files: Dict[str, str],
        package_dir: Optional[str | Path] = None,
        enable_ts_compiler: bool = True,
    ) -> JavaScriptPackageGraph:
        """Constructs a JavaScriptPackageGraph from an in-memory dictionary of file contents."""
        pkg_json_raw = files.get("package.json")
        meta = PackageJsonMetadata.parse(pkg_json_raw) if pkg_json_raw else PackageJsonMetadata()
        graph = cls(package_meta=meta)

        # 1. Ingest executable JS/TS only. Package JSON and documentation are
        # metadata, not JavaScript programs, and must not create graph facts.
        node_id_offset = 0
        for raw_path, code in files.items():
            norm_path = raw_path.replace("\\", "/")
            if norm_path == "package.json":
                continue
            if not isinstance(code, str) or not norm_path.lower().endswith(SUPPORTED_JS_EXTENSIONS):
                continue
            if norm_path.lower().endswith(".json"):
                continue
            lang = "typescript" if norm_path.endswith((".ts", ".tsx", ".mts", ".cts")) else "javascript"
            cpg_builder = JavaScriptCPGBuilder(raw_code=code, file_path=norm_path, language=lang, start_node_id=node_id_offset)
            subgraph = cpg_builder.build()
            node_id_offset += len(subgraph.nodes) + 10
            graph.file_subgraphs[norm_path] = subgraph
            graph.file_raw_codes[norm_path] = code
            graph.exports_by_file[norm_path] = {}
            graph.imports_by_file[norm_path] = []

        # 2. Extract AST exports, imports, and detect dynamic constructs
        for file_path, code in graph.file_raw_codes.items():
            graph._analyze_file_ast(file_path, code)

        # 3. Resolve import specifiers to target file paths
        graph._resolve_all_imports()

        # 4. Resolve re-export chains to final defining files and build public API table
        graph._build_public_api_table()

        # 5. Build inter-module call edges and DFG dataflow links
        graph._build_inter_module_call_edges()

        # 6. Hybrid enhancement: enrich signatures and unblock missing contracts via TS Compiler API
        if enable_ts_compiler:
            graph._integrate_ts_compiler_signatures(package_dir=package_dir)

        return graph

    @classmethod
    def build_from_package_dir(
        cls,
        package_dir: str | Path,
        enable_ts_compiler: bool = True,
    ) -> JavaScriptPackageGraph:
        """Constructs graph directly from an on-disk package directory with fast directory pruning."""
        pkg_path = Path(package_dir).resolve()
        files: Dict[str, str] = {}
        ignored_dirs = {"node_modules", ".git", ".hg", ".svn", "test", "tests", "__tests__", "example", "examples", "coverage", ".nyc_output"}
        for root_dir, dirs, filenames in os.walk(pkg_path):
            dirs[:] = [d for d in dirs if d not in ignored_dirs and not d.startswith(".")]
            for f in filenames:
                ext = PurePosixPath(f).suffix.lower()
                rel = (Path(root_dir) / f).relative_to(pkg_path).as_posix()
                if f.lower() == "package.json":
                    try:
                        files["package.json"] = (Path(root_dir) / f).read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        pass
                elif ext in SUPPORTED_JS_EXTENSIONS and not f.lower().endswith(".d.ts"):
                    try:
                        files[rel] = (Path(root_dir) / f).read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        pass
        return cls.build_from_files(files, package_dir=pkg_path, enable_ts_compiler=enable_ts_compiler)

    def _analyze_file_ast(self, file_path: str, code: str) -> None:
        """Parses exports, imports, and flags opaque dynamic language features."""
        lang = "typescript" if file_path.endswith((".ts", ".tsx", ".mts", ".cts")) else "javascript"
        grammar = tree_sitter_javascript.language() if lang == "javascript" else tree_sitter_typescript.language_typescript()
        parser = tree_sitter.Parser(tree_sitter.Language(grammar))
        tree = parser.parse(code.encode("utf-8"))
        root = tree.root_node

        cpg = self.file_subgraphs.get(file_path)

        def _text(n: Optional[tree_sitter.Node]) -> str:
            if n is None:
                return ""
            return code.encode("utf-8")[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

        def _find_defining_node_id(sym_name: str) -> Optional[int]:
            if not cpg:
                return None
            if sym_name in cpg.function_nodes:
                return cpg.function_nodes[sym_name]
            for nid, node in cpg.nodes.items():
                if sym_name in node.var_defs:
                    return nid
            return None

        stack = [root]
        while stack:
            n = stack.pop()

            # Dynamic / Opaque feature checks:
            # 1. eval / new Function
            if n.type == "call_expression":
                fn_node = n.child_by_field_name("function")
                fn_text = _text(fn_node)
                if fn_text in ("eval", "new Function", "Function") or "eval(" in _text(n):
                    self.has_dynamic_opaque_construct = True
                    self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: eval() construct")

                # Dynamic import: import(x) or import(`./plugins/${name}.js`)
                if fn_text == "import":
                    args = n.child_by_field_name("arguments")
                    if args and args.named_child_count > 0:
                        first_arg = args.named_child(0)
                        if first_arg:
                            arg_text = _text(first_arg)
                            if first_arg.type in ("template_string", "template_literal") and ("${" in arg_text or any(c.type == "template_substitution" for c in first_arg.children)):
                                self.has_dynamic_opaque_construct = True
                                self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: Dynamic template string import()")
                            elif first_arg.type not in ("string", "template_string", "template_literal"):
                                self.has_dynamic_opaque_construct = True
                                self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: Dynamic variable import()")

            # 2. Proxy creation
            if n.type == "new_expression":
                ctor = n.child_by_field_name("constructor")
                if ctor and _text(ctor) in ("Proxy", "window.Proxy", "global.Proxy"):
                    self.has_dynamic_opaque_construct = True
                    self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: Proxy() meta-object")

            # 3. ESM import statement: import { a, b as c } from './foo'
            if n.type == "import_statement":
                src_node = n.child_by_field_name("source")
                src_val = _text(src_node).strip("'\"`")
                for child in n.named_children:
                    if child.type == "import_clause":
                        for clause_child in child.named_children:
                            if clause_child.type == "identifier":
                                self.imports_by_file[file_path].append(ImportSymbol(
                                    imported_name="default",
                                    local_name=_text(clause_child),
                                    source_module_specifier=src_val,
                                    line_num=n.start_point[0] + 1
                                ))
                            elif clause_child.type == "named_imports":
                                for spec in clause_child.named_children:
                                    if spec.type == "import_specifier":
                                        orig = spec.child_by_field_name("name")
                                        alias = spec.child_by_field_name("alias")
                                        orig_name = _text(orig)
                                        loc_name = _text(alias) if alias else orig_name
                                        self.imports_by_file[file_path].append(ImportSymbol(
                                            imported_name=orig_name,
                                            local_name=loc_name,
                                            source_module_specifier=src_val,
                                            line_num=n.start_point[0] + 1
                                        ))
                            elif clause_child.type == "namespace_import":
                                id_node = clause_child.named_child(0)
                                if id_node:
                                    self.imports_by_file[file_path].append(ImportSymbol(
                                        imported_name="*",
                                        local_name=_text(id_node),
                                        source_module_specifier=src_val,
                                        line_num=n.start_point[0] + 1
                                    ))

            # 4. ESM export statement: export { a }, export const b = 1, export default fn, export * from './foo'
            if n.type == "export_statement":
                src_node = n.child_by_field_name("source")
                src_val = _text(src_node).strip("'\"`") if src_node else None

                if src_val and ("*" in _text(n) or any(c.type == "*" for c in n.named_children)):
                    self.exports_by_file[file_path]["*"] = ExportSymbol(
                        name="*", local_name="*", defining_file=file_path,
                        is_reexport=True, reexport_source_file=src_val
                    )

                decl = n.child_by_field_name("declaration")
                if decl:
                    if decl.type in ("function_declaration", "generator_function_declaration"):
                        name_n = decl.child_by_field_name("name")
                        if name_n:
                            sym_name = _text(name_n)
                            nid = _find_defining_node_id(sym_name)
                            self.exports_by_file[file_path][sym_name] = ExportSymbol(
                                name=sym_name, local_name=sym_name, defining_file=file_path,
                                defining_node_id=nid, is_function=True
                            )
                    elif decl.type == "class_declaration":
                        name_n = decl.child_by_field_name("name")
                        if name_n:
                            sym_name = _text(name_n)
                            nid = _find_defining_node_id(sym_name)
                            self.exports_by_file[file_path][sym_name] = ExportSymbol(
                                name=sym_name, local_name=sym_name, defining_file=file_path,
                                defining_node_id=nid, is_class=True
                            )
                    elif decl.type in ("lexical_declaration", "variable_declaration"):
                        for decl_child in decl.named_children:
                            if decl_child.type == "variable_declarator":
                                name_n = decl_child.child_by_field_name("name")
                                if name_n:
                                    sym_name = _text(name_n)
                                    nid = _find_defining_node_id(sym_name)
                                    is_fn = False
                                    is_cls = False
                                    init_n = decl_child.child_by_field_name("value")
                                    if init_n and init_n.type in ("function_expression", "arrow_function"):
                                        is_fn = True
                                    elif cpg and nid in cpg.nodes:
                                        target_node = cpg.nodes[nid]
                                        is_fn = target_node.node_type == NodeType.FUNCTION_DEF or sym_name in cpg.function_nodes
                                        is_cls = target_node.node_type == NodeType.CLASS_DEF
                                    elif cpg and sym_name in cpg.function_nodes:
                                        is_fn = True
                                    self.exports_by_file[file_path][sym_name] = ExportSymbol(
                                        name=sym_name, local_name=sym_name, defining_file=file_path,
                                        defining_node_id=nid, is_function=is_fn, is_class=is_cls
                                    )

                for child in n.named_children:
                    if child.type == "export_clause":
                        for spec in child.named_children:
                            if spec.type == "export_specifier":
                                orig = spec.child_by_field_name("name")
                                alias = spec.child_by_field_name("alias")
                                orig_name = _text(orig)
                                export_name = _text(alias) if alias else orig_name
                                if src_val:
                                    self.exports_by_file[file_path][export_name] = ExportSymbol(
                                        name=export_name, local_name=orig_name, defining_file=file_path,
                                        is_reexport=True, reexport_source_file=src_val
                                    )
                                else:
                                    nid = _find_defining_node_id(orig_name)
                                    is_fn = False
                                    is_cls = False
                                    if cpg and nid in cpg.nodes:
                                        target_node = cpg.nodes[nid]
                                        is_fn = target_node.node_type == NodeType.FUNCTION_DEF or orig_name in cpg.function_nodes
                                        is_cls = target_node.node_type == NodeType.CLASS_DEF
                                    elif cpg and orig_name in cpg.function_nodes:
                                        is_fn = True
                                    self.exports_by_file[file_path][export_name] = ExportSymbol(
                                        name=export_name, local_name=orig_name, defining_file=file_path,
                                        defining_node_id=nid, is_function=is_fn, is_class=is_cls
                                    )
                    elif child.type == "default" or "default" in _text(n):
                        val_node = n.child_by_field_name("value") or decl
                        local_name = _text(val_node).strip() if val_node else "default"
                        is_fn = False
                        is_cls = False
                        if val_node and val_node.type in ("function_expression", "arrow_function", "function_declaration"):
                            is_fn = True
                        elif val_node and val_node.type == "class_declaration":
                            is_cls = True
                        nid = _find_defining_node_id(local_name)
                        if cpg and nid in cpg.nodes:
                            target_node = cpg.nodes[nid]
                            is_fn = is_fn or target_node.node_type == NodeType.FUNCTION_DEF or local_name in cpg.function_nodes
                            is_cls = is_cls or target_node.node_type == NodeType.CLASS_DEF
                        elif cpg and local_name in cpg.function_nodes:
                            is_fn = True
                        self.exports_by_file[file_path]["default"] = ExportSymbol(
                            name="default", local_name=local_name, defining_file=file_path,
                            defining_node_id=nid, is_default=True, is_function=is_fn, is_class=is_cls
                        )

            # 5. CommonJS require: const foo = require('./bar')
            if n.type == "call_expression":
                fn_node = n.child_by_field_name("function")
                if fn_node and _text(fn_node) == "require":
                    args = n.child_by_field_name("arguments")
                    if args and args.named_child_count > 0:
                        first_arg = args.named_child(0)
                        if first_arg:
                            arg_text = _text(first_arg)
                            if first_arg.type in ("template_string", "template_literal") and ("${" in arg_text or any(c.type == "template_substitution" for c in first_arg.children)):
                                self.has_dynamic_opaque_construct = True
                                self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: Dynamic template string require()")
                            elif first_arg.type not in ("string", "template_string", "template_literal"):
                                self.has_dynamic_opaque_construct = True
                                self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: Dynamic variable require()")
                            else:
                                req_path = arg_text.strip("'\"`")
                                if req_path.endswith(".node"):
                                    self.has_dynamic_opaque_construct = True
                                    self.dynamic_construct_details.append(f"{file_path}:{n.start_point[0]+1}: Native addon .node require")

                                parent = n.parent
                                if parent and parent.type == "variable_declarator":
                                    lhs = parent.child_by_field_name("name")
                                    if lhs:
                                        if lhs.type == "identifier":
                                            self.imports_by_file[file_path].append(ImportSymbol(
                                                imported_name="*",
                                                local_name=_text(lhs),
                                                source_module_specifier=req_path,
                                                line_num=n.start_point[0] + 1
                                            ))
                                        elif lhs.type == "object_pattern":
                                            for prop in lhs.named_children:
                                                key_n = prop.child_by_field_name("key") or prop.child_by_field_name("name") or prop
                                                val_n = prop.child_by_field_name("value") or prop.child_by_field_name("name") or prop
                                                prop_name = _text(key_n).strip()
                                                alias = _text(val_n).strip()
                                                self.imports_by_file[file_path].append(ImportSymbol(
                                                    imported_name=prop_name,
                                                    local_name=alias,
                                                    source_module_specifier=req_path,
                                                    line_num=n.start_point[0] + 1
                                                ))
                                elif parent and parent.type == "assignment_expression":
                                    lhs = parent.child_by_field_name("left")
                                    if lhs:
                                        lhs_text = _text(lhs).strip()
                                        if lhs_text == "module.exports":
                                            self.imports_by_file[file_path].append(ImportSymbol(
                                                imported_name="*",
                                                local_name="module.exports",
                                                source_module_specifier=req_path,
                                                line_num=n.start_point[0] + 1
                                            ))
                                        elif lhs_text.startswith("module.exports.") or lhs_text.startswith("exports."):
                                            prop = lhs_text.split(".", 2)[-1]
                                            self.imports_by_file[file_path].append(ImportSymbol(
                                                imported_name="*",
                                                local_name=prop,
                                                source_module_specifier=req_path,
                                                line_num=n.start_point[0] + 1
                                            ))
                                        elif lhs.type == "identifier":
                                            self.imports_by_file[file_path].append(ImportSymbol(
                                                imported_name="*",
                                                local_name=lhs_text,
                                                source_module_specifier=req_path,
                                                line_num=n.start_point[0] + 1
                                            ))

            # 6. CommonJS exports: module.exports = ..., module.exports.foo = ..., exports.foo = ...
            if n.type == "assignment_expression":
                left = n.child_by_field_name("left")
                right = n.child_by_field_name("right")
                left_text = _text(left).strip()
                if left_text == "module.exports":
                    if right and right.type == "call_expression" and _text(right.child_by_field_name("function")) == "require":
                        r_args = right.child_by_field_name("arguments")
                        if r_args and r_args.named_child_count > 0:
                            fwd_target = _text(r_args.named_child(0)).strip("'\"`")
                            self.exports_by_file[file_path]["*"] = ExportSymbol(
                                name="*", local_name="*", defining_file=file_path,
                                is_reexport=True, reexport_source_file=fwd_target
                            )
                    elif right and right.type == "object":
                        for pair in right.named_children:
                            if pair.type in ("pair", "shorthand_property_identifier"):
                                k = _text(pair.child_by_field_name("key") or pair).strip("\"'")
                                v_node = pair.child_by_field_name("value") or pair
                                if v_node.type == "call_expression" and _text(v_node.child_by_field_name("function")) == "require":
                                    v_args = v_node.child_by_field_name("arguments")
                                    if v_args and v_args.named_child_count > 0:
                                        fwd_target = _text(v_args.named_child(0)).strip("'\"`")
                                        self.exports_by_file[file_path][k] = ExportSymbol(
                                            name=k, local_name=k, defining_file=file_path,
                                            is_reexport=True, reexport_source_file=fwd_target
                                        )
                                        continue
                                is_fn = False
                                is_cls = False
                                if v_node.type in ("function_expression", "arrow_function"):
                                    v = k
                                    nid = _find_defining_node_id(k)
                                    is_fn = True
                                elif v_node.type in ("class", "class_declaration"):
                                    cls_name = _text(v_node.child_by_field_name("name")).strip() if v_node.child_by_field_name("name") else k
                                    v = cls_name or k
                                    nid = _find_defining_node_id(v)
                                    is_cls = True
                                else:
                                    v = _text(v_node).strip()
                                    nid = _find_defining_node_id(v)
                                    if cpg and nid in cpg.nodes:
                                        target_node = cpg.nodes[nid]
                                        is_fn = target_node.node_type == NodeType.FUNCTION_DEF or v in cpg.function_nodes
                                        is_cls = target_node.node_type == NodeType.CLASS_DEF
                                    elif cpg and v in cpg.function_nodes:
                                        is_fn = True
                                self.exports_by_file[file_path][k] = ExportSymbol(
                                    name=k, local_name=v, defining_file=file_path, defining_node_id=nid,
                                    is_function=is_fn, is_class=is_cls
                                )
                    elif right and right.type in ("function_expression", "arrow_function"):
                        fn_name = _text(right.child_by_field_name("name")).strip() if right.child_by_field_name("name") else "default"
                        nid = _find_defining_node_id(fn_name)
                        self.exports_by_file[file_path]["default"] = ExportSymbol(
                            name="default", local_name=fn_name, defining_file=file_path,
                            defining_node_id=nid, is_default=True, is_function=True
                        )
                    elif right and right.type in ("class", "class_declaration"):
                        cls_name = _text(right.child_by_field_name("name")).strip() if right.child_by_field_name("name") else "default"
                        nid = _find_defining_node_id(cls_name)
                        self.exports_by_file[file_path]["default"] = ExportSymbol(
                            name="default", local_name=cls_name, defining_file=file_path,
                            defining_node_id=nid, is_default=True, is_class=True
                        )
                    else:
                        local_val = _text(right).strip()
                        nid = _find_defining_node_id(local_val)
                        is_fn = False
                        is_cls = False
                        if cpg and nid in cpg.nodes:
                            target_node = cpg.nodes[nid]
                            is_fn = target_node.node_type == NodeType.FUNCTION_DEF or local_val in cpg.function_nodes
                            is_cls = target_node.node_type == NodeType.CLASS_DEF
                        elif cpg and local_val in cpg.function_nodes:
                            is_fn = True
                        self.exports_by_file[file_path]["default"] = ExportSymbol(
                            name="default", local_name=local_val, defining_file=file_path,
                            defining_node_id=nid, is_default=True, is_function=is_fn, is_class=is_cls
                        )
                elif left_text.startswith("module.exports.") or left_text.startswith("exports."):
                    prop = left_text.split(".", 2)[-1]
                    if right and right.type == "call_expression" and _text(right.child_by_field_name("function")) == "require":
                        r_args = right.child_by_field_name("arguments")
                        if r_args and r_args.named_child_count > 0:
                            fwd_target = _text(r_args.named_child(0)).strip("'\"`")
                            self.exports_by_file[file_path][prop] = ExportSymbol(
                                name=prop, local_name=prop, defining_file=file_path,
                                is_reexport=True, reexport_source_file=fwd_target
                            )
                            continue
                    is_fn = False
                    is_cls = False
                    if right and right.type in ("function_expression", "arrow_function"):
                        local_val = prop
                        nid = _find_defining_node_id(prop)
                        is_fn = True
                    elif right and right.type in ("class", "class_declaration"):
                        cls_name = _text(right.child_by_field_name("name")).strip() if right.child_by_field_name("name") else prop
                        local_val = cls_name or prop
                        nid = _find_defining_node_id(local_val)
                        is_cls = True
                    else:
                        local_val = _text(right).strip()
                        nid = _find_defining_node_id(local_val)
                        if cpg and nid in cpg.nodes:
                            target_node = cpg.nodes[nid]
                            is_fn = target_node.node_type == NodeType.FUNCTION_DEF or local_val in cpg.function_nodes
                            is_cls = target_node.node_type == NodeType.CLASS_DEF
                        elif cpg and local_val in cpg.function_nodes:
                            is_fn = True
                    self.exports_by_file[file_path][prop] = ExportSymbol(
                        name=prop, local_name=local_val, defining_file=file_path, defining_node_id=nid,
                        is_function=is_fn, is_class=is_cls
                    )

            stack.extend(reversed(n.named_children))

    def _resolve_module_path(self, from_file: str, specifier: str) -> Optional[str]:
        """Resolves relative, browser-mapped, and subpath import specifiers against known package files."""
        is_package_root_resolved = False

        # 1. Package.json subpath / wildcard exports matching (e.g. "./utils/*" or "./helper")
        if specifier in self.metadata.exports:
            target = self.metadata.exports[specifier]
            if isinstance(target, str):
                specifier = target
                is_package_root_resolved = True
        else:
            norm_spec = specifier if specifier.startswith("./") else f"./{specifier}"
            for pat, target in self.metadata.exports.items():
                if "*" in pat and isinstance(target, str):
                    prefix = pat.split("*")[0]
                    suffix = pat.split("*")[1] if len(pat.split("*")) > 1 else ""
                    if norm_spec.startswith(prefix) and (not suffix or norm_spec.endswith(suffix)):
                        wildcard_val = norm_spec[len(prefix):len(norm_spec)-len(suffix) if suffix else None]
                        specifier = target.replace("*", wildcard_val)
                        is_package_root_resolved = True
                        break

        # 2. Browser field substitution for direct specifier
        if specifier in self.metadata.browser_map:
            b_target = self.metadata.browser_map[specifier]
            if b_target is False:
                return None
            if isinstance(b_target, str) and b_target:
                specifier = b_target

        # 3. Path normalization with posixpath.normpath
        if is_package_root_resolved:
            target_path = posixpath.normpath(specifier.lstrip("./"))
        else:
            if not specifier.startswith("."):
                return None  # External package import
            from_dir = posixpath.dirname(from_file)
            target_path = posixpath.normpath(posixpath.join(from_dir, specifier))

        while target_path.startswith("./"):
            target_path = target_path[2:]
        while target_path.startswith("/"):
            target_path = target_path[1:]
        # ``require('./')`` and ``import './'`` resolve to the directory's
        # index module.  ``normpath`` returns '.', which must not be retained
        # as a literal prefix (otherwise './index.js' never matches the
        # package graph key 'index.js').
        if target_path == ".":
            target_path = ""

        # Check browser field substitution for normalized target_path
        for b_cand in (target_path, f"./{target_path}"):
            if b_cand in self.metadata.browser_map:
                b_target = self.metadata.browser_map[b_cand]
                if b_target is False:
                    return None
                if isinstance(b_target, str) and b_target:
                    target_path = posixpath.normpath(b_target.lstrip("./"))
                    break

        candidates = [target_path] if target_path else []
        for ext in SUPPORTED_JS_EXTENSIONS:
            if target_path:
                candidates.append(f"{target_path}{ext}")
        for idx in INDEX_CANDIDATES:
            candidates.append(f"{target_path}/{idx}" if target_path else idx)

        for cand in candidates:
            if cand in self.file_subgraphs:
                return cand

        self.unresolved_dependencies.append(f"From {from_file}: unresolved {specifier}")
        return None

    def _resolve_all_imports(self) -> None:
        """Resolves imported symbols to target files."""
        for file_path, import_list in self.imports_by_file.items():
            for imp in import_list:
                resolved = self._resolve_module_path(file_path, imp.source_module_specifier)
                imp.resolved_file = resolved
                if not resolved and imp.source_module_specifier.startswith("."):
                    self.has_dynamic_opaque_construct = True
                    self.dynamic_construct_details.append(f"{file_path}: unresolved relative module {imp.source_module_specifier}")

    def _build_public_api_table(self) -> None:
        """Resolves re-export chains starting from package entrypoint files."""
        entry_files: List[str] = []
        for cand in self.metadata.entry_files:
            resolved = self._resolve_module_path("package.json", f"./{cand}") or cand
            if resolved in self.file_subgraphs:
                entry_files.append(resolved)

        if not entry_files:
            for fallback in ("index.js", "index.ts", "index.mjs", "index.cjs", "lib/index.js", "src/index.ts", "src/index.js"):
                if fallback in self.file_subgraphs:
                    entry_files.append(fallback)
                    break

        # Follow exports and re-exports from entry files
        for entry_file in entry_files:
            exports = self.exports_by_file.get(entry_file, {})
            for name, exp in list(exports.items()):
                if name == "*":
                    target_file = self._resolve_module_path(entry_file, exp.reexport_source_file or "")
                    if target_file and target_file in self.exports_by_file:
                        for sub_name, sub_exp in self.exports_by_file[target_file].items():
                            if sub_name != "*":
                                final_exp = self._trace_export(sub_exp, target_file, visited=set())
                                if final_exp:
                                    final_exp.is_public_api = True
                                    self.public_api_table[sub_name] = final_exp
                else:
                    # Check if local_name in this file is actually imported from elsewhere
                    imp_match = next((imp for imp in self.imports_by_file.get(entry_file, []) if imp.local_name == exp.local_name), None)
                    if imp_match and imp_match.resolved_file:
                        exp.is_reexport = True
                        exp.reexport_source_file = imp_match.source_module_specifier
                        exp.defining_file = imp_match.resolved_file

                    final_exp = self._trace_export(exp, entry_file, visited=set())
                    if final_exp:
                        final_exp.is_public_api = True
                        self.public_api_table[name] = final_exp

    def _trace_export(self, exp: ExportSymbol, from_file: str, visited: Set[Tuple[str, str]], depth: int = 0) -> Optional[ExportSymbol]:
        """Recursively traces re-exported symbols across file boundaries with circular detection."""
        key = (from_file, exp.name)
        if key in visited or depth > 10:
            self.has_dynamic_opaque_construct = True
            self.dynamic_construct_details.append(f"Circular or excessive re-export chain at {from_file}:{exp.name}")
            return exp
        visited.add(key)

        if not exp.is_reexport or not exp.reexport_source_file:
            return exp

        target_file = self._resolve_module_path(from_file, exp.reexport_source_file)
        if not target_file:
            return exp

        target_exports = self.exports_by_file.get(target_file, {})
        target_exp = target_exports.get(exp.local_name) or target_exports.get("default")
        if target_exp:
            resolved = self._trace_export(target_exp, target_file, visited, depth + 1)
            if resolved:
                if exp.defining_node_id is None and resolved.defining_node_id is not None:
                    exp.defining_node_id = resolved.defining_node_id
                    exp.defining_file = resolved.defining_file
                if not exp.is_function and resolved.is_function:
                    exp.is_function = True
                if not exp.is_class and resolved.is_class:
                    exp.is_class = True
                return resolved
        return exp

    def _integrate_ts_compiler_signatures(self, package_dir: Optional[Path | str] = None) -> None:
        """Enriches public API table with TypeScript Compiler API extracted signatures and exports.
        
        Dual-engine seamless fallback:
        - If TS Compiler API is available and succeeds, public APIs, Arity, parameters,
          callbacks, and prototype methods are fully attached, unblocking packages with
          complex CommonJS/ESM/TS re-exports (e.g. tslib.__exportStar, chained assignments).
        - If Node/TS is unavailable or errors, silently preserves existing Tree-sitter public API table.
        """
        ts_data = None
        temp_dir = None
        try:
            if package_dir:
                p_dir = Path(package_dir)
                if p_dir.exists() and p_dir.is_dir():
                    ts_data = run_offline_ts_extractor(p_dir)
            elif len(self.file_raw_codes) > 0:
                has_callable = any(sym.is_function for sym in self.public_api_table.values())
                has_reexport_star = any("__exportStar" in c for c in self.file_raw_codes.values())
                has_prototypes = any(".prototype." in c for c in self.file_raw_codes.values())
                if not has_callable or has_reexport_star or has_prototypes:
                    temp_dir = tempfile.TemporaryDirectory()
                    td_path = Path(temp_dir.name)
                    for fpath, code in self.file_raw_codes.items():
                        dest = td_path / fpath
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(code, encoding="utf-8", errors="replace")
                    if (td_path / "package.json").exists() or len(self.file_raw_codes) > 0:
                        ts_data = run_offline_ts_extractor(td_path)

            if not ts_data or not ts_data.get("public_api"):
                return

            for api in ts_data.get("public_api", []):
                name = api["name"]
                def_file = api.get("defining_file", "")
                arity = api.get("arity", 0)
                req_arity = api.get("required_arity", 0)
                params = [p["name"] for p in api.get("parameters", [])]
                has_cb = api.get("has_callback", False)
                methods = api.get("methods", [])

                if name in self.public_api_table:
                    sym = self.public_api_table[name]
                    sym.arity = arity
                    sym.required_arity = req_arity
                    sym.parameters = params
                    sym.has_callback = has_cb
                    sym.prototype_methods = methods
                    if api.get("is_function"):
                        sym.is_function = True
                    if api.get("is_class"):
                        sym.is_class = True
                    if not sym.defining_file and def_file:
                        sym.defining_file = def_file
                else:
                    sym = ExportSymbol(
                        name=name,
                        local_name=name,
                        defining_file=def_file,
                        is_default=(name == "default"),
                        is_function=api.get("is_function", False),
                        is_class=api.get("is_class", False),
                        is_public_api=True,
                        arity=arity,
                        required_arity=req_arity,
                        parameters=params,
                        has_callback=has_cb,
                        prototype_methods=methods,
                    )
                    sub = self.file_subgraphs.get(def_file)
                    if sub and name in sub.function_nodes:
                        sym.defining_node_id = sub.function_nodes[name]
                    self.public_api_table[name] = sym

            for cls_info in ts_data.get("prototype_classes", []):
                cls_name = cls_info["class_name"]
                for sym in self.public_api_table.values():
                    if sym.name == cls_name or sym.local_name == cls_name:
                        sym.prototype_methods = cls_info.get("methods", [])
        except Exception:
            pass
        finally:
            if temp_dir:
                try:
                    temp_dir.cleanup()
                except Exception:
                    pass

    def _build_inter_module_call_edges(self) -> None:
        """Detects calls between files and constructs inter-module call and DFG edges with exact AST argument list binding."""
        for caller_file, subgraph in self.file_subgraphs.items():
            imports = self.imports_by_file.get(caller_file, [])
            import_map: Dict[str, Tuple[str, str]] = {}
            for imp in imports:
                if imp.resolved_file:
                    import_map[imp.local_name] = (imp.resolved_file, imp.imported_name)

            for caller_nid, caller_node in subgraph.nodes.items():
                for call_name in caller_node.calls:
                    base_name = call_name.split(".")[0]
                    if base_name in import_map:
                        callee_file, orig_name = import_map[base_name]
                        callee_subgraph = self.file_subgraphs.get(callee_file)
                        if not callee_subgraph:
                            continue

                        target_fn_name = orig_name if orig_name != "*" else (call_name.split(".", 1)[1] if "." in call_name else "default")
                        callee_fn_nid = None
                        callee_fn_node = None
                        if target_fn_name in callee_subgraph.function_nodes:
                            callee_fn_nid = callee_subgraph.function_nodes[target_fn_name]
                            callee_fn_node = callee_subgraph.nodes.get(callee_fn_nid)
                        elif target_fn_name in self.exports_by_file.get(callee_file, {}):
                            exp = self.exports_by_file[callee_file][target_fn_name]
                            if exp.defining_node_id is not None and exp.defining_file in self.file_subgraphs:
                                callee_file = exp.defining_file
                                callee_subgraph = self.file_subgraphs[callee_file]
                                callee_fn_nid = exp.defining_node_id
                                callee_fn_node = callee_subgraph.nodes.get(callee_fn_nid)
                        if callee_fn_nid is None:
                            for nid, cnode in callee_subgraph.nodes.items():
                                if cnode.node_type == NodeType.FUNCTION_DEF and target_fn_name in cnode.var_defs:
                                    callee_fn_nid = nid
                                    callee_fn_node = cnode
                                    break
                                elif target_fn_name in cnode.var_defs:
                                    callee_fn_nid = nid
                                    callee_fn_node = cnode
                                    break

                        if callee_fn_nid is not None and callee_fn_node is not None:
                            named_args: List[tree_sitter.Node] = []
                            call_ast: Optional[tree_sitter.Node] = None
                            if caller_node.ast_node:
                                caller_code_bytes = self.file_raw_codes[caller_file].encode("utf-8")

                                def _ast_text(node: Optional[tree_sitter.Node]) -> str:
                                    if node is None:
                                        return ""
                                    return caller_code_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

                                stack = [caller_node.ast_node]
                                while stack:
                                    child = stack.pop()
                                    if child.type == "call_expression":
                                        fn = child.child_by_field_name("function")
                                        if _ast_text(fn).strip() == call_name:
                                            call_ast = child
                                            break
                                    stack.extend(reversed(child.named_children))
                                if call_ast is not None:
                                    args_n = call_ast.child_by_field_name("arguments")
                                    named_args = list(args_n.named_children) if args_n else []

                            arg_expressions: List[str] = []
                            arg_node_ids: List[int] = []
                            arg_source_ids: List[Optional[int]] = []
                            arg_source_sets: List[List[int]] = []
                            caller_code_bytes = self.file_raw_codes[caller_file].encode("utf-8")
                            has_ambiguity = call_ast is None

                            for a_idx, a_node in enumerate(named_args):
                                a_text = caller_code_bytes[a_node.start_byte:a_node.end_byte].decode("utf-8", errors="replace").strip()
                                arg_expressions.append(a_text)
                                matching_node: Optional[CPGNode] = None
                                source_ids: Set[int] = set()
                                if a_node.type in {"identifier", "property_identifier"}:
                                    # Use the caller's reaching definitions, not
                                    # the last textual assignment. A branch join
                                    # may have multiple valid sources. Preserve all
                                    # of them; the legacy singular field stays empty.
                                    source_ids = {
                                        edge.source_id for edge in subgraph.edges
                                        if edge.edge_type == "DFG"
                                        and edge.target_id == caller_nid
                                        and edge.variable == a_text
                                    }
                                    if len(source_ids) == 1:
                                        matching_node = subgraph.nodes[next(iter(source_ids))]
                                elif a_node.type in {"string", "number", "true", "false", "null", "undefined"}:
                                    matching_node = caller_node
                                else:
                                    has_ambiguity = True

                                source_id = matching_node.node_id if matching_node else None
                                if source_id is not None:
                                    source_ids.add(source_id)
                                arg_source_sets.append(sorted(source_ids))
                                arg_source_ids.append(source_id)
                                if source_ids:
                                    arg_node_ids.extend(sorted(source_ids))
                                else:
                                    has_ambiguity = True

                            param_nodes = [
                                pnode for pnode in callee_subgraph.nodes.values()
                                if pnode.node_type == NodeType.PARAMETER and pnode.scope_qualname == callee_fn_node.scope_qualname
                            ]

                            bindings: List[CallArgumentBinding] = []
                            if len(arg_expressions) != len(param_nodes):
                                has_ambiguity = True

                            for a_idx, a_expr in enumerate(arg_expressions):
                                if a_expr.startswith("..."):
                                    has_ambiguity = True
                                p_node = param_nodes[a_idx] if a_idx < len(param_nodes) else None
                                p_name = p_node.var_defs[0] if (p_node and p_node.var_defs) else f"param_{a_idx}"
                                b = CallArgumentBinding(
                                    arg_index=a_idx,
                                    argument_node_id=arg_source_ids[a_idx],
                                    argument_source_node_ids=arg_source_sets[a_idx],
                                    argument_expression=a_expr,
                                    callee_param_name=p_name,
                                    callee_param_node_id=p_node.node_id if p_node else None,
                                    is_rest=bool(p_name.startswith("...")),
                                    is_destructured=bool("{" in p_name or "[" in p_name),
                                )
                                bindings.append(b)

                                if p_node:
                                    for source_id in arg_source_sets[a_idx]:
                                        if source_id not in p_node.dfg_sources:
                                            p_node.dfg_sources.append(source_id)
                                        self.cross_module_dfg_edges.append(CPGEdge(source_id, p_node.node_id, "DFG", p_name))
                                    if arg_source_sets[a_idx]:
                                        p_node.param_in_edges.append((caller_nid, a_idx))

                            if len(arg_expressions) < len(param_nodes):
                                for p_idx in range(len(arg_expressions), len(param_nodes)):
                                    p_node = param_nodes[p_idx]
                                    has_default = "=" in p_node.raw_code
                                    if not has_default:
                                        has_ambiguity = True

                            ret_nodes = [
                                rnode for rnode in callee_subgraph.nodes.values()
                                if rnode.node_type == NodeType.RETURN_VAL
                                and rnode.scope_qualname == callee_fn_node.scope_qualname
                                and (callee_subgraph.effective_function_returns is None
                                     or rnode.node_id in callee_subgraph.effective_function_returns.get(callee_fn_node.scope_qualname, ()))
                            ]
                            for ret_node in ret_nodes:
                                caller_node.dfg_sources.append(ret_node.node_id)
                                ret_node.return_out_edges.append(caller_nid)
                                self.cross_module_dfg_edges.append(CPGEdge(ret_node.node_id, caller_nid, "DFG", "return"))

                            self.inter_module_call_edges.append(InterModuleCallEdge(
                                caller_file=caller_file,
                                caller_node_id=caller_nid,
                                callee_file=callee_file,
                                callee_function_node_id=callee_fn_nid,
                                call_expression=call_name,
                                argument_node_ids=arg_node_ids,
                                argument_expressions=arg_expressions,
                                argument_bindings=bindings,
                                return_target_node_id=caller_nid if ret_nodes else None,
                                return_source_node_ids=[node.node_id for node in ret_nodes],
                                has_arity_or_binding_ambiguity=has_ambiguity,
                            ))

    def analyze_logic_evidence(self):
        """Run the evidence-first source logic analyzer for this package.

        The import is intentionally local: the evidence analyzer imports the
        package graph dataclasses and would otherwise create a module cycle.
        This method exposes the new path without changing the legacy
        ``LibraryContractSolver`` compatibility API.
        """

        from app.cpg_engine.semantic_logic_evidence import SemanticLogicEvidenceAnalyzer

        return SemanticLogicEvidenceAnalyzer().analyze(self)

    def analyze_logic_model(self, checkpoint, *, contract, device="cpu"):
        """Explicit trained pair-model entrypoint; never substitutes a rule score."""
        from app.logic_pair_model import infer_logic
        return infer_logic(self.file_raw_codes, checkpoint, contract=contract, device=device)
