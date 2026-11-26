"""Statement-level Tree-sitter CPG adapter for JavaScript and TypeScript.

This adapter is intentionally small and proof-oriented. It records real CFG
edges, lexical function scopes, parameter-to-use DFG edges, branch
dependencies, and parser-backed semantic facts consumed by BSIR.
Recognition of a method name never constitutes a safe proof.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import tree_sitter
import tree_sitter_javascript
import tree_sitter_typescript

from app.cpg_engine.ast_dataflow import CPGEdge, CPGGraph, CPGNode, NodeType
from app.cpg_engine.js_tree_limits import exceeds_javascript_ast_depth
from app.cpg_engine.source_coordinates import ByteCoordinates

class JavaScriptCPGBuilder:
    def __init__(self, raw_code: str, file_path: str = "", language: str = "javascript", start_node_id: int = 0) -> None:
        self.raw_code = raw_code
        # Tree-sitter coordinates are byte offsets.  Encoding the complete
        # source on every _text() call turns large bundles into an accidental
        # O(nodes * source_bytes) hot path.  Keep one immutable byte view so
        # all source slices remain byte-exact without changing parser facts.
        self._raw_bytes = raw_code.encode("utf-8")
        self._coordinates = ByteCoordinates(self._raw_bytes)
        self.file_path = file_path
        self.language = language
        self.graph = CPGGraph(file_path=file_path, raw_source_code=raw_code, language=language)
        self._node_id_counter = start_node_id
        self._scope_stack: List[str] = []
        self._cfg_incoming: List[int] = []
        self._defs: Dict[str, List[int]] = {}
        self._controls: List[Tuple[int, str]] = []
        self._locks: List[int] = []
        self._containers: List[int] = []
        self._loop_stack: List[Dict[str, Any]] = []
        self._throw_stack: List[List[int]] = []
        self._return_stack: List[List[int]] = []
        self._return_completion_tails: Dict[str, List[int]] = {}
        self.graph.effective_function_returns = {}
        self.graph.effective_function_throws = {}
        self._function_throw_nodes: Dict[str, List[int]] = {}
        self._jump_cleanup_stack: List[Dict[str, Any]] = []
        self._function_registry: Dict[str, List[int]] = {}
        self._function_param_nodes: Dict[str, List[int]] = {}
        self._function_return_nodes: Dict[str, List[int]] = {}
        self._call_sites: List[int] = []
        self._call_site_nodes: Dict[int, List[tree_sitter.Node]] = {}
        self._edge_keys: Set[Tuple[int, int, str, Optional[str]]] = set()

    def _next_id(self) -> int:
        value = self._node_id_counter
        self._node_id_counter += 1
        return value

    def _text(self, node: Optional[tree_sitter.Node]) -> str:
        if node is None:
            return ""
        return self._raw_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _named(self, node: Optional[tree_sitter.Node]) -> List[tree_sitter.Node]:
        return list(node.named_children) if node is not None else []

    def _parameter_nodes(self, node: tree_sitter.Node) -> List[tree_sitter.Node]:
        """Return formal parameter nodes with their own source spans.

        Keeping the parameter node (rather than reusing the function node) is
        important for two reasons: a parameter can be mapped to an argument
        without line-order heuristics, and destructured/default parameters
        retain the exact syntax that introduced them.
        """

        params = self._field(node, "parameters") or self._field(node, "parameter")
        if params is None:
            return []
        # Tree-sitter exposes comments inside ``(/* docs */ value)`` as named
        # children.  A comment is not a formal argument: treating it as one
        # shifts every positional binding and fabricates PARAMETER/DFG facts.
        return ([child for child in self._named(params) if child.type != "comment"]
                if params.type == "formal_parameters" else [params])

    def _field(self, node: tree_sitter.Node, name: str) -> Optional[tree_sitter.Node]:
        try:
            return node.child_by_field_name(name)
        except Exception:
            return None

    def _scope(self) -> str:
        return ".".join(self._scope_stack)

    def _ids(self, node: Optional[tree_sitter.Node]) -> Set[str]:
        if node is None:
            return set()
        result: Set[str] = set()
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type in {"function_expression", "arrow_function", "method_definition", "function_declaration"}:
                continue
            if current.type in {"identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern", "private_property_identifier"}:
                value = self._text(current)
                if value:
                    result.add(value)
            stack.extend(reversed(current.named_children))
        return result

    def _first_id(self, node: Optional[tree_sitter.Node]) -> str:
        if node is None:
            return ""
        if node.type in {"identifier", "property_identifier", "private_property_identifier"}:
            return self._text(node)
        for child in node.named_children:
            value = self._first_id(child)
            if value:
                return value
        return ""

    def _binding_names(self, node: Optional[tree_sitter.Node]) -> List[str]:
        """Extract introduced bindings, excluding keys and default values."""
        if node is None:
            return []
        if node.type in {"identifier", "shorthand_property_identifier_pattern"}:
            return [self._text(node)]
        if node.type in {"pair_pattern", "assignment_pattern", "object_assignment_pattern"}:
            target = self._field(node, "value") if node.type == "pair_pattern" else self._field(node, "left")
            return self._binding_names(target)
        if node.type in {"required_parameter", "optional_parameter"}:
            return self._binding_names(self._field(node, "pattern"))
        result: List[str] = []
        for child in node.named_children:
            if child.type in {"type_annotation", "property_identifier"}:
                continue
            result.extend(self._binding_names(child))
        return list(dict.fromkeys(result))

    def _pattern_default_nodes(self, node: Optional[tree_sitter.Node]) -> List[tree_sitter.Node]:
        """Find default-value expression nodes inside destructuring or parameter patterns."""
        if node is None:
            return []
        defaults: List[tree_sitter.Node] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type in {"assignment_pattern", "object_assignment_pattern"}:
                right = self._field(current, "right") or self._field(current, "value")
                if right is not None:
                    defaults.append(right)
                left = self._field(current, "left")
                if left is not None:
                    stack.append(left)
                continue
            if current.type in {"function_expression", "arrow_function", "method_definition", "function_declaration"}:
                continue
            stack.extend(reversed(current.named_children))
        return defaults

    def _logical_operator(self, node: Optional[tree_sitter.Node]) -> Optional[str]:
        """Return logical short-circuit operator ('&&', '||', '??') if node is a short-circuit expression."""
        if node is None or node.type != "binary_expression":
            return None
        op = self._text(self._field(node, "operator")).strip()
        if op in {"&&", "||", "??"}:
            return op
        for child in node.children:
            if child.type in {"&&", "||", "??"}:
                return child.type
        return None

    def _call_name(self, node: tree_sitter.Node) -> str:
        fn = self._field(node, "function")
        return self._text(fn or node).split("(", 1)[0].strip()

    def _call_parts(self, node: tree_sitter.Node) -> Tuple[str, str]:
        pieces = self._call_name(node).split(".")
        return ".".join(pieces[:-1]), pieces[-1].lower() if pieces else ""

    def _calls(self, node: Optional[tree_sitter.Node]) -> List[tree_sitter.Node]:
        result: List[tree_sitter.Node] = []
        if node is None:
            return result
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type in {"function_expression", "arrow_function", "method_definition", "function_declaration"}:
                continue
            if current.type == "call_expression":
                result.append(current)
            stack.extend(reversed(current.named_children))
        return result

    def _add(
        self,
        node: tree_sitter.Node,
        node_type: NodeType,
        defs: Optional[List[str]] = None,
        uses: Optional[Set[str]] = None,
        calls: Optional[List[str]] = None,
        fact: Optional[Dict[str, Any]] = None,
        raw: Optional[str] = None,
    ) -> int:
        nid = self._next_id()
        definitions = [x for x in (defs or []) if x]
        # Definitions may also be reads: x = x + 1 and x += 1 consume
        # the previous value. Visitors distinguish pure writes from reads.
        used = {x for x in (uses or set()) if x}
        semantic = dict(fact or {})
        if semantic.get("effect_type") and self._locks:
            semantic["lock_context_proven"] = True
            semantic["lock_node_id"] = self._locks[-1]
        start_byte, end_byte = node.start_byte, node.end_byte
        start_row, _ = self._coordinates.point(start_byte)
        end_row, _ = self._coordinates.point(end_byte)
        cpg = CPGNode(
            node_id=nid,
            ast_node=node,
            node_type=node_type,
            line_num=start_row + 1,
            raw_code=(raw or self._text(node)).split("\n")[0].strip(),
            var_defs=definitions,
            var_uses=sorted(used),
            calls=calls or [],
            parent_id=self._locks[-1] if self._locks else None,
            file_path=self.file_path,
            scope_qualname=self._scope(),
            ast_parent_id=self._containers[-1] if self._containers else None,
            control_dependencies=list(self._controls),
            lock_context_ids=list(self._locks),
            semantic_fact=semantic,
            end_line=end_row + 1,
            start_byte=start_byte,
            end_byte=end_byte,
            ast_type=str(getattr(node, "type", "")),
            scope_id=self._scope(),
        )
        self.graph.nodes[nid] = cpg
        for previous in list(self._cfg_incoming):
            self._add_cfg_edge(previous, nid)
        for name in used:
            for source in self._defs.get(name, []):
                self._add_dfg_edge(source, nid, name)
        for name in definitions:
            self._defs.setdefault(name, []).append(nid)
        if calls:
            self._call_sites.append(nid)
            if node_type != NodeType.FUNCTION_DEF:
                self._call_site_nodes[nid] = self._calls(node)
        if node_type == NodeType.RETURN_VAL:
            self._function_return_nodes.setdefault(self._scope(), []).append(nid)
        self._cfg_incoming = [nid]
        if node_type == NodeType.GUARD_COND:
            self.graph.guard_nodes.append(nid)
        if node_type == NodeType.LOCK_CONTEXT:
            self.graph.lock_nodes.append(nid)
        if node_type in {NodeType.SINK_OPERATION, NodeType.STATE_MUTATION}:
            self.graph.sink_nodes.append(nid)
        return nid

    def _function_name(self, node: tree_sitter.Node) -> str:
        name = self._field(node, "name")
        value = self._text(name).strip() if name is not None else ""
        if value:
            return value
        parent = node.parent
        while parent is not None and parent.type in ("parenthesized_expression",):
            parent = parent.parent
        if parent is not None:
            if parent.type == "variable_declarator":
                binding = self._field(parent, "name")
                if binding is not None and binding.type == "identifier":
                    return self._text(binding).strip()
            elif parent.type in ("assignment_expression", "augmented_assignment_expression"):
                left = self._field(parent, "left")
                if left is not None:
                    if left.type == "identifier":
                        return self._text(left).strip()
                    elif left.type == "member_expression":
                        prop = self._field(left, "property")
                        if prop is not None:
                            return self._text(prop).strip()
            elif parent.type == "pair":
                key = self._field(parent, "key")
                if key is not None:
                    return self._text(key).strip("\"'")
            elif parent.type == "method_definition" or getattr(node, "type", "") == "method_definition":
                target_n = node if getattr(node, "type", "") == "method_definition" else parent
                name_n = self._field(target_n, "name")
                if name_n is not None:
                    return self._text(name_n).strip("\"'")
        # Anonymous function identity must not depend on parameter spelling
        # or source lines. Node allocation provides a per-graph unique key.
        return f"anonymous_function_{self._node_id_counter}"

    def _parameters(self, node: tree_sitter.Node) -> List[str]:
        result: List[str] = []
        for child in self._parameter_nodes(node):
            value = self._first_id(child)
            if value and value not in result:
                result.append(value)
        return result

    def _add_cfg_edge(self, source_id: int, target_id: int) -> None:
        """Add one CFG edge, preserving adjacency and edge uniqueness."""

        source = self.graph.nodes.get(source_id)
        target = self.graph.nodes.get(target_id)
        if source is None or target is None:
            return
        if target_id not in source.cfg_next:
            source.cfg_next.append(target_id)
        if source_id not in target.cfg_prev:
            target.cfg_prev.append(source_id)
        key = (source_id, target_id, "CFG", None)
        if key not in self._edge_keys:
            self.graph.edges.append(CPGEdge(source_id, target_id, "CFG"))
            self._edge_keys.add(key)

    def _add_dfg_edge(self, source_id: int, target_id: int, variable: str) -> None:
        """Add one DFG edge and mirror it in the target's source list."""

        source = self.graph.nodes.get(source_id)
        target = self.graph.nodes.get(target_id)
        if source is None or target is None:
            return
        if source_id not in target.dfg_sources:
            target.dfg_sources.append(source_id)
        key = (source_id, target_id, "DFG", variable)
        if key not in self._edge_keys:
            self.graph.edges.append(CPGEdge(source_id, target_id, "DFG", variable))
            self._edge_keys.add(key)

    def _add_relation_edge(
        self,
        source_id: int,
        target_id: int,
        edge_type: str,
        variable: Optional[str] = None,
    ) -> None:
        """Add a non-CFG relation without creating duplicate graph facts."""

        if source_id not in self.graph.nodes or target_id not in self.graph.nodes:
            return
        key = (source_id, target_id, edge_type, variable)
        if key in self._edge_keys:
            return
        self.graph.edges.append(CPGEdge(source_id, target_id, edge_type, variable))
        self._edge_keys.add(key)

    def _function_target_candidates(
        self,
        call_name: str,
        owner_scope: str,
    ) -> Tuple[Tuple[int, ...], str]:
        """Resolve a call through lexical scope, or return an explicit unknown.

        JavaScript permits shadowing and duplicate method names.  The resolver
        therefore searches the caller's lexical prefixes from nearest to
        farthest and refuses a tie at the first matching prefix.  It never
        selects an arbitrary same-named function merely because it appeared
        first in the file.
        """

        text = str(call_name or "").strip()
        leaf = text.rsplit(".", 1)[-1]
        if not leaf:
            return (), "unresolved"
        registered = tuple(dict.fromkeys(self._function_registry.get(leaf, ())))
        if not registered:
            return (), "unresolved"

        if "." in text:
            # Member calls cannot be resolved by their leaf alone: Buffer.alloc
            # is not a local function named alloc. Preserve an explicit owner.
            wanted = text
            if (text.startswith("this.") or text.startswith(("_this.", "that.", "self."))) and str(owner_scope):
                owner_parts = [p for p in str(owner_scope).split(".") if p]
                class_prefix = owner_parts[0] if owner_parts else ""
                wanted_candidates = [
                    f"{class_prefix}.{leaf}",
                    f"{class_prefix}.prototype.{leaf}",
                ]
                if len(owner_parts) > 1:
                    wanted_candidates.append(str(owner_scope).rsplit(".", 1)[0] + "." + leaf)
                matches = tuple(
                    fid for fid in registered
                    if self.graph.nodes[fid].scope_qualname in wanted_candidates
                )
            else:
                wanted_candidates = [
                    wanted,
                    wanted.replace(".prototype.", ".") if ".prototype." in wanted else wanted.replace(".", ".prototype.", 1),
                ]
                matches = tuple(
                    fid for fid in registered
                    if self.graph.nodes[fid].scope_qualname in wanted_candidates
                )
            return (matches, "resolved") if len(matches) == 1 else (matches, "ambiguous" if matches else "unresolved")

        owner_parts = [part for part in str(owner_scope).split(".") if part]
        for prefix_len in range(len(owner_parts), -1, -1):
            prefix = owner_parts[:prefix_len]
            wanted_scope = ".".join(prefix + [leaf]) if prefix else leaf
            matches = tuple(
                function_id
                for function_id in registered
                if str(getattr(self.graph.nodes.get(function_id), "scope_qualname", ""))
                == wanted_scope
            )
            if matches:
                if len(matches) == 1:
                    return matches, "resolved"
                return matches, "ambiguous"

        # A qualified call such as ``Class.method`` can still be resolved by
        # its explicit lexical spelling if the caller is outside that class.
        explicit = tuple(
            function_id
            for function_id in registered
            if str(getattr(self.graph.nodes.get(function_id), "scope_qualname", "")) == text
        )
        if explicit:
            return (explicit, "resolved") if len(explicit) == 1 else (explicit, "ambiguous")

        # A unique top-level leaf is safe to bind from another top-level
        # function.  A nested function, however, is only visible from its
        # lexical parent or descendants; resolving it from an unrelated
        # sibling would be a false cross-scope edge.
        if len(registered) == 1:
            candidate_scope = str(
                getattr(self.graph.nodes.get(registered[0]), "scope_qualname", "")
            )
            if "." not in candidate_scope:
                return registered, "resolved"
            parent_scope = candidate_scope.rsplit(".", 1)[0]
            if str(owner_scope) == parent_scope or str(owner_scope).startswith(parent_scope + "."):
                return registered, "resolved"
            return registered, "unresolved"
        top_level = tuple(
            function_id
            for function_id in registered
            if "." not in str(getattr(self.graph.nodes.get(function_id), "scope_qualname", ""))
        )
        if len(top_level) == 1:
            return top_level, "resolved"
        return registered, "ambiguous"

    def _call_nodes_for(self, node: CPGNode) -> List[tree_sitter.Node]:
        """Collect call expressions while keeping callback bodies separate."""

        root = node.ast_node
        if root is None:
            return []
        result: List[tree_sitter.Node] = []
        function_types = {
            "function_declaration",
            "function_expression",
            "arrow_function",
            "method_definition",
            "generator_function_declaration",
        }
        stack: List[Tuple[tree_sitter.Node, bool]] = [(root, True)]
        while stack:
            current, is_root = stack.pop()
            if current.type == "call_expression":
                result.append(current)
            if not is_root and current.type in function_types:
                continue
            stack.extend((child, False) for child in reversed(current.named_children))
        return result

    def _call_arguments(self, call: tree_sitter.Node) -> List[tree_sitter.Node]:
        arguments = self._field(call, "arguments")
        return self._named(arguments)

    def _is_literal_node(self, node: Optional[tree_sitter.Node]) -> bool:
        return bool(
            node is not None
            and node.type
            in {
                "string",
                "number",
                "true",
                "false",
                "null",
                "undefined",
                "regex",
            }
        )

    def _argument_source_ids(
        self,
        caller: CPGNode,
        argument: Optional[tree_sitter.Node],
        dfg_by_target: Optional[Mapping[int, Sequence[Tuple[int, str]]]] = None,
    ) -> Tuple[int, ...]:
        """Map an argument's identifiers to existing local DFG sources."""

        if argument is None:
            return ()
        names = self._ids(argument)
        if not names:
            return ()
        source_ids: List[int] = []
        if dfg_by_target is None:
            rows = tuple(
                (edge.source_id, str(edge.variable or ""))
                for edge in self.graph.edges
                if edge.edge_type == "DFG" and edge.target_id == caller.node_id
            )
        else:
            rows = tuple(dfg_by_target.get(caller.node_id, ()))
        for source_id, variable in rows:
            if variable in names and source_id not in source_ids:
                source_ids.append(source_id)
        return tuple(source_ids)

    def _resolve_call_edges(self) -> None:
        """Materialize local CALL, PARAM_IN, RETURN and interprocedural DFG edges."""

        dfg_by_target: Dict[int, List[Tuple[int, str]]] = {}
        for edge in self.graph.edges:
            if edge.edge_type == "DFG":
                dfg_by_target.setdefault(edge.target_id, []).append(
                    (edge.source_id, str(edge.variable or ""))
                )
        resolution_cache: Dict[Tuple[str, str], Tuple[Tuple[int, ...], str]] = {}
        for caller_id in tuple(dict.fromkeys(self._call_sites)):
            caller = self.graph.nodes.get(caller_id)
            if caller is None or caller.node_type == NodeType.FUNCTION_DEF:
                continue
            call_nodes = self._call_site_nodes.get(caller_id)
            if call_nodes is None:
                call_nodes = self._call_nodes_for(caller)
            if not call_nodes:
                continue

            resolved_count = 0
            ambiguous_count = 0
            unresolved_count = 0
            parameter_binding_count = 0
            return_binding_count = 0
            resolved_target_ids: List[int] = []
            call_records: List[Dict[str, Any]] = []

            for call in call_nodes:
                call_name = self._call_name(call)
                cache_key = (call_name, caller.scope_qualname)
                if cache_key not in resolution_cache:
                    resolution_cache[cache_key] = self._function_target_candidates(
                        call_name, caller.scope_qualname
                    )
                targets, resolution = resolution_cache[cache_key]
                if resolution == "resolved":
                    resolved_count += 1
                elif resolution == "ambiguous":
                    ambiguous_count += 1
                else:
                    unresolved_count += 1
                if resolution != "resolved":
                    call_records.append(
                        {
                            "name": call_name,
                            "resolution": resolution,
                            "target_count": len(targets),
                        }
                    )
                    continue

                target_id = targets[0]
                target = self.graph.nodes.get(target_id)
                if target is None:
                    unresolved_count += 1
                    continue
                if target_id not in caller.call_edge_targets:
                    caller.call_edge_targets.append(target_id)
                self._add_relation_edge(caller_id, target_id, "CALL", call_name)
                if target_id not in resolved_target_ids:
                    resolved_target_ids.append(target_id)

                target_scope = str(target.scope_qualname)
                parameter_ids = tuple(self._function_param_nodes.get(target_scope, ()))
                arguments = self._call_arguments(call)
                if len(arguments) != len(parameter_ids):
                    # Arity mismatches are source facts, not a guessed
                    # vulnerability verdict.  Bind the positions that are
                    # unambiguous and expose the mismatch to the consumer.
                    caller.semantic_fact["call_arity_mismatch"] = True
                bound_count = min(len(arguments), len(parameter_ids))
                for position in range(bound_count):
                    argument = arguments[position]
                    parameter_id = parameter_ids[position]
                    parameter = self.graph.nodes.get(parameter_id)
                    if parameter is None:
                        continue
                    parameter_name = parameter.var_defs[0] if parameter.var_defs else f"param_{position}"
                    self._add_relation_edge(caller_id, parameter_id, "PARAM_IN", parameter_name)
                    binding = (caller_id, position)
                    if binding not in parameter.param_in_edges:
                        parameter.param_in_edges.append(binding)
                    parameter_binding_count += 1
                    for source_id in self._argument_source_ids(caller, argument, dfg_by_target):
                        self._add_dfg_edge(source_id, parameter_id, parameter_name)

                return_ids = tuple(self.graph.effective_function_returns.get(target_scope, ()))
                for return_id in return_ids:
                    return_node = self.graph.nodes.get(return_id)
                    if return_node is None:
                        continue
                    self._add_relation_edge(return_id, caller_id, "RETURN", "return")
                    if caller_id not in return_node.return_out_edges:
                        return_node.return_out_edges.append(caller_id)
                    return_binding_count += 1

                throw_ids = tuple(self.graph.effective_function_throws.get(target_scope, ()))
                for throw_id in throw_ids:
                    caught = False
                    for succ_id in caller.cfg_next:
                        succ_node = self.graph.nodes.get(succ_id)
                        if succ_node and succ_node.semantic_fact.get("kind") == "catch_binding":
                            self._add_dfg_edge(throw_id, succ_id, "\x00exception")
                            self._add_relation_edge(throw_id, succ_id, "EXCEPTION", "throw")
                            caught = True
                    if not caught and caller.scope_qualname:
                        current_throws = list(self.graph.effective_function_throws.get(caller.scope_qualname, ()))
                        if throw_id not in current_throws:
                            current_throws.append(throw_id)
                            self.graph.effective_function_throws[caller.scope_qualname] = tuple(sorted(current_throws))

                call_records.append(
                    {
                        "name": call_name,
                        "resolution": "resolved",
                        "target_count": 1,
                        "argument_count": len(arguments),
                        "parameter_count": len(parameter_ids),
                        "return_count": len(return_ids),
                    }
                )

            fact = caller.semantic_fact
            if call_records:
                fact["call_resolution_records"] = tuple(
                    tuple(sorted(record.items())) for record in call_records
                )
            fact.update(
                {
                    "resolved_call_count": int(resolved_count),
                    "ambiguous_call_count": int(ambiguous_count),
                    "unresolved_call_count": int(unresolved_count),
                    "resolved_call_target_ids": tuple(resolved_target_ids),
                    "parameter_binding_count": int(parameter_binding_count),
                    "return_binding_count": int(return_binding_count),
                }
            )

        self.graph.function_parameters = {
            scope: tuple(ids) for scope, ids in self._function_param_nodes.items()
        }
        self.graph.function_returns = {
            scope: tuple(ids) for scope, ids in self._function_return_nodes.items()
        }
        self.graph.function_overloads = {
            name: tuple(dict.fromkeys(ids)) for name, ids in self._function_registry.items()
        }

    def _visit_function(self, node: tree_sitter.Node, name_override: Optional[str] = None) -> int:
        name = str(name_override or self._function_name(node))
        parent = node.parent
        while parent is not None and parent.type in ("parenthesized_expression",):
            parent = parent.parent
        assignment_qualname = None
        if parent is not None and parent.type in ("assignment_expression", "augmented_assignment_expression"):
            left = self._field(parent, "left")
            left_text = self._text(left).strip() if left is not None else ""
            if left_text and ("." in left_text or left_text != name):
                assignment_qualname = left_text

        qualname = assignment_qualname if (not self._scope_stack and assignment_qualname) else ".".join(self._scope_stack + [name])
        # A function declaration/expression introduces a new lexical CFG
        # component.  Do not let the enclosing statement frontier become a
        # predecessor of the function-entry node: doing so makes a path into
        # one function walk through sibling function bodies.  Calls and
        # closure ownership are represented separately by CALL/AST relations.
        saved_incoming = list(self._cfg_incoming)
        self._cfg_incoming = []
        function_id = self._add(node, NodeType.FUNCTION_DEF, defs=[name], calls=[])
        self.graph.nodes[function_id].scope_qualname = qualname
        self.graph.function_nodes[name] = function_id
        self.graph.function_nodes[qualname] = function_id
        self._function_registry.setdefault(name, []).append(function_id)
        if qualname != name:
            self._function_registry.setdefault(qualname, []).append(function_id)
        if assignment_qualname:
            self.graph.function_nodes[assignment_qualname] = function_id
            self._function_registry.setdefault(assignment_qualname, []).append(function_id)
            if ".prototype." in assignment_qualname:
                shorthand = assignment_qualname.replace(".prototype.", ".")
                self.graph.function_nodes[shorthand] = function_id
                self._function_registry.setdefault(shorthand, []).append(function_id)
        self._function_param_nodes.setdefault(qualname, [])
        self._function_return_nodes.setdefault(qualname, [])
        if self.graph.entry_node_id is None:
            self.graph.entry_node_id = function_id
        old_scope = list(self._scope_stack)
        old_defs = self._defs
        old_controls = list(self._controls)
        old_locks = list(self._locks)
        old_containers = list(self._containers)
        old_loop_stack = list(self._loop_stack)
        old_throw_stack = self._throw_stack
        old_return_stack = self._return_stack
        old_jump_cleanup_stack = self._jump_cleanup_stack
        self._scope_stack.append(qualname if (not old_scope and assignment_qualname) else name)
        self._defs = {}
        self._controls = []
        self._locks = []
        self._containers = [function_id]
        self._loop_stack = []
        escaping_throws: List[int] = []
        self._throw_stack = [escaping_throws]
        completions: List[int] = []
        self._return_stack = [completions]
        self._jump_cleanup_stack = []
        self._cfg_incoming = [function_id]
        parameter_nodes = self._parameter_nodes(node)
        for position, parameter_node in enumerate(parameter_nodes):
            bindings = self._binding_names(parameter_node)
            parameter = bindings[0] if bindings else ""
            if not parameter:
                parameter = self._text(parameter_node).strip()
            if not parameter:
                continue
            default_nodes = self._pattern_default_nodes(parameter_node)
            default_ids = set()
            default_calls = []
            for d in default_nodes:
                default_ids |= self._ids(d)
                default_calls.extend(self._calls(d))
            pid = self._add(
                parameter_node,
                NodeType.PARAMETER,
                defs=bindings or [parameter],
                uses=default_ids,
                calls=[self._call_name(c) for c in default_calls],
                raw=f"parameter {parameter}",
                fact={
                    "kind": "parameter",
                    "function_scope": qualname,
                    "position": int(position),
                    "binding_count": len(bindings),
                    "destructured": parameter_node.type in {"object_pattern", "array_pattern"},
                    "has_default": bool(default_nodes),
                },
            )
            self._function_param_nodes[qualname].append(pid)
            if any(word in parameter.lower() for word in ("req", "request", "input", "user", "param", "id", "token")):
                self.graph.nodes[pid].is_tainted = True
                self.graph.nodes[pid].taint_origin = parameter
                self.graph.source_nodes.append(pid)
        body = self._field(node, "body")
        if node.type == "arrow_function" and body is not None and body.type != "statement_block":
            if body.type in {"assignment_expression", "augmented_assignment_expression"}:
                self._visit_expression(body)
            elif body.type == "ternary_expression":
                cond = self._field(body, "condition")
                consequence = self._field(body, "consequence")
                alternative = self._field(body, "alternative")
                guard_id = self._add(cond, NodeType.GUARD_COND, uses=self._ids(cond),
                                     calls=[self._call_name(c) for c in self._calls(cond)],
                                     fact={"kind": "ternary_condition"})
                self._cfg_incoming = [guard_id]
                self._controls.append((guard_id, "true"))
                self._containers.append(guard_id)
                t_ret = self._add(consequence, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                  uses=self._ids(consequence), calls=[self._call_name(c) for c in self._calls(consequence)],
                                  fact={"implicit_return": True})
                completions.append(t_ret)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [guard_id]
                self._controls.append((guard_id, "false"))
                self._containers.append(guard_id)
                f_ret = self._add(alternative, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                  uses=self._ids(alternative), calls=[self._call_name(c) for c in self._calls(alternative)],
                                  fact={"implicit_return": True})
                completions.append(f_ret)
                self._containers.pop()
                self._controls.pop()
                self._cfg_incoming = []
            else:
                implicit_return = self._add(body, NodeType.RETURN_VAL, defs=["\x00return_value"], uses=self._ids(body),
                          calls=[self._call_name(c) for c in self._calls(body)],
                          fact={"implicit_return": True})
                completions.append(implicit_return)
                self._cfg_incoming = []
        else:
            self._visit(body)
        self._return_completion_tails[qualname] = completions
        self.graph.effective_function_throws[qualname] = tuple(sorted(dict.fromkeys(escaping_throws)))
        self._function_throw_nodes[qualname] = list(escaping_throws)
        self._scope_stack = old_scope
        self._defs = old_defs
        self._controls = old_controls
        self._locks = old_locks
        self._containers = old_containers
        self._loop_stack = old_loop_stack
        self._throw_stack = old_throw_stack
        self._return_stack = old_return_stack
        self._jump_cleanup_stack = old_jump_cleanup_stack
        # Continue the enclosing scope after the declaration/expression.  The
        # function body remains reachable only from its own entry node, so no
        # cross-scope CFG edge is fabricated.
        self._cfg_incoming = saved_incoming
        return function_id

    def _embedded_callback_functions(self, node: Optional[tree_sitter.Node]) -> List[tree_sitter.Node]:
        """Return callback function expressions nested in one executable node.

        Callbacks are executable code with their own lexical scope.  Walking
        only the outer call expression records ``forEach(function (...) {})``
        as one shallow node and silently loses every statement in the
        callback body.  Stop descending once a function expression is found;
        ``_visit_function`` will recursively handle callbacks nested inside
        that function, which prevents duplicate visits.
        """

        result: List[tree_sitter.Node] = []
        if node is None:
            return result
        stack = list(node.named_children)
        while stack:
            current = stack.pop()
            if current.type in {"function_expression", "arrow_function", "method_definition"}:
                result.append(current)
                continue
            stack.extend(reversed(current.named_children))
        return result

    def _visit_embedded_callbacks(
        self,
        node: Optional[tree_sitter.Node],
        owner_id: int,
        continuation: List[int],
    ) -> None:
        """Parse callback bodies in isolated scopes and retain CALL edges."""

        for callback in self._embedded_callback_functions(node):
            # A callback is not a sequential CFG successor of its caller.  It
            # gets an explicit CALL edge instead, while the outer statement's
            # continuation remains the only sequential predecessor.
            self._cfg_incoming = []
            callback_id = self._visit_function(callback)
            if owner_id in self.graph.nodes and callback_id in self.graph.nodes:
                if callback_id not in self.graph.nodes[owner_id].call_edge_targets:
                    self.graph.nodes[owner_id].call_edge_targets.append(callback_id)
                self._add_relation_edge(owner_id, callback_id, "CALL")
            self._cfg_incoming = list(continuation)

    def _terminal(self, node: Optional[tree_sitter.Node]) -> bool:
        if node is None:
            return False
        if node.type in {"return_statement", "throw_statement", "break_statement", "continue_statement"}:
            return True
        if node.type in {"statement_block", "program"}:
            children = self._named(node)
            return bool(children) and self._terminal(children[-1])
        if node.type == "if_statement":
            return self._terminal(self._field(node, "consequence")) and self._terminal(self._field(node, "alternative"))
        return False

    def _rhs_shape(self, node: Optional[tree_sitter.Node]) -> str:
        if node is None:
            return "none"
        kind = str(getattr(node, "type", ""))
        if kind in {"call_expression", "new_expression"}:
            return "call"
        if kind in {"object", "object_pattern"}:
            return "object"
        if kind in {"array", "array_pattern"}:
            return "array"
        if kind in {"string", "template_string", "number", "true", "false", "null"}:
            return "literal"
        if kind in {"binary_expression", "unary_expression", "ternary_expression", "conditional_expression"}:
            return "computed"
        if kind in {"identifier", "member_expression", "subscript_expression"}:
            return "reference"
        return kind or "unknown"

    def _property_write_fact(
        self,
        left: Optional[tree_sitter.Node],
        right: Optional[tree_sitter.Node],
        raw: str,
    ) -> Dict[str, Any]:
        """Return source-shape facts for an assignment without a verdict."""

        fact: Dict[str, Any] = {
            "assignment_present": bool(left is not None),
            "lhs_kind": str(getattr(left, "type", "")) if left is not None else "",
            "rhs_kind": self._rhs_shape(right),
            "rhs_call_count": len(self._calls(right)),
            "lhs_identifier_count": len(self._ids(left)),
            "rhs_identifier_count": len(self._ids(right)),
        }
        if left is None:
            return fact
        if left.type == "subscript_expression":
            key = self._field(left, "index") or self._field(left, "property")
            receiver = self._field(left, "argument") or self._field(left, "object")
            key_type = str(getattr(key, "type", "")) if key is not None else ""
            fact.update(
                {
                    "kind": "computed_write",
                    "write_kind": "computed_property",
                    "computed_lhs": True,
                    "dynamic_key": bool(
                        key is not None
                        and key_type not in {"string", "number", "regex", "template_string", "true", "false", "null"}
                    ),
                    "key_kind": key_type,
                    "receiver_kind": str(getattr(receiver, "type", "")) if receiver is not None else "",
                    "key_identifier_count": len(self._ids(key)),
                    "receiver_identifier_count": len(self._ids(receiver)),
                    "value_identifier_count": len(self._ids(right)),
                }
            )
        elif left.type in {"member_expression", "optional_member_expression"}:
            receiver = self._field(left, "object")
            fact.update(
                {
                    "kind": "property_write",
                    "write_kind": "member_property",
                    "computed_lhs": False,
                    "dynamic_key": False,
                    "receiver_kind": str(getattr(receiver, "type", "")) if receiver is not None else "",
                    "receiver_identifier_count": len(self._ids(receiver)),
                    "value_identifier_count": len(self._ids(right)),
                }
            )
        else:
            fact["kind"] = "variable_write"
        comparisons = self._comparison_facts(right)
        if comparisons:
            # Keep predicate meaning attached to the definition.  A later
            # ``if (permitted)`` can then recover the actual comparison via
            # the same-scope DFG definition rather than seeing only a name.
            fact["comparison_facts"] = comparisons
        return fact

    def _comparison_facts(self, node: Optional[tree_sitter.Node]) -> List[Dict[str, str]]:
        result: List[Dict[str, str]] = []
        if node is None:
            return result
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type in {"comparison_expression", "binary_expression"}:
                children = current.children
                if len(children) >= 3:
                    operator = self._text(children[1]).strip()
                    if operator in {"===", "!==", "==", "!=", "<=", ">=", "<", ">"}:
                        result.append({
                            "expression": self._text(children[0]).strip(),
                            "operator": operator,
                            "literal": self._text(children[2]).strip().strip("'\""),
                        })
            stack.extend(reversed(current.named_children))
        return result

    def _visit_if(self, node: tree_sitter.Node) -> None:
        condition = self._field(node, "condition")
        consequence = self._field(node, "consequence")
        alternative = self._field(node, "alternative")
        comparisons = self._comparison_facts(condition)
        predicate_sources: List[int] = []
        # Resolve boolean aliases only through one unambiguous, same-scope
        # definition.  Ambiguous or cross-scope names remain opaque.
        for name in sorted(self._ids(condition)):
            definitions = list(self._defs.get(name, []))
            if len(definitions) != 1:
                continue
            definition = self.graph.nodes.get(definitions[0])
            if definition is None or definition.scope_qualname != self._scope():
                continue
            alias_comparisons = (definition.semantic_fact or {}).get("comparison_facts") or []
            if alias_comparisons:
                comparisons.extend(alias_comparisons)
                predicate_sources.append(int(definition.node_id))
        guard_id = self._add(
            node,
            NodeType.GUARD_COND,
            uses=self._ids(condition),
            calls=[self._call_name(c) for c in self._calls(condition)],
            fact={
                "kind": "guard",
                "comparisons": comparisons,
                "guard_uses": sorted(self._ids(condition)),
                "predicate_source_node_ids": predicate_sources,
                "terminates": self._terminal(consequence),
                "has_alternative": alternative is not None,
            },
        )
        self._cfg_incoming = [guard_id]
        self._controls.append((guard_id, "true"))
        self._containers.append(guard_id)
        self._visit(consequence)
        self._containers.pop()
        self._controls.pop()
        true_exits = list(self._cfg_incoming)
        self._cfg_incoming = [guard_id]
        if alternative is not None:
            self._controls.append((guard_id, "false"))
            self._containers.append(guard_id)
            self._visit(alternative)
            self._containers.pop()
            self._controls.pop()
            false_exits = list(self._cfg_incoming)
        else:
            false_exits = [guard_id]
        self._cfg_incoming = true_exits + false_exits

    def _lookup_fact(self, call: tree_sitter.Node) -> Dict[str, Any]:
        root, method = self._call_parts(call)
        if method not in {"findbyid", "findunique", "findfirst", "findone", "fetchobject", "getobject", "getdocument", "fetchdocument", "getbyid"}:
            return {}
        tenant = ""
        actor = ""
        arguments = self._field(call, "arguments")
        for argument in self._named(arguments):
            if argument.type not in {"object", "object_pattern"}:
                continue
            for pair in self._named(argument):
                if pair.type not in {"pair", "object_assignment_pattern"}:
                    continue
                key = self._field(pair, "key")
                value = self._field(pair, "value")
                key_text = self._text(key).lower() if key is not None else ""
                if key_text in {"tenantid", "tenant_id", "tenant", "ownerid", "owner_id", "owner"}:
                    tenant = self._text(value).strip()
                    actor = self._first_id(value)
        return {"kind": "object_lookup", "tenant_expression": tenant, "actor_root": actor, "tenant_bound": bool(tenant and actor), "guard_dominates": False}

    def _call_fact(self, call: tree_sitter.Node) -> Dict[str, Any]:
        root, method = self._call_parts(call)
        fact = self._lookup_fact(call)
        if fact:
            return fact
        # ``Object.defineProperty`` is a state-changing sink even though it
        # is expressed as a call rather than an assignment expression.  Keep
        # the fact tied to the exact call node so downstream CPG consumers can
        # prove a parameter-to-property-definition path.  This is intentionally
        # structural: the call name alone is not a vulnerability verdict.
        if root == "Object" and method == "defineproperty":
            arguments = self._call_arguments(call)
            property_node = arguments[1] if len(arguments) >= 2 else None
            return {
                "kind": "property_definition",
                "write_kind": "define_property",
                "dynamic_key": bool(
                    property_node is not None
                    and property_node.type not in {
                        "string", "number", "regex", "template_string",
                        "true", "false", "null",
                    }
                ),
                "key_kind": str(getattr(property_node, "type", "")) if property_node is not None else "",
                "receiver_kind": str(getattr(arguments[0], "type", "")) if arguments else "",
                "value_identifier_count": len(self._ids(arguments[2])) if len(arguments) >= 3 else 0,
            }
        if method in {"getbyidempotencykey", "findbyidempotencykey", "findbyidempotency", "exists", "haskey", "seen", "lookupkey"}:
            return {"kind": "idempotency_candidate", "role": "lookup", "key_variable": next(iter(self._ids(call)), "")}
        if method in {"putifabsent", "setnx", "insertunique", "registeronce", "reservekey", "claimonce", "createunique"}:
            return {"kind": "idempotency_candidate", "role": "registration", "key_variable": next(iter(self._ids(call)), "")}
        if method in {"save", "update", "delete", "create", "deduct", "deductbalance", "increment", "decrement", "setstatus", "setstate"}:
            effect = "BALANCE_DEDUCT" if "deduct" in method or "decrement" in method else "DB_MUTATE"
            return {"effect_type": effect, "target_entity": root or "database", "target_field": method}
        return {}

    def _module_boundary_fact(self, node: Optional[tree_sitter.Node]) -> Dict[str, Any]:
        """Return parser-owned CommonJS/ESM boundary facts.

        Module boundaries are evidence for the package graph, not a security
        verdict.  Keeping the fact on the exact syntax node lets the package
        adapter join exports/imports with calls without relying on line-order
        guesses.  Dynamic or computed module names remain explicitly opaque.
        """

        if node is None:
            return {}
        text = self._text(node).strip()
        lowered = text.lower()
        if node.type == "import_statement":
            return {
                "kind": "module_import",
                "module_boundary": True,
                "module_import_form": "esm",
            }
        if node.type == "export_statement":
            return {
                "kind": "module_export",
                "module_boundary": True,
                "module_export_form": "esm",
            }
        if lowered.startswith("module.exports") or lowered.startswith("exports."):
            return {
                "module_boundary": True,
                "module_export_form": "commonjs",
            }
        if "module.exports" in lowered or "exports." in lowered:
            # An assignment such as ``const api = module.exports = fn`` can
            # have an outer declarator node rather than a standalone
            # expression node.  Preserve the fact, but mark its shape as
            # nested so consumers do not mistake it for an exact export span.
            return {
                "module_boundary": True,
                "module_export_form": "commonjs_nested",
            }
        return {}

    def _module_import_fact_from_calls(self, calls: List[tree_sitter.Node]) -> Dict[str, Any]:
        """Describe static require/import calls without resolving packages."""

        forms: List[str] = []
        opaque = False
        for call in calls:
            name = self._call_name(call).strip()
            if name == "require":
                arguments = self._call_arguments(call)
                if len(arguments) == 1 and self._is_literal_node(arguments[0]):
                    forms.append("commonjs_require")
                else:
                    opaque = True
            elif name == "import":
                forms.append("dynamic_import")
                opaque = True
        if not forms and not opaque:
            return {}
        return {
            "module_boundary": True,
            "module_import_form": tuple(dict.fromkeys(forms)),
            "module_import_opaque": bool(opaque),
        }

    def _assignment_fact(
        self,
        left: Optional[tree_sitter.Node],
        right: Optional[tree_sitter.Node],
        raw: str,
        is_augmented: bool = False,
    ) -> Dict[str, Any]:
        target = self._text(left).strip() if left is not None else ""
        pieces = target.split(".")
        field = pieces[-1].lower() if pieces else ""
        root = pieces[0] if pieces else ""
        comparisons = self._comparison_facts(right)
        if field in {"status", "state"}:
            value = self._text(right).strip() if right is not None else ""
            literal = value.strip("'\"") if value[:1] in {"'", '"'} else None
            fact = {"kind": "state_transition", "target_entity": root, "target_field": field, "target_state": literal, "guard_enforced": False}
            if comparisons:
                fact["comparison_facts"] = comparisons
            return fact
        if field in {"balance", "quota", "points", "stock", "inventory"} or is_augmented:
            fact = {"effect_type": "BALANCE_DEDUCT" if field == "balance" or is_augmented and "-=" in raw else "NUMERIC_MUTATION", "target_entity": root or target, "target_field": field or target}
            if comparisons:
                fact["comparison_facts"] = comparisons
            return fact
        if right is not None and any(child.type == "binary_expression" for child in [right, *right.named_children]):
            names = sorted(x for x in self._ids(right) if any(word in x.lower() for word in ("price", "amount", "qty", "quantity", "count", "fee", "total", "balance", "stock", "points")))
            if names:
                fact = {"kind": "numeric_arithmetic", "variable": names[0], "checked_variables": names}
                if comparisons:
                    fact["comparison_facts"] = comparisons
                return fact
        return {"comparison_facts": comparisons} if comparisons else {}

    def _visit_declarator(self, node: tree_sitter.Node) -> None:
        left = self._field(node, "name")
        right = self._field(node, "value")
        name = self._text(left).strip() if left is not None else self._first_id(node)
        bindings = self._binding_names(left)
        default_nodes = self._pattern_default_nodes(left)
        default_ids = set()
        default_calls: List[tree_sitter.Node] = []
        for d in default_nodes:
            default_ids |= self._ids(d)
            default_calls.extend(self._calls(d))

        if right is not None and right.type == "ternary_expression":
            cond = self._field(right, "condition")
            consequence = self._field(right, "consequence")
            alternative = self._field(right, "alternative")
            cond_id = self._add(cond, NodeType.GUARD_COND, uses=self._ids(cond),
                                calls=[self._call_name(c) for c in self._calls(cond)],
                                fact={"kind": "ternary_condition"})
            self._cfg_incoming = [cond_id]
            self._controls.append((cond_id, "true"))
            self._containers.append(cond_id)
            c_calls = self._calls(consequence)
            c_fact = self._assignment_fact(left, consequence, f"{name} = {self._text(consequence)}")
            c_fact.update(self._module_boundary_fact(node))
            c_fact.update(self._module_import_fact_from_calls(c_calls))
            c_type = NodeType.STATE_MUTATION if c_fact.get("kind") == "state_transition" or c_fact.get("effect_type") else NodeType.ASSIGNMENT
            true_id = self._add(consequence, c_type, defs=bindings,
                                uses=self._ids(consequence) | default_ids,
                                calls=[self._call_name(c) for c in c_calls + default_calls],
                                raw=f"{name} = {self._text(consequence)}", fact=c_fact)
            self._containers.pop()
            self._controls.pop()

            self._cfg_incoming = [cond_id]
            self._controls.append((cond_id, "false"))
            self._containers.append(cond_id)
            a_calls = self._calls(alternative)
            a_fact = self._assignment_fact(left, alternative, f"{name} = {self._text(alternative)}")
            a_fact.update(self._module_boundary_fact(node))
            a_fact.update(self._module_import_fact_from_calls(a_calls))
            a_type = NodeType.STATE_MUTATION if a_fact.get("kind") == "state_transition" or a_fact.get("effect_type") else NodeType.ASSIGNMENT
            false_id = self._add(alternative, a_type, defs=bindings,
                                 uses=self._ids(alternative) | default_ids,
                                 calls=[self._call_name(c) for c in a_calls + default_calls],
                                 raw=f"{name} = {self._text(alternative)}", fact=a_fact)
            self._containers.pop()
            self._controls.pop()

            self._cfg_incoming = [true_id, false_id]
            return

        logical_op = self._logical_operator(right)
        if right is not None and logical_op is not None:
            l_expr = self._field(right, "left")
            r_expr = self._field(right, "right")
            cond_id = self._add(l_expr, NodeType.GUARD_COND, uses=self._ids(l_expr),
                                calls=[self._call_name(c) for c in self._calls(l_expr)],
                                fact={"kind": "short_circuit_condition", "operator": logical_op})
            if logical_op == "&&":
                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "true"))
                self._containers.append(cond_id)
                r_calls = self._calls(r_expr)
                r_fact = self._assignment_fact(left, r_expr, f"{name} = {self._text(r_expr)}")
                r_fact.update(self._module_boundary_fact(node))
                r_fact.update(self._module_import_fact_from_calls(r_calls))
                r_type = NodeType.STATE_MUTATION if r_fact.get("kind") == "state_transition" or r_fact.get("effect_type") else NodeType.ASSIGNMENT
                true_id = self._add(r_expr, r_type, defs=bindings,
                                    uses=self._ids(r_expr) | default_ids,
                                    calls=[self._call_name(c) for c in r_calls + default_calls],
                                    raw=f"{name} = {self._text(r_expr)}", fact=r_fact)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "false"))
                self._containers.append(cond_id)
                l_calls = self._calls(l_expr)
                l_fact = self._assignment_fact(left, l_expr, f"{name} = {self._text(l_expr)}")
                l_fact.update(self._module_boundary_fact(node))
                l_fact.update(self._module_import_fact_from_calls(l_calls))
                l_type = NodeType.STATE_MUTATION if l_fact.get("kind") == "state_transition" or l_fact.get("effect_type") else NodeType.ASSIGNMENT
                false_id = self._add(l_expr, l_type, defs=bindings,
                                     uses=self._ids(l_expr) | default_ids,
                                     calls=[self._call_name(c) for c in l_calls + default_calls],
                                     raw=f"{name} = {self._text(l_expr)}", fact=l_fact)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [true_id, false_id]
                return
            else:
                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "true"))
                self._containers.append(cond_id)
                l_calls = self._calls(l_expr)
                l_fact = self._assignment_fact(left, l_expr, f"{name} = {self._text(l_expr)}")
                l_fact.update(self._module_boundary_fact(node))
                l_fact.update(self._module_import_fact_from_calls(l_calls))
                l_type = NodeType.STATE_MUTATION if l_fact.get("kind") == "state_transition" or l_fact.get("effect_type") else NodeType.ASSIGNMENT
                true_id = self._add(l_expr, l_type, defs=bindings,
                                    uses=self._ids(l_expr) | default_ids,
                                    calls=[self._call_name(c) for c in l_calls + default_calls],
                                    raw=f"{name} = {self._text(l_expr)}", fact=l_fact)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "false"))
                self._containers.append(cond_id)
                r_calls = self._calls(r_expr)
                r_fact = self._assignment_fact(left, r_expr, f"{name} = {self._text(r_expr)}")
                r_fact.update(self._module_boundary_fact(node))
                r_fact.update(self._module_import_fact_from_calls(r_calls))
                r_type = NodeType.STATE_MUTATION if r_fact.get("kind") == "state_transition" or r_fact.get("effect_type") else NodeType.ASSIGNMENT
                false_id = self._add(r_expr, r_type, defs=bindings,
                                     uses=self._ids(r_expr) | default_ids,
                                     calls=[self._call_name(c) for c in r_calls + default_calls],
                                     raw=f"{name} = {self._text(r_expr)}", fact=r_fact)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [true_id, false_id]
                return

        fact = self._assignment_fact(left, right, self._text(node))
        calls = self._calls(right) + default_calls
        fact.update(self._module_boundary_fact(node))
        fact.update(self._module_import_fact_from_calls(calls))
        transaction_call = next((candidate for candidate in calls if self._is_transaction(candidate)), None)
        if transaction_call is not None:
            self._visit_transaction_call(transaction_call)
        elif calls:
            call_fact = self._call_fact(calls[0])
            if call_fact and fact.get("kind") != "object_lookup":
                fact.update(call_fact)
        node_type = NodeType.STATE_MUTATION if fact.get("kind") == "state_transition" or fact.get("effect_type") else NodeType.ASSIGNMENT
        node_id = self._add(node, node_type, defs=bindings, uses=self._ids(right) | default_ids, calls=[self._call_name(c) for c in calls], fact=fact)
        # Production JavaScript libraries frequently keep their implementation
        # in function expressions assigned to a variable (for example
        # ``var parseObject = function (...) { ... }``).  The old adapter only
        # visited declarations and therefore dropped the entire function body
        # from the CPG, including its writes and guards.  Enter the expression
        # as an isolated lexical scope while retaining the declared/exported
        # name for inter-procedural lookup.
        unwrapped_right = right
        while unwrapped_right is not None and unwrapped_right.type in ("parenthesized_expression",):
            named_c = self._named(unwrapped_right)
            unwrapped_right = named_c[0] if named_c else None

        if unwrapped_right is not None and unwrapped_right.type in {"function_expression", "arrow_function"}:
            function_name = self._function_name(unwrapped_right)
            if function_name.startswith("fn_line_"):
                function_name = name or function_name
            self._visit_function(unwrapped_right, name_override=function_name)
        elif right is not None:
            # CommonJS packages often export an anonymous implementation
            # through an assignment expression (``var api = module.exports =
            # function (...) { ... }``) or an object literal containing
            # methods (``module.exports = { set(...) { ... } }``).  The old
            # declarator visitor recorded only the outer assignment and lost
            # every nested function body, including its guards and writes.
            # Parse these function nodes in isolated lexical scopes, just as
            # callbacks are parsed, and keep the relation explicit.  This is
            # source structure only; it does not infer a security verdict.
            embedded = self._embedded_function_nodes(right)
            for function_node in embedded:
                self._cfg_incoming = []
                function_id = self._visit_function(function_node)
                if node_id in self.graph.nodes and function_id in self.graph.nodes:
                    if function_id not in self.graph.nodes[node_id].call_edge_targets:
                        self.graph.nodes[node_id].call_edge_targets.append(function_id)
                    self._add_relation_edge(node_id, function_id, "CALL")
                self._cfg_incoming = [node_id]

    def _embedded_function_nodes(self, node: Optional[tree_sitter.Node]) -> List[tree_sitter.Node]:
        """Find function bodies nested below a non-function declarator value."""

        result: List[tree_sitter.Node] = []
        if node is None:
            return result
        function_types = {
            "function_expression",
            "arrow_function",
            "method_definition",
            "generator_function_declaration",
        }
        stack = list(node.named_children)
        while stack:
            current = stack.pop()
            if current.type in function_types:
                result.append(current)
                continue
            stack.extend(reversed(current.named_children))
        return result

    def _is_transaction(self, call: tree_sitter.Node) -> bool:
        root, method = self._call_parts(call)
        full = self._call_name(call).lower()
        return full in {"db.transaction", "prisma.$transaction", "lock.runexclusive", "mutex.runexclusive", "transaction", "withtransaction"} or (root in {"db", "prisma", "lock", "mutex"} and method in {"transaction", "runexclusive", "withtransaction"})

    def _visit_transaction_call(self, call: tree_sitter.Node) -> None:
        """Visit a transaction callback as a real exclusive CFG region."""
        lock_id = self._add(
            call,
            NodeType.LOCK_CONTEXT,
            calls=[self._call_name(call)],
            fact={"kind": "transaction_context"},
        )
        self._locks.append(lock_id)
        self._containers.append(lock_id)
        arguments = self._field(call, "arguments")
        for argument in self._named(arguments):
            if argument.type in {"arrow_function", "function_expression"}:
                self._visit(self._field(argument, "body"))
        self._containers.pop()
        self._locks.pop()

    def _visit_expression(self, node: tree_sitter.Node) -> None:
        if node.type in {"assignment_expression", "augmented_assignment_expression"}:
            left = self._field(node, "left")
            right = self._field(node, "right")
            defs = [self._text(left).strip()] if left is not None and left.type == "identifier" else []
            lhs_reads = self._ids(left) if not defs or node.type == "augmented_assignment_expression" else set()
            raw_left = self._text(left)

            if right is not None and right.type == "ternary_expression":
                cond = self._field(right, "condition")
                consequence = self._field(right, "consequence")
                alternative = self._field(right, "alternative")
                cond_id = self._add(cond, NodeType.GUARD_COND, uses=self._ids(cond),
                                    calls=[self._call_name(c) for c in self._calls(cond)],
                                    fact={"kind": "ternary_condition"})
                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "true"))
                self._containers.append(cond_id)
                c_fact = self._property_write_fact(left, consequence, f"{raw_left} = {self._text(consequence)}")
                c_fact.update(self._assignment_fact(left, consequence, f"{raw_left} = {self._text(consequence)}", is_augmented=False))
                c_calls = self._calls(consequence)
                true_id = self._add(consequence, NodeType.STATE_MUTATION if c_fact.get("effect_type") else NodeType.ASSIGNMENT,
                                    defs=defs, uses=self._ids(consequence) | lhs_reads,
                                    calls=[self._call_name(c) for c in c_calls],
                                    raw=f"{raw_left} = {self._text(consequence)}", fact=c_fact)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "false"))
                self._containers.append(cond_id)
                a_fact = self._property_write_fact(left, alternative, f"{raw_left} = {self._text(alternative)}")
                a_fact.update(self._assignment_fact(left, alternative, f"{raw_left} = {self._text(alternative)}", is_augmented=False))
                a_calls = self._calls(alternative)
                false_id = self._add(alternative, NodeType.STATE_MUTATION if a_fact.get("effect_type") else NodeType.ASSIGNMENT,
                                     defs=defs, uses=self._ids(alternative) | lhs_reads,
                                     calls=[self._call_name(c) for c in a_calls],
                                     raw=f"{raw_left} = {self._text(alternative)}", fact=a_fact)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [true_id, false_id]
                return

            logical_op = self._logical_operator(right)
            if right is not None and logical_op is not None:
                l_expr = self._field(right, "left")
                r_expr = self._field(right, "right")
                cond_id = self._add(l_expr, NodeType.GUARD_COND, uses=self._ids(l_expr),
                                    calls=[self._call_name(c) for c in self._calls(l_expr)],
                                    fact={"kind": "short_circuit_condition", "operator": logical_op})
                if logical_op == "&&":
                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "true"))
                    self._containers.append(cond_id)
                    r_fact = self._property_write_fact(left, r_expr, f"{raw_left} = {self._text(r_expr)}")
                    r_fact.update(self._assignment_fact(left, r_expr, f"{raw_left} = {self._text(r_expr)}", is_augmented=False))
                    r_calls = self._calls(r_expr)
                    true_id = self._add(r_expr, NodeType.STATE_MUTATION if r_fact.get("effect_type") else NodeType.ASSIGNMENT,
                                        defs=defs, uses=self._ids(r_expr) | lhs_reads,
                                        calls=[self._call_name(c) for c in r_calls],
                                        raw=f"{raw_left} = {self._text(r_expr)}", fact=r_fact)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "false"))
                    self._containers.append(cond_id)
                    l_fact = self._property_write_fact(left, l_expr, f"{raw_left} = {self._text(l_expr)}")
                    l_fact.update(self._assignment_fact(left, l_expr, f"{raw_left} = {self._text(l_expr)}", is_augmented=False))
                    l_calls = self._calls(l_expr)
                    false_id = self._add(l_expr, NodeType.STATE_MUTATION if l_fact.get("effect_type") else NodeType.ASSIGNMENT,
                                         defs=defs, uses=self._ids(l_expr) | lhs_reads,
                                         calls=[self._call_name(c) for c in l_calls],
                                         raw=f"{raw_left} = {self._text(l_expr)}", fact=l_fact)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = [true_id, false_id]
                    return
                else:
                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "true"))
                    self._containers.append(cond_id)
                    l_fact = self._property_write_fact(left, l_expr, f"{raw_left} = {self._text(l_expr)}")
                    l_fact.update(self._assignment_fact(left, l_expr, f"{raw_left} = {self._text(l_expr)}", is_augmented=False))
                    l_calls = self._calls(l_expr)
                    true_id = self._add(l_expr, NodeType.STATE_MUTATION if l_fact.get("effect_type") else NodeType.ASSIGNMENT,
                                        defs=defs, uses=self._ids(l_expr) | lhs_reads,
                                        calls=[self._call_name(c) for c in l_calls],
                                        raw=f"{raw_left} = {self._text(l_expr)}", fact=l_fact)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "false"))
                    self._containers.append(cond_id)
                    r_fact = self._property_write_fact(left, r_expr, f"{raw_left} = {self._text(r_expr)}")
                    r_fact.update(self._assignment_fact(left, r_expr, f"{raw_left} = {self._text(r_expr)}", is_augmented=False))
                    r_calls = self._calls(r_expr)
                    false_id = self._add(r_expr, NodeType.STATE_MUTATION if r_fact.get("effect_type") else NodeType.ASSIGNMENT,
                                         defs=defs, uses=self._ids(r_expr) | lhs_reads,
                                         calls=[self._call_name(c) for c in r_calls],
                                         raw=f"{raw_left} = {self._text(r_expr)}", fact=r_fact)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = [true_id, false_id]
                    return

            fact = self._property_write_fact(left, right, self._text(node))
            fact.update(self._assignment_fact(left, right, self._text(node), is_augmented=node.type == "augmented_assignment_expression"))
            fact.update(self._module_boundary_fact(node))
            fact.update(self._module_import_fact_from_calls(self._calls(right)))
            defs = [self._text(left).strip()] if left is not None and left.type == "identifier" else []
            lhs_reads = self._ids(left) if not defs or node.type == "augmented_assignment_expression" else set()
            owner_id = self._add(node, NodeType.STATE_MUTATION if fact.get("effect_type") else NodeType.ASSIGNMENT, defs=defs, uses=self._ids(right) | lhs_reads, calls=[self._call_name(c) for c in self._calls(right)], fact=fact)
            continuation = list(self._cfg_incoming)
            unwrapped_right = right
            while unwrapped_right is not None and unwrapped_right.type in ("parenthesized_expression",):
                named_c = self._named(unwrapped_right)
                unwrapped_right = named_c[0] if named_c else None

            if unwrapped_right is not None and unwrapped_right.type in {"function_expression", "arrow_function"}:
                function_name = self._function_name(unwrapped_right)
                self._cfg_incoming = []
                self._visit_function(unwrapped_right, name_override=function_name)
                self._cfg_incoming = list(continuation)
            else:
                self._visit_embedded_callbacks(node, owner_id, continuation)
            return

        if node.type == "ternary_expression":
            cond = self._field(node, "condition")
            consequence = self._field(node, "consequence")
            alternative = self._field(node, "alternative")
            cond_id = self._add(cond, NodeType.GUARD_COND, uses=self._ids(cond),
                                calls=[self._call_name(c) for c in self._calls(cond)],
                                fact={"kind": "ternary_condition"})
            self._cfg_incoming = [cond_id]
            self._controls.append((cond_id, "true"))
            self._containers.append(cond_id)
            self._visit_expression(consequence)
            self._containers.pop()
            self._controls.pop()
            true_exits = list(self._cfg_incoming)

            self._cfg_incoming = [cond_id]
            self._controls.append((cond_id, "false"))
            self._containers.append(cond_id)
            self._visit_expression(alternative)
            self._containers.pop()
            self._controls.pop()
            false_exits = list(self._cfg_incoming)

            self._cfg_incoming = list(dict.fromkeys(true_exits + false_exits))
            return

        logical_op = self._logical_operator(node)
        if logical_op is not None:
            left = self._field(node, "left")
            right = self._field(node, "right")
            cond_id = self._add(left, NodeType.GUARD_COND, uses=self._ids(left),
                                calls=[self._call_name(c) for c in self._calls(left)],
                                fact={"kind": "short_circuit_condition", "operator": logical_op})
            if logical_op == "&&":
                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "true"))
                self._containers.append(cond_id)
                self._visit_expression(right)
                self._containers.pop()
                self._controls.pop()
                true_exits = list(self._cfg_incoming)
                false_exits = [cond_id]
                self._cfg_incoming = list(dict.fromkeys(true_exits + false_exits))
            else:
                self._cfg_incoming = [cond_id]
                self._controls.append((cond_id, "false"))
                self._containers.append(cond_id)
                self._visit_expression(right)
                self._containers.pop()
                self._controls.pop()
                false_exits = list(self._cfg_incoming)
                true_exits = [cond_id]
                self._cfg_incoming = list(dict.fromkeys(true_exits + false_exits))
            return

        calls = self._calls(node)
        transaction_call = next((candidate for candidate in calls if self._is_transaction(candidate)), None)
        if transaction_call is not None:
            self._visit_transaction_call(transaction_call)
            return
        fact: Dict[str, Any] = {}
        for call in calls:
            fact.update(self._call_fact(call))
        fact.update(self._module_boundary_fact(node))
        fact.update(self._module_import_fact_from_calls(calls))
        fact.update(
            {
                "call_site": True,
                "call_count": len(calls),
                "call_names_observed": tuple(self._call_name(c) for c in calls),
            }
        )
        owner_id = self._add(node, NodeType.SINK_OPERATION if fact.get("effect_type") else NodeType.CALL_EXPR, uses=self._ids(node), calls=[self._call_name(c) for c in calls], fact=fact)
        continuation = list(self._cfg_incoming)
        self._visit_embedded_callbacks(node, owner_id, continuation)

    def _statement_labels(self, node):
        labels = []
        parent = node.parent
        while parent is not None and parent.type == "labeled_statement":
            labels.append(self._text(self._field(parent, "label")))
            parent = parent.parent
        return labels

    def _jump_target(self, node, continuing=False):
        label = self._text(self._field(node, "label"))
        for context in reversed(self._loop_stack):
            if label and label not in context.get("labels", ()):
                continue
            if continuing and "continues" not in context:
                if label:
                    break
                continue
            if not label and context.get("label_only"):
                continue
            return context
        self.graph.diagnostics.append("unresolved_jump_target")
        return None

    def _visit_loop(self, node: tree_sitter.Node) -> None:
        iteration = node.type in {"for_in_statement", "for_of_statement"}
        initializer = self._field(node, "initializer") or self._field(node, "left")
        if not iteration and initializer is not None and initializer.type not in {"identifier", "member_expression"}:
            self._visit(initializer)
        condition = self._field(node, "condition") or self._field(node, "right")
        if condition is not None and condition.type == "empty_statement":
            condition = None
        post_test = node.type == "do_statement"
        iterator_binding = None
        if iteration:
            # The iterable expression is evaluated once, before iteration.
            # NUL cannot occur in a JS identifier, avoiding source collisions.
            iterator_binding = "\x00iterator_" + str(self._node_id_counter)
            calls = self._calls(condition)
            self._add(condition, NodeType.ASSIGNMENT, defs=[iterator_binding],
                      uses=self._ids(condition), calls=[self._call_name(c) for c in calls],
                      fact={"kind": "iteration_source"})
        loop_id = self._add(
            node,
            NodeType.LOOP_STMT,
            uses={iterator_binding} if iteration else (set() if post_test else self._ids(condition)),
            fact={
                "kind": "loop",
                "loop_type": str(getattr(node, "type", "")),
                "condition_present": condition is not None,
            },
        )
        context: Dict[str, Any] = {"id": loop_id, "breaks": [], "continues": [], "labels": self._statement_labels(node)}
        self._loop_stack.append(context)
        self._cfg_incoming = [loop_id]
        self._controls.append((loop_id, "body"))
        self._containers.append(loop_id)
        if iteration:
            bindings = self._binding_names(initializer)
            if not bindings or initializer.type in {"member_expression", "subscript_expression"}:
                self.graph.diagnostics.append("unsupported_iteration_assignment_target")
            self._add(initializer, NodeType.ASSIGNMENT, defs=bindings,
                      uses={iterator_binding}, fact={"kind": "iteration_binding",
                      "operator": self._text(self._field(node, "operator"))})
        self._visit(self._field(node, "body"))
        self._cfg_incoming = list(dict.fromkeys(self._cfg_incoming + context["continues"]))
        update = self._field(node, "increment") or self._field(node, "update")
        if update is not None and self._cfg_incoming:
            self._visit(update)
        self._containers.pop()
        self._controls.pop()
        if post_test:
            condition_id = self._add(
                condition, NodeType.GUARD_COND, uses=self._ids(condition),
                fact={"kind": "loop_condition", "post_test": True},
            )
            self._add_cfg_edge(condition_id, loop_id)
            exits = [condition_id]
        else:
            for previous in list(self._cfg_incoming):
                self._add_cfg_edge(previous, loop_id)
            # A for(;;) loop has no implicit false-condition exit.
            exits = [loop_id] if condition is not None else []
        exits += [int(value) for value in context["breaks"]]
        self._loop_stack.pop()
        self._cfg_incoming = exits

    def _visit_switch(self, node: tree_sitter.Node) -> None:
        value = self._field(node, "value")
        dispatch = self._add(node, NodeType.GUARD_COND, uses=self._ids(value),
                             fact={"kind": "switch_dispatch"})
        body = self._field(node, "body")
        cases = [child for child in self._named(body)
                 if child.type in {"switch_case", "switch_default"}]
        context: Dict[str, Any] = {"id": dispatch, "breaks": [], "labels": self._statement_labels(node)}
        self._loop_stack.append(context)
        self._containers.append(dispatch)
        checks: Dict[int, int] = {}
        unmatched = dispatch
        for index, case in enumerate(cases):
            if case.type == "switch_default":
                continue
            self._cfg_incoming = [unmatched]
            test = self._field(case, "value")
            check = self._add(test, NodeType.GUARD_COND, uses=self._ids(test),
                              fact={"kind": "switch_case_test"})
            checks[index] = check
            unmatched = check
        fallthrough: List[int] = []
        has_default = False
        for index, case in enumerate(cases):
            default = case.type == "switch_default"
            has_default |= default
            self._cfg_incoming = list(dict.fromkeys(fallthrough + [unmatched if default else checks[index]]))
            self._add(case, NodeType.GUARD_COND, fact={"kind": "switch_case_entry", "default": default})
            test = self._field(case, "value")
            for child in self._named(case):
                if child != test:
                    self._visit(child)
            fallthrough = list(self._cfg_incoming)
        self._containers.pop()
        self._loop_stack.pop()
        self._cfg_incoming = list(dict.fromkeys(
            fallthrough + context["breaks"] + ([] if has_default else [unmatched])))

    def _visit_loop_update(self, node: tree_sitter.Node) -> None:
        """Represent ``i++``/``i += 1`` as a real loop-body mutation."""

        argument = self._field(node, "argument") or self._field(node, "left")
        name = self._first_id(argument)
        node_id = self._add(
            node,
            NodeType.ASSIGNMENT,
            defs=[name] if name else [],
            uses=self._ids(argument),
            fact={
                "kind": "loop_update",
                "operator": self._text(self._field(node, "operator") or node).strip(),
            },
        )
        self.graph.nodes[node_id].semantic_fact["loop_update_variable"] = name

    def _route_jump(self, kind, source, target):
        for frame in reversed(self._jump_cleanup_stack):
            if id(target) in frame["enclosing"]:
                frame["pending"].append((kind, source, target))
                return
        target.setdefault(kind, []).append(source)

    def _visit_try(self, node: tree_sitter.Node) -> None:
        try_id = self._add(node, NodeType.TRY_CONTEXT, fact={"kind": "try_context"})
        body = self._field(node, "body")
        handler = self._field(node, "handler")
        finalizer = self._field(node, "finalizer")
        exits: List[int] = []
        throws: List[int] = []
        catch_throws: List[int] = []
        returns: List[int] = []
        jump_frame = {"enclosing": {id(context) for context in self._loop_stack}, "pending": []}
        self._jump_cleanup_stack.append(jump_frame)
        self._return_stack.append(returns)
        self._throw_stack.append(throws)
        body_start = self._node_id_counter
        for branch_name, branch in (("try", body), ("catch", handler)):
            if branch_name == "catch":
                self._throw_stack.pop()
            if branch is None:
                continue
            if branch_name == "try":
                self._cfg_incoming = [try_id]
            else:
                # Calls may fail even without an explicit throw. Keep these
                # exceptional alternatives distinct from unconditional entry.
                calls = [n.node_id for n in self.graph.nodes.values()
                         if n.node_id >= body_start and n.scope_qualname == self._scope()
                         and n.calls and n.node_type != NodeType.FUNCTION_DEF]
                self._cfg_incoming = list(dict.fromkeys(throws + calls))
            self._controls.append((try_id, branch_name))
            self._containers.append(try_id)
            if branch_name == "catch":
                self._throw_stack.append(catch_throws)
                parameter = self._field(branch, "parameter")
                if parameter is not None:
                    self._add(parameter, NodeType.ASSIGNMENT,
                              defs=self._binding_names(parameter), uses={"\x00exception"},
                              fact={"kind": "catch_binding", "implicit_exception_possible": bool(calls)})
                self._visit(self._field(branch, "body"))
                self._throw_stack.pop()
            else:
                self._visit(branch)
            self._containers.pop()
            self._controls.pop()
            exits.extend(self._cfg_incoming)
        self._return_stack.pop()
        self._jump_cleanup_stack.pop()
        escaping_throws = throws if handler is None else catch_throws
        if finalizer is not None:
            # Clone cleanup per completion category. Merging return and normal
            # paths through one cleanup node would resurrect returned paths.
            normal_exits: List[int] = []
            groups = [("normal", exits, None), ("return", returns, None), ("throw", escaping_throws, None)]
            groups.extend((kind, [source], target) for kind, source, target in jump_frame["pending"])
            for completion, incoming, jump_target in groups:
                if not incoming:
                    continue
                self._cfg_incoming = incoming
                self._controls.append((try_id, "finally"))
                self._containers.append(try_id)
                self._visit(finalizer)
                self._containers.pop()
                self._controls.pop()
                if completion == "normal":
                    normal_exits.extend(self._cfg_incoming)
                elif completion == "return" and self._return_stack:
                    self._return_stack[-1].extend(self._cfg_incoming)
                elif completion == "throw" and self._throw_stack:
                    self._throw_stack[-1].extend(self._cfg_incoming)
                elif completion in {"breaks", "continues"}:
                    for source in self._cfg_incoming:
                        self._route_jump(completion, source, jump_target)
            self._cfg_incoming = normal_exits
        else:
            self._cfg_incoming = exits
            if self._return_stack:
                self._return_stack[-1].extend(returns)
            if self._throw_stack:
                self._throw_stack[-1].extend(escaping_throws)
            for kind, source, target in jump_frame["pending"]:
                self._route_jump(kind, source, target)

    def _visit(self, node: Optional[tree_sitter.Node]) -> None:
        if node is None:
            return
        if node.type in {"program", "statement_block", "class_body"}:
            for child in self._named(node):
                self._visit(child)
        elif node.type == "labeled_statement":
            body = self._field(node, "body")
            if body is not None and body.type in {"labeled_statement", "for_statement", "for_in_statement", "for_of_statement", "while_statement", "do_statement", "switch_statement"}:
                self._visit(body)
            else:
                context = {"labels": [self._text(self._field(node, "label"))] + self._statement_labels(node),
                           "breaks": [], "label_only": True}
                self._loop_stack.append(context)
                self._visit(body)
                self._loop_stack.pop()
                self._cfg_incoming = list(dict.fromkeys(self._cfg_incoming + context["breaks"]))
        elif node.type in {"class_declaration", "class"}:
            name_node = self._field(node, "name")
            class_name = self._text(name_node).strip() if name_node is not None else "AnonymousClass"
            old_scope = list(self._scope_stack)
            self._add(node, NodeType.CLASS_DEF, defs=[class_name], raw=f"class {class_name}")
            self._scope_stack.append(class_name)
            body = self._field(node, "body") or next((c for c in self._named(node) if c.type == "class_body"), None)
            if body:
                self._visit(body)
            self._scope_stack = old_scope
        elif node.type in {"function_declaration", "function_expression", "arrow_function", "method_definition", "generator_function_declaration"}:
            self._visit_function(node)
        elif node.type == "if_statement":
            self._visit_if(node)
        elif node.type in {"lexical_declaration", "variable_declaration", "using_declaration"}:
            declarators = [child for child in self._named(node) if child.type == "variable_declarator"]
            for child in declarators or self._named(node):
                self._visit_declarator(child)
        elif node.type == "expression_statement":
            children = self._named(node)
            if children:
                self._visit_expression(children[0])
        elif node.type in {"return_statement", "throw_statement"}:
            children = self._named(node)
            value = children[0] if children else None
            calls = self._calls(value)
            transaction_call = next((candidate for candidate in calls if self._is_transaction(candidate)), None)
            if transaction_call is not None:
                self._visit_transaction_call(transaction_call)

            if transaction_call is None and node.type == "return_statement" and value is not None and value.type == "ternary_expression":
                cond = self._field(value, "condition")
                consequence = self._field(value, "consequence")
                alternative = self._field(value, "alternative")
                guard_id = self._add(cond, NodeType.GUARD_COND, uses=self._ids(cond),
                                     calls=[self._call_name(c) for c in self._calls(cond)],
                                     fact={"kind": "ternary_condition"})
                self._cfg_incoming = [guard_id]
                self._controls.append((guard_id, "true"))
                self._containers.append(guard_id)
                t_calls = self._calls(consequence)
                t_ret = self._add(consequence, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                  uses=self._ids(consequence), calls=[self._call_name(c) for c in t_calls],
                                  raw=f"return {self._text(consequence)};", fact=self._numeric_fact(consequence))
                if self._return_stack:
                    self._return_stack[-1].append(t_ret)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = [guard_id]
                self._controls.append((guard_id, "false"))
                self._containers.append(guard_id)
                f_calls = self._calls(alternative)
                f_ret = self._add(alternative, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                  uses=self._ids(alternative), calls=[self._call_name(c) for c in f_calls],
                                  raw=f"return {self._text(alternative)};", fact=self._numeric_fact(alternative))
                if self._return_stack:
                    self._return_stack[-1].append(f_ret)
                self._containers.pop()
                self._controls.pop()

                self._cfg_incoming = []
                return

            logical_op = self._logical_operator(value) if (transaction_call is None and node.type == "return_statement") else None
            if logical_op is not None and value is not None:
                l_expr = self._field(value, "left")
                r_expr = self._field(value, "right")
                cond_id = self._add(l_expr, NodeType.GUARD_COND, uses=self._ids(l_expr),
                                    calls=[self._call_name(c) for c in self._calls(l_expr)],
                                    fact={"kind": "short_circuit_condition", "operator": logical_op})
                if logical_op == "&&":
                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "true"))
                    self._containers.append(cond_id)
                    r_calls = self._calls(r_expr)
                    t_ret = self._add(r_expr, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                      uses=self._ids(r_expr), calls=[self._call_name(c) for c in r_calls],
                                      raw=f"return {self._text(r_expr)};", fact=self._numeric_fact(r_expr))
                    if self._return_stack:
                        self._return_stack[-1].append(t_ret)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "false"))
                    self._containers.append(cond_id)
                    l_calls = self._calls(l_expr)
                    f_ret = self._add(l_expr, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                      uses=self._ids(l_expr), calls=[self._call_name(c) for c in l_calls],
                                      raw=f"return {self._text(l_expr)};", fact=self._numeric_fact(l_expr))
                    if self._return_stack:
                        self._return_stack[-1].append(f_ret)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = []
                    return
                else:
                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "true"))
                    self._containers.append(cond_id)
                    l_calls = self._calls(l_expr)
                    t_ret = self._add(l_expr, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                      uses=self._ids(l_expr), calls=[self._call_name(c) for c in l_calls],
                                      raw=f"return {self._text(l_expr)};", fact=self._numeric_fact(l_expr))
                    if self._return_stack:
                        self._return_stack[-1].append(t_ret)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = [cond_id]
                    self._controls.append((cond_id, "false"))
                    self._containers.append(cond_id)
                    r_calls = self._calls(r_expr)
                    f_ret = self._add(r_expr, NodeType.RETURN_VAL, defs=["\x00return_value"],
                                      uses=self._ids(r_expr), calls=[self._call_name(c) for c in r_calls],
                                      raw=f"return {self._text(r_expr)};", fact=self._numeric_fact(r_expr))
                    if self._return_stack:
                        self._return_stack[-1].append(f_ret)
                    self._containers.pop()
                    self._controls.pop()

                    self._cfg_incoming = []
                    return

            if transaction_call is None and value is not None and value.type in {
                "assignment_expression", "augmented_assignment_expression",
            }:
                self._visit_expression(value)
            fact = self._numeric_fact(value)
            # Only the outer return call describes the returned operation.
            # Nested calls inside a transaction callback must not turn the
            # return node itself into an additional unprotected mutation.
            if transaction_call is None and calls:
                call_fact = self._call_fact(calls[0])
                if call_fact:
                    fact.update(call_fact)
            owner_id = self._add(node, NodeType.RAISE_STMT if node.type == "throw_statement" else NodeType.RETURN_VAL, uses=self._ids(value), calls=[self._call_name(c) for c in calls], fact=fact)
            if node.type == "throw_statement":
                self.graph.nodes[owner_id].var_defs.append("\x00exception")
                if self._throw_stack:
                    self._throw_stack[-1].append(owner_id)
            elif self._return_stack:
                self.graph.nodes[owner_id].var_defs.append("\x00return_value")
                self._return_stack[-1].append(owner_id)
            self._cfg_incoming = []
            self._visit_embedded_callbacks(node, owner_id, [])
        elif node.type in {"for_statement", "for_in_statement", "for_of_statement", "while_statement", "do_statement"}:
            self._visit_loop(node)
        elif node.type == "break_statement":
            break_id = self._add(
                node,
                NodeType.BREAK_STMT,
                uses=self._ids(node),
                fact={"kind": "loop_break"},
            )
            target = self._jump_target(node)
            if target is not None:
                self._route_jump("breaks", break_id, target)
            self._cfg_incoming = []
        elif node.type == "continue_statement":
            continue_id = self._add(
                node,
                NodeType.CONTINUE_STMT,
                uses=self._ids(node),
                fact={"kind": "loop_continue"},
            )
            target = self._jump_target(node, continuing=True)
            if target is not None:
                self._route_jump("continues", continue_id, target)
            self._cfg_incoming = []
        elif node.type in {"update_expression", "augmented_assignment_expression"}:
            self._visit_loop_update(node)
        elif node.type in {"await_expression", "parenthesized_expression"}:
            self._visit_expression(node)
        elif node.type == "try_statement":
            self._visit_try(node)
        elif node.type == "import_statement":
            # Keep a concrete module-boundary node.  The import specifier is
            # intentionally not resolved here; package-level resolution is a
            # separate, fail-closed layer.
            self._add(
                node,
                NodeType.IMPORT_STMT,
                uses=self._ids(node),
                fact=self._module_boundary_fact(node),
            )
        elif node.type == "export_statement":
            # ESM exports may contain a declaration.  Emit one boundary
            # marker at the export syntax span, then visit the declaration so
            # its function/body facts remain available as separate nodes.
            self._add(
                node,
                NodeType.IMPORT_STMT,
                uses=self._ids(node),
                fact=self._module_boundary_fact(node),
            )
            for child in self._named(node):
                self._visit(child)
        elif node.type == "switch_statement":
            self._visit_switch(node)
        else:
            for child in self._named(node):
                self._visit(child)

    def _numeric_fact(self, node: Optional[tree_sitter.Node]) -> Dict[str, Any]:
        if node is None:
            return {}
        if not any(child.type == "binary_expression" for child in [node, *node.named_children]):
            return {}
        names = sorted(x for x in self._ids(node) if any(word in x.lower() for word in ("price", "amount", "qty", "quantity", "count", "fee", "total", "balance", "stock", "points")))
        return {"kind": "numeric_arithmetic", "variable": names[0], "checked_variables": names} if names else {}

    def _finalize(self) -> None:
        self.graph.compute_dominators()
        scopes: Dict[str, List[CPGNode]] = {}
        for node in self.graph.nodes.values():
            scopes.setdefault(node.scope_qualname, []).append(node)
        for nodes in scopes.values():
            nodes.sort(key=lambda n: (n.line_num, n.node_id))
            outputs = [n for n in nodes if n.node_type in {NodeType.RETURN_VAL, NodeType.SINK_OPERATION}]
            for node in nodes:
                fact = node.semantic_fact or {}
                if fact.get("kind") == "object_lookup":
                    fact["guard_dominates"] = all(self.graph.dominates(node.node_id, out.node_id) for out in outputs if out.node_id != node.node_id) if outputs else True
                if fact.get("kind") == "state_transition":
                    target = str(fact.get("target_entity", "")) + "." + str(fact.get("target_field", ""))
                    for guard_id, branch in node.control_dependencies:
                        guard = self.graph.nodes.get(guard_id)
                        for comp in (guard.semantic_fact or {}).get("comparisons", []) if guard else []:
                            if comp.get("expression") == target and ((branch == "true" and comp.get("operator") in {"==", "==="}) or (branch == "false" and comp.get("operator") in {"!=", "!=="})):
                                fact.update({"guard_enforced": True, "guard_node_id": guard_id, "guard_entity": fact.get("target_entity"), "expected_value": comp.get("literal"), "guard_dominates": self.graph.dominates(guard_id, node.node_id), "proof_supported": True})
                    if not fact.get("guard_enforced"):
                        for guard in nodes:
                            if guard.node_type != NodeType.GUARD_COND or guard.line_num >= node.line_num or not self.graph.dominates(guard.node_id, node.node_id) or not (guard.semantic_fact or {}).get("terminates"):
                                continue
                            for comp in (guard.semantic_fact or {}).get("comparisons", []):
                                if comp.get("expression") == target and comp.get("operator") in {"!=", "!=="}:
                                    fact.update({"guard_enforced": True, "guard_node_id": guard.node_id, "guard_entity": fact.get("target_entity"), "expected_value": comp.get("literal"), "guard_dominates": True, "proof_supported": True})
                if fact.get("kind") == "numeric_arithmetic":
                    variables = list(fact.get("checked_variables", []))
                    lower = upper = False
                    guard_id = None
                    for guard in nodes:
                        if guard.node_type != NodeType.GUARD_COND or not self.graph.dominates(guard.node_id, node.node_id):
                            continue
                        rejecting = bool((guard.semantic_fact or {}).get("terminates"))
                        for comp in (guard.semantic_fact or {}).get("comparisons", []):
                            if comp.get("expression") not in variables:
                                continue
                            op = comp.get("operator")
                            literal = comp.get("literal", "")
                            if rejecting and op in {"<=", "<"} and literal in {"0", "1"}:
                                lower, guard_id = True, guard_id or guard.node_id
                            if rejecting and op in {">", ">="} and literal.replace(".", "", 1).isdigit():
                                upper, guard_id = True, guard_id or guard.node_id
                            if not rejecting and op in {">", ">="} and literal in {"0", "1"}:
                                lower, guard_id = True, guard_id or guard.node_id
                            if not rejecting and op in {"<=", "<"} and literal.replace(".", "", 1).isdigit():
                                upper, guard_id = True, guard_id or guard.node_id
                    price_server = all("price" not in var.lower() or any("getprice" in n.raw_code.lower() or "catalog" in n.raw_code.lower() for n in nodes) for var in variables)
                    fact.update({"lower_bound": lower, "upper_bound": upper, "server_price": price_server, "guard_node_id": guard_id, "dominates": bool(guard_id), "source_provenance": {var: "unknown" for var in variables}, "missing_lower_bounds": [] if lower else variables, "missing_upper_bounds": [] if upper else variables, "untrusted_price_variables": [] if price_server else [var for var in variables if "price" in var.lower()]})
            lookup = next((n for n in nodes if (n.semantic_fact or {}).get("kind") == "idempotency_candidate" and (n.semantic_fact or {}).get("role") == "lookup"), None)
            registration = next((n for n in nodes if (n.semantic_fact or {}).get("kind") == "idempotency_candidate" and (n.semantic_fact or {}).get("role") == "registration"), None)
            branch = next((n for n in nodes if n.node_type == NodeType.GUARD_COND and (n.semantic_fact or {}).get("terminates") and any("idempot" in c.get("expression", "").lower() or "nonce" in c.get("expression", "").lower() for c in (n.semantic_fact or {}).get("comparisons", []))), None)
            if lookup or registration or branch:
                entry = next((n for n in nodes if n.node_type == NodeType.FUNCTION_DEF), nodes[0] if nodes else None)
                if entry:
                    entry.semantic_fact = {"kind": "idempotency", "complete": bool(lookup and registration and branch), "key_variable": (lookup.semantic_fact or {}).get("key_variable") if lookup else None, "lookup_node_id": lookup.node_id if lookup else None, "registration_node_id": registration.node_id if registration else None, "branch_node_id": branch.node_id if branch else None}

    def _local_binding_keys(self, nodes):
        """Resolve scalar names against lexical declarations before GEN/KILL.

        AST identities are internal keys, never serialized model features.
        Missing reaching definitions in a lexical scope remain unresolved
        (including reads before lexical initialization), not outer aliases.
        """
        lexical_containers = {"statement_block", "switch_body", "for_statement",
                              "for_in_statement", "for_of_statement", "catch_clause", "program"}
        functions = {"function_declaration", "function_expression", "arrow_function", "method_definition"}

        def owner(ast_node, lexical=False):
            current = ast_node.parent
            while current is not None:
                if current.type in functions or current.type == "program" or (lexical and current.type in lexical_containers):
                    return current.id
                current = current.parent
            return -1

        declarations = set()
        for node in nodes.values():
            ast_node = node.ast_node
            parent = ast_node.parent
            lexical = parent is not None and parent.type == "lexical_declaration"
            catch_binding = node.semantic_fact.get("kind") == "catch_binding"
            lexical = lexical or catch_binding
            iteration = node.semantic_fact.get("kind") == "iteration_binding"
            if iteration and parent is not None:
                kind = self._text(self._field(parent, "kind"))
                lexical = kind in {"let", "const"}
            is_declaration = (catch_binding or node.node_type == NodeType.PARAMETER or ast_node.type == "variable_declarator"
                              or (iteration and parent is not None and self._field(parent, "kind") is not None))
            if is_declaration:
                declarations.update((owner(ast_node, lexical), name) for name in node.var_defs)

        def resolve(node, name):
            current = node.ast_node.parent
            while current is not None:
                key = (current.id, name)
                if key in declarations:
                    return key
                if current.type in functions:
                    break
                current = current.parent
            return (owner(node.ast_node), name)

        return {nid: ({resolve(node, name) for name in node.var_defs},
                      {resolve(node, name) for name in node.var_uses})
                for nid, node in nodes.items()}

    def _rebuild_local_dataflow(self) -> None:
        """Solve scalar reaching definitions over each existing CFG component.

        A write kills previous definitions of that binding; branch joins union
        predecessor states and loop backedges iterate to a fixed point. Heap
        aliases and captured bindings remain outside this intraprocedural pass.
        """
        groups = defaultdict(dict)
        for nid, node in self.graph.nodes.items():
            groups[node.scope_qualname][nid] = node
        replacements = []
        local_ids = {}
        for scope, nodes in groups.items():
            binding_keys = self._local_binding_keys(nodes)
            local_ids.update({nid: scope for nid in nodes})
            entries = [nid for nid, node in nodes.items() if node.node_type == NodeType.FUNCTION_DEF]
            if not scope:
                entries = [nid for nid, node in nodes.items() if not any(p in nodes for p in node.cfg_prev)]
            reachable = set()
            pending = list(entries)
            while pending:
                nid = pending.pop()
                if nid in reachable or nid not in nodes:
                    continue
                reachable.add(nid)
                pending.extend(nodes[nid].cfg_next)
            outgoing = {nid: frozenset() for nid in reachable}
            incoming = {}
            queue = deque(sorted(reachable))
            queued = set(queue)
            while queue:
                nid = queue.popleft()
                queued.remove(nid)
                node = nodes[nid]
                before = frozenset().union(*(outgoing[p] for p in node.cfg_prev if p in reachable))
                incoming[nid] = before
                definitions = binding_keys[nid][0]
                after = frozenset((name, source) for name, source in before if name not in definitions)
                after |= frozenset((name, nid) for name in definitions)
                if after != outgoing[nid]:
                    outgoing[nid] = after
                    for target in node.cfg_next:
                        if target in reachable and target not in queued:
                            queue.append(target)
                            queued.add(target)
            for nid in sorted(reachable):
                uses = binding_keys[nid][1]
                replacements.extend((source, nid, name[1]) for name, source in sorted(incoming[nid]) if name in uses)
            # Syntactic returns remain available for audit. Only values whose
            # completion survives finally may flow back to a caller.
            effective = {source for tail in self._return_completion_tails.get(scope, ())
                         for key, source in outgoing.get(tail, ())
                         if key[1] == "\x00return_value"}
            self.graph.effective_function_returns[scope] = tuple(sorted(effective))
        self.graph.edges = [edge for edge in self.graph.edges if edge.edge_type != "DFG"]
        self._edge_keys = {(e.source_id, e.target_id, e.edge_type, e.variable) for e in self.graph.edges}
        for node in self.graph.nodes.values():
            node.dfg_sources = []
        for source, target, name in replacements:
            self._add_dfg_edge(source, target, name)

        for nid, node in self.graph.nodes.items():
            scope = node.scope_qualname
            if not scope or "." not in scope:
                continue
            for var in sorted(node.var_uses):
                if var.startswith("\x00"):
                    continue
                if any(var in local_node.var_defs for local_node in groups.get(scope, {}).values()):
                    continue
                parts = scope.split(".")
                for p_len in range(len(parts) - 1, 0, -1):
                    ancestor_scope = ".".join(parts[:p_len])
                    ancestor_nodes = groups.get(ancestor_scope, {})
                    writes = [anid for anid, anode in ancestor_nodes.items()
                              if var in anode.var_defs]
                    if writes:
                        for write_id in writes:
                            self._add_dfg_edge(write_id, nid, var)
                        break

    def build(self) -> CPGGraph:
        grammar = tree_sitter_javascript.language() if self.language == "javascript" else tree_sitter_typescript.language_typescript()
        parser = tree_sitter.Parser(tree_sitter.Language(grammar))
        tree = parser.parse(self._raw_bytes)
        if tree.root_node.has_error:
            self.graph.diagnostics.append("javascript_syntax_error")
            return self.graph
        if exceeds_javascript_ast_depth(tree.root_node):
            self.graph.diagnostics.append("javascript_ast_depth_limit")
            return self.graph
        self._visit(tree.root_node)
        self._rebuild_local_dataflow()
        self._finalize()
        self._resolve_call_edges()
        return self.graph
