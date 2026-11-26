"""Tests for strict compiler CFG dominance analysis in anonymous logic projection."""

import pytest
from app.anonymous_logic_projection import build_logic_graph, RELATIONS

CONTAINER_PREFIXES = (
    b"(function_declaration",
    b"(function_expression",
    b"(program",
    b"(export_statement",
    b"(statement_block",
)

def is_container(t: bytes) -> bool:
    return any(t.startswith(cp) for cp in CONTAINER_PREFIXES) or (
        t.startswith(b"(variable_declarator") and len(t) > 400
    ) or t.startswith(b"(if_statement")


def test_mutually_exclusive_branches_no_fake_dominance():
    """spawn() and exec() in mutually exclusive if-else branches must NOT have GUARD_DOMINATES."""
    code = """
    function run(cmd) {
        if (process.platform === 'win32') {
            spawn(cmd);
        } else {
            exec(cmd);
        }
    }
    """
    g = build_logic_graph({"test.js": code})
    gd_edges = [
        (s, d) for s, d, r, _ in g.edges
        if RELATIONS[r] == "GUARD_DOMINATES"
    ]
    # Absolutely no fake dominance between mutual exclusion branches
    assert gd_edges == [], f"Expected 0 GUARD_DOMINATES edges, got {gd_edges}"
    # spawn is in a scope with an exec sink that it does not dominate, so it must not be in guard_node_indices
    spawn_nodes = [i for i, t in enumerate(g.texts) if b"SYSTEM_PROCESS_SPAWN_ISOLATED" in t and not is_container(t)]
    assert len(spawn_nodes) == 1
    for sn in spawn_nodes:
        assert sn not in g.guard_node_indices, f"Spawn node {sn} should not be marked as effective guard"


def test_sequential_coercion_strict_dominance():
    """Sequential parseInt() before exec() must strictly dominate the sink."""
    code = """
    function run(pid) {
        var clean = parseInt(pid, 10);
        exec(clean);
    }
    """
    g = build_logic_graph({"test.js": code})
    gd_edges = [
        (s, d) for s, d, r, _ in g.edges
        if RELATIONS[r] == "GUARD_DOMINATES"
    ]
    assert len(gd_edges) >= 1, f"Expected at least 1 GUARD_DOMINATES edge, got {gd_edges}"
    sink_nodes = [
        i for i, t in enumerate(g.texts)
        if b"SYSTEM_COMMAND_EXEC_SINK" in t and not is_container(t) and not t.startswith(b"(if_statement")
    ]
    guard_nodes = [
        i for i, t in enumerate(g.texts)
        if b"STRING_COERCION_PRIMITIVE_GUARD" in t and not is_container(t) and not t.startswith(b"(if_statement")
    ]
    assert len(sink_nodes) == 1
    assert len(guard_nodes) >= 1
    assert any(s in guard_nodes and d in sink_nodes for s, d in gd_edges)
    assert any(gn in g.guard_node_indices for gn in guard_nodes)


def test_bypass_branch_no_dominance():
    """Coercion inside one if branch does NOT dominate an exec() that follows after the if statement."""
    code = """
    function run(x) {
        if (x > 0) {
            x = parseInt(x);
        }
        exec(x);
    }
    """
    g = build_logic_graph({"test.js": code})
    gd_edges = [
        (s, d) for s, d, r, _ in g.edges
        if RELATIONS[r] == "GUARD_DOMINATES"
    ]
    assert gd_edges == [], f"Bypass branch must NOT produce GUARD_DOMINATES edges, got {gd_edges}"
    assert g.guard_node_indices == [], f"Bypass branch guard must not be effective, got {g.guard_node_indices}"


def test_prototype_regex_early_return_dominance():
    """Early return with prototype validation regex must dominate downstream operations."""
    code = """
    function set(obj, key, val) {
        if (/(__proto__|prototype)/.test(key)) {
            return;
        }
        exec(key);
    }
    """
    g = build_logic_graph({"test.js": code})
    gd_edges = [
        (s, d) for s, d, r, _ in g.edges
        if RELATIONS[r] == "GUARD_DOMINATES"
    ]
    assert len(gd_edges) >= 1, f"Expected early-return guard to dominate exec, got {gd_edges}"
    sink_nodes = [
        i for i, t in enumerate(g.texts)
        if b"SYSTEM_COMMAND_EXEC_SINK" in t and not is_container(t) and not t.startswith(b"(if_statement")
    ]
    assert len(sink_nodes) == 1
    assert any(d == sink_nodes[0] for _, d in gd_edges)


def test_standalone_spawn_replacement_no_sink():
    """When exec is replaced with spawn and no sink exists, spawn is recognized as standalone barrier."""
    code = """
    function run(cmd) {
        spawn(cmd);
    }
    """
    g = build_logic_graph({"test.js": code})
    spawn_nodes = [i for i, t in enumerate(g.texts) if b"SYSTEM_PROCESS_SPAWN_ISOLATED" in t and not is_container(t)]
    assert len(spawn_nodes) == 1
    assert spawn_nodes[0] in g.guard_node_indices


def test_prototype_key_is_never_guard():
    """JS_BUILTIN_PROTOTYPE_KEY must never be considered a guard."""
    code = """
    function pollute(obj, key, val) {
        var p = '__proto__';
        obj[p] = val;
    }
    """
    g = build_logic_graph({"test.js": code})
    proto_nodes = [i for i, t in enumerate(g.texts) if b"JS_BUILTIN_PROTOTYPE_KEY" in t and not is_container(t)]
    assert len(proto_nodes) >= 1
    for pn in proto_nodes:
        assert pn not in g.guard_node_indices, f"Node {pn} with prototype key was treated as guard!"
