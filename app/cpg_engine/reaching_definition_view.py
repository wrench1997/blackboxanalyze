"""Research-only intraprocedural scalar reaching definitions.

GEN/KILL over CFG, not source order. This does not model heaps, closures,
exceptions or interprocedural aliases and does not replace the global graph.
"""
from collections import defaultdict


def scalar_reaching_edges(graph, scope):
    nodes={i:n for i,n in graph.nodes.items() if (n.scope_qualname or n.scope_id or '')==scope}
    if not nodes: raise ValueError('Missing scope')
    edges=[e for e in graph.edges if e.edge_type=='CFG' and e.source_id in nodes and e.target_id in nodes]
    incoming=defaultdict(set); outgoing=defaultdict(set)
    for e in edges:
        incoming[e.target_id].add(e.source_id); outgoing[e.source_id].add(e.target_id)
    # Scope entry is established by the graph, not a minimum source line.
    entries={i for i,n in nodes.items() if n.node_type.value=='FunctionDef'}
    if len(entries)!=1: raise ValueError('Ambiguous CFG entry')
    reachable=set(); stack=list(entries)
    while stack:
        i=stack.pop()
        if i in reachable: continue
        reachable.add(i); stack.extend(outgoing[i])
    states={i:frozenset() for i in reachable}
    def scalar(name): return name.isidentifier()
    for _ in range(max(1,len(nodes)*len(nodes)+1)):
        changed=False
        for i in sorted(reachable):
            before=set().union(*(states[p] for p in incoming[i] if p in reachable))
            definitions={v for v in nodes[i].var_defs if scalar(v)}
            after=frozenset({(v,d) for v,d in before if v not in definitions}|{(v,i) for v in definitions})
            if after!=states[i]: states[i]=after; changed=True
        if not changed: break
    else: raise ValueError('Reaching definitions did not converge')
    result=[]
    for i in sorted(reachable):
        before=set().union(*(states[p] for p in incoming[i] if p in reachable))
        uses=set(nodes[i].var_uses)
        result.extend((d,i,v) for v,d in sorted(before) if v in uses)
    return result


def scalar_graph_view(graph, scope):
    """Copy graph and replace only within-scope scalar DFG facts.

    Non-scalar and cross-scope edges remain untouched; their semantics are not
    certified by this pass. Callers must separately bound the accepted syntax.
    """
    import copy
    from app.cpg_engine.ast_dataflow import CPGEdge
    # Parser nodes are read-only handles (Tree-sitter handles are not picklable).
    # Copy mutable graph metadata, retaining these source-tree references.
    revised=copy.deepcopy(graph,{id(n.ast_node):n.ast_node for n in graph.nodes.values()})
    ids={i for i,n in graph.nodes.items() if (n.scope_qualname or n.scope_id or '')==scope}
    revised.edges=[e for e in revised.edges if not(e.edge_type=='DFG' and e.source_id in ids
                   and e.target_id in ids and e.variable and e.variable.isidentifier())]
    revised.edges.extend(CPGEdge(source,target,'DFG',variable) for source,target,variable in scalar_reaching_edges(graph,scope))
    # Mirror edge records; stale node-side source arrays would defeat the fix.
    for node in revised.nodes.values(): node.dfg_sources=[]
    for edge in revised.edges:
        if edge.edge_type=='DFG' and edge.source_id not in revised.nodes[edge.target_id].dfg_sources:
            revised.nodes[edge.target_id].dfg_sources.append(edge.source_id)
    return revised
