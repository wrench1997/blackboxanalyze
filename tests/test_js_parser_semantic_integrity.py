"""Behavioral graph contracts for parser repairs; no package execution."""
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.cpg_engine.ast_dataflow import NodeType


def build(source):
    return JavaScriptCPGBuilder(source, file_path="index.js").build()


def test_labeled_continue_targets_outer_update():
    graph = build('function f(n){outer:for(let i=0;i<n;i++){while(n){continue outer;}}}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.CONTINUE_STMT)
    update = next(n for n in graph.nodes.values() if n.raw_code == 'i++')
    assert jump.cfg_next == [update.node_id]


def test_labeled_break_exits_both_nested_loops():
    graph = build('function f(n){outer:while(n){while(n){break outer;}inside();}after();}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.BREAK_STMT)
    after = next(n for n in graph.nodes.values() if 'after' in n.calls)
    assert jump.cfg_next == [after.node_id]


def test_labeled_block_break_passes_through_finally():
    graph = build('function f(){outer:{try{break outer;}finally{clean();}inside();}after();}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.BREAK_STMT)
    cleanup = graph.nodes[jump.cfg_next[0]]
    after = next(n for n in graph.nodes.values() if 'after' in n.calls)
    assert 'clean' in cleanup.calls
    assert cleanup.cfg_next == [after.node_id]


def test_finally_return_overrides_original_return_value():
    graph = build('function f(x){try{return x;}finally{return 2;}}function g(x){return f(x);}')
    effective = graph.effective_function_returns['f']
    assert {graph.nodes[i].raw_code for i in effective} == {'return 2;'}
    returned_edges = [e for e in graph.edges if e.edge_type == 'RETURN' and graph.nodes[e.source_id].scope_qualname == 'f']
    assert {e.source_id for e in returned_edges} == set(effective)


def test_finally_throw_cancels_return_to_caller():
    graph = build('function f(x){try{return x;}finally{throw 2;}}function g(x){return f(x);}')
    assert graph.effective_function_returns['f'] == ()
    assert not [e for e in graph.edges if e.edge_type == 'RETURN' and graph.nodes[e.source_id].scope_qualname == 'f']


def test_cleanup_assignment_does_not_change_captured_return_value():
    graph = build('function f(x){try{return x;}finally{x=2;}}')
    effective = graph.effective_function_returns['f']
    assert len(effective) == 1
    assert graph.nodes[effective[0]].dfg_sources == [graph.function_parameters['f'][0]]


def test_cross_module_only_receives_effective_return():
    from app.cpg_engine.javascript_package import JavaScriptPackageGraph
    package = JavaScriptPackageGraph.build_from_files({
        'index.js': "import {f} from './lib.js';export function g(x){return f(x);}",
        'lib.js': 'export function f(x){try{return x;}finally{return 2;}}',
    })
    edge = next(e for e in package.inter_module_call_edges if e.call_expression == 'f')
    assert {package.file_subgraphs['lib.js'].nodes[i].raw_code for i in edge.return_source_node_ids} == {'return 2;'}


def test_continue_runs_cleanup_before_for_update():
    graph = build('function f(n){for(let i=0;i<n;i++){try{continue;}finally{clean();}}}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.CONTINUE_STMT)
    update = next(n for n in graph.nodes.values() if n.raw_code == 'i++')
    cleanup = graph.nodes[jump.cfg_next[0]]
    assert 'clean' in cleanup.calls
    assert cleanup.cfg_next == [update.node_id]


def test_break_runs_cleanup_before_loop_exit():
    graph = build('function f(n){while(n){try{break;}finally{clean();}}after();}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.BREAK_STMT)
    after = next(n for n in graph.nodes.values() if 'after' in n.calls)
    cleanup = graph.nodes[jump.cfg_next[0]]
    assert 'clean' in cleanup.calls
    assert cleanup.cfg_next == [after.node_id]


def test_inner_loop_break_does_not_exit_surrounding_try_early():
    graph = build('function f(n){try{while(n){break;}inside();}finally{clean();}}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.BREAK_STMT)
    inside = next(n for n in graph.nodes.values() if 'inside' in n.calls)
    assert jump.cfg_next == [inside.node_id]


def test_finally_continue_overrides_pending_break():
    graph = build('function f(n){for(let i=0;i<n;i++){try{break;}finally{continue;}}after();}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.BREAK_STMT)
    override = next(n for n in graph.nodes.values() if n.node_type == NodeType.CONTINUE_STMT)
    update = next(n for n in graph.nodes.values() if n.raw_code == 'i++')
    assert jump.cfg_next == [override.node_id]
    assert override.cfg_next == [update.node_id]


def test_return_runs_finally_without_falling_through():
    graph = build('function f(x){try{return x;}finally{clean();}after();}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    clean = next(n for n in graph.nodes.values() if 'clean' in n.calls)
    after = next(n for n in graph.nodes.values() if 'after' in n.calls)
    assert returned.cfg_next == [clean.node_id]
    assert clean.cfg_next == []
    assert after.cfg_prev == []


def test_mixed_normal_and_return_cleanup_do_not_merge():
    graph = build('function f(x){try{if(x)return x;}finally{clean();}after();}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    after = next(n for n in graph.nodes.values() if 'after' in n.calls)
    return_cleanup = graph.nodes[returned.cfg_next[0]]
    assert 'clean' in return_cleanup.calls
    assert return_cleanup.cfg_next == []
    assert return_cleanup.node_id not in after.cfg_prev
    assert len(after.cfg_prev) == 1


def test_catch_rethrow_runs_cleanup_before_outer_handler():
    graph = build('function f(x){try{try{throw x;}catch(e){throw e;}finally{clean();}}catch(z){use(z);}}')
    rethrow = next(n for n in graph.nodes.values() if n.raw_code == 'throw e;')
    cleanup = graph.nodes[rethrow.cfg_next[0]]
    assert 'clean' in cleanup.calls
    outer_binding = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'catch_binding' and n.var_defs == ['z'])
    assert outer_binding.node_id in cleanup.cfg_next
    assert outer_binding.node_id not in rethrow.cfg_next


def test_explicit_throw_flows_into_catch_binding():
    graph = build('function f(x){try{throw x;}catch(e){return e;}}')
    thrown = next(n for n in graph.nodes.values() if n.node_type == NodeType.RAISE_STMT)
    caught = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'catch_binding')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert caught.cfg_prev == [thrown.node_id]
    assert caught.dfg_sources == [thrown.node_id]
    assert returned.dfg_sources == [caught.node_id]


def test_catch_does_not_run_from_nonthrowing_literal_assignment():
    graph = build('function f(x){try{x=1;}catch(e){x=2;}return x;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'x=1'}


def test_nested_function_throw_does_not_enter_enclosing_catch():
    graph = build('function f(x){try{function g(){throw x;}x=1;}catch(e){x=2;}return x;}')
    caught = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'catch_binding')
    assert caught.cfg_prev == []


def test_block_let_does_not_overwrite_outer_parameter():
    graph = build('function f(x){ {let x=2;use(x);} return x;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    call = next(n for n in graph.nodes.values() if 'use' in n.calls)
    assert returned.dfg_sources == [graph.function_parameters['f'][0]]
    assert {graph.nodes[i].raw_code for i in call.dfg_sources} == {'x=2'}


def test_block_var_does_overwrite_function_parameter():
    graph = build('function f(x){ {var x=2;} return x;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'x=2'}


def test_read_before_let_is_not_bound_to_outer_value():
    graph = build('function f(x){ {use(x);let x=2;} }')
    call = next(n for n in graph.nodes.values() if 'use' in n.calls)
    assert not call.dfg_sources


def test_loop_let_binding_does_not_escape_into_outer_return():
    graph = build('function f(x,items){for(let x of items){use(x);}return x;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert returned.dfg_sources == [graph.function_parameters['f'][0]]


def test_for_of_destructuring_binds_body_to_iteration_source():
    graph = build('function f(items){for(const {a:x} of items){use(x);}}')
    binding = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'iteration_binding')
    source = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'iteration_source')
    call = next(n for n in graph.nodes.values() if 'use' in n.calls)
    assert binding.var_defs == ['x']
    assert source.node_id in binding.dfg_sources
    assert binding.node_id in call.dfg_sources
    assert graph.function_parameters['f'][0] in source.dfg_sources


def test_for_in_retains_zero_iteration_old_value():
    graph = build('function f(o){let k=0;for(k in o){use(k);}return k;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'k=0', 'k'}


def test_iteration_source_is_not_reevaluated_after_body_overwrite():
    graph = build('function f(items,other){for(const x of items){items=other;use(x);}}')
    source = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'iteration_source')
    assert source.dfg_sources == [graph.function_parameters['f'][0]]


def test_switch_break_keeps_cases_mutually_exclusive():
    graph = build('function f(k){let y=0;switch(k){case 1:y=1;break;case 2:use(y);break;}return y;}')
    call = next(n for n in graph.nodes.values() if 'use' in n.calls)
    assert {graph.nodes[i].raw_code for i in call.dfg_sources} == {'y=0'}


def test_switch_fallthrough_keeps_prior_case_write():
    graph = build('function f(k){let y=0;switch(k){case 1:y=1;case 2:use(y);}}')
    call = next(n for n in graph.nodes.values() if 'use' in n.calls)
    assert {graph.nodes[i].raw_code for i in call.dfg_sources} == {'y=0', 'y=1'}


def test_switch_default_covers_no_match_path():
    graph = build('function f(k){let y=0;switch(k){case 1:y=1;break;default:y=2;}return y;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'y=1', 'y=2'}


def test_switch_break_stays_inside_outer_loop():
    graph = build('function f(k){while(k){switch(k){default:break;}use(k);}return k;}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.BREAK_STMT)
    call = next(n for n in graph.nodes.values() if 'use' in n.calls)
    assert jump.cfg_next == [call.node_id]


def test_switch_continue_targets_outer_loop_update():
    graph = build('function f(k){for(let i=0;i<k;i++){switch(k){default:continue;}}}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.CONTINUE_STMT)
    update = next(n for n in graph.nodes.values() if n.raw_code == 'i++')
    assert jump.cfg_next == [update.node_id]


def test_for_continue_passes_through_update():
    graph = build('function f(n){for(let i=0;i<n;i++){continue;}return n;}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.CONTINUE_STMT)
    update = next(n for n in graph.nodes.values() if n.raw_code == 'i++')
    loop = next(n for n in graph.nodes.values() if n.node_type == NodeType.LOOP_STMT)
    assert jump.cfg_next == [update.node_id]
    assert loop.node_id in update.cfg_next


def test_do_while_cannot_skip_first_write():
    graph = build('function f(flag,x){do{x=2;}while(flag);return x;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'x=2'}


def test_do_continue_reaches_post_condition():
    graph = build('function f(flag){do{continue;}while(flag);return flag;}')
    jump = next(n for n in graph.nodes.values() if n.node_type == NodeType.CONTINUE_STMT)
    condition = next(n for n in graph.nodes.values() if n.semantic_fact.get('post_test'))
    assert jump.cfg_next == [condition.node_id]


def test_unconditional_for_has_no_false_exit():
    graph = build('function f(x){for(;;){x=2;}return x;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert returned.cfg_prev == []


def test_arrow_binding_parameter_and_implicit_return():
    graph = build("const f = x => x + 1; function g(a){return f(a);}")
    target = graph.nodes[graph.function_nodes["f"]]
    params = graph.function_parameters["f"]
    returns = graph.function_returns["f"]
    assert len(params) == len(returns) == 1
    assert params[0] in graph.nodes[returns[0]].dfg_sources
    assert any(e.edge_type == "CALL" and e.target_id == target.node_id for e in graph.edges)


def test_callback_body_does_not_become_outer_call_or_use():
    graph = build("function f(a){return a.map(x=>helper(x));} function helper(x){return x;}")
    outer = next(n for n in graph.nodes.values() if n.scope_qualname == "f" and n.node_type == NodeType.RETURN_VAL)
    assert "x" not in outer.var_uses
    assert "helper" not in outer.calls
    helper = graph.function_nodes["helper"]
    callers = [graph.nodes[e.source_id] for e in graph.edges if e.edge_type == "CALL" and e.target_id == helper]
    assert callers and all(n.scope_qualname.startswith("f.") for n in callers)


def test_function_initializer_does_not_read_body_variables():
    graph = build("const f = (x) => { const y=x; return y; };")
    declaration = next(n for n in graph.nodes.values() if n.ast_type == "variable_declarator" and n.scope_qualname == "")
    assert declaration.var_uses == []


def test_read_before_write_is_preserved_but_literal_overwrite_is_not_a_read():
    for operation in ("x += 1", "x = x + 1"):
        graph = build("function f(x){" + operation + ";return x;}")
        parameter = graph.function_parameters["f"][0]
        assignment = next(n for n in graph.nodes.values() if n.ast_type in {"assignment_expression", "augmented_assignment_expression"})
        assert "x" in assignment.var_uses
        assert parameter in assignment.dfg_sources
    graph = build("function f(x){x=2;return x;}")
    assignment = next(n for n in graph.nodes.values() if n.ast_type == "assignment_expression")
    assert assignment.var_uses == []


def test_invalid_source_cannot_return_silent_partial_graph():
    graph = build("function f(x) { if (x) return x;")
    assert graph.diagnostics == ["javascript_syntax_error"]
    assert not graph.nodes


def test_destructuring_binds_values_not_property_names():
    graph = build("function f(o){const {a: alias,b,...rest}=o;return alias+b+rest.c;}")
    declaration = next(n for n in graph.nodes.values() if n.ast_type == "variable_declarator")
    assert set(declaration.var_defs) == {"alias", "b", "rest"}
    returned = graph.nodes[graph.function_returns["f"][0]]
    assert declaration.node_id in returned.dfg_sources
    assert {e.variable for e in graph.edges if e.edge_type == "DFG" and e.target_id == returned.node_id} == {"alias", "b", "rest"}


def test_destructured_parameter_retains_one_argument_position():
    graph = build("function f({a:x,b:y},z){return x+y+z;}")
    params = graph.function_parameters["f"]
    assert len(params) == 2
    assert set(graph.nodes[params[0]].var_defs) == {"x", "y"}
    returned = graph.nodes[graph.function_returns["f"][0]]
    assert set(params).issubset(returned.dfg_sources)


def test_overwrite_kills_prior_value_at_return():
    graph = build("function f(flag,x){let y=0;if(flag){y=x;}y=2;return y;}")
    returned = graph.nodes[graph.function_returns["f"][0]]
    assert [graph.nodes[i].raw_code for i in returned.dfg_sources] == ["y=2"]


def test_mutually_exclusive_branch_does_not_read_other_branch_definition():
    graph = build("function f(flag,x){let y=0;if(flag){y=x;}else{use(y);}return y;}")
    call = next(n for n in graph.nodes.values() if "use" in n.calls)
    assert [graph.nodes[i].raw_code for i in call.dfg_sources] == ["y=0"]
    returned = graph.nodes[graph.function_returns["f"][0]]
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {"y=0", "y=x"}


def test_loop_carried_value_and_zero_iteration_path_survive():
    graph = build("function f(flag,x){while(flag){x=x+1;}return x;}")
    write = next(n for n in graph.nodes.values() if n.raw_code == "x=x+1")
    initial = graph.function_parameters["f"][1]
    assert set(write.dfg_sources) == {initial, write.node_id}
    returned = graph.nodes[graph.function_returns["f"][0]]
    assert set(returned.dfg_sources) == {initial, write.node_id}


def test_terminated_branch_definition_does_not_reach_join():
    graph = build("function f(flag,x){let y=0;if(flag){y=x;return y;}return y;}")
    returned = graph.nodes[graph.function_returns["f"][-1]]
    assert [graph.nodes[i].raw_code for i in returned.dfg_sources] == ["y=0"]


def test_cross_file_join_preserves_all_reaching_sources():
    from app.cpg_engine.javascript_package import JavaScriptPackageGraph
    package = JavaScriptPackageGraph.build_from_files({
        "index.js": "import {f} from './lib.js'; export function api(flag,x){let y=0;if(flag)y=x;return f(y);}",
        "lib.js": "export function f(z){return z;}",
    })
    edge = next(e for e in package.inter_module_call_edges if e.call_expression == "f")
    assert not edge.has_arity_or_binding_ambiguity
    assert edge.argument_bindings[0].argument_node_id is None
    binding = edge.argument_bindings[0]
    sources = set(binding.source_node_ids)
    assert {package.file_subgraphs['index.js'].nodes[i].raw_code for i in sources} == {'y=0', 'y=x'}
    assert {e.source_id for e in package.cross_module_dfg_edges if e.target_id == binding.callee_param_node_id} == sources
    from app.cpg_engine.semantic_logic_evidence import SemanticLogicEvidenceAnalyzer
    relations = SemanticLogicEvidenceAnalyzer._all_edges(package)
    assert {e.source_node_id for e in relations if e.relation == 'PARAM_IN' and e.target_node_id == binding.callee_param_node_id} == sources


def test_cross_file_overwrite_uses_reaching_definition():
    from app.cpg_engine.javascript_package import JavaScriptPackageGraph
    package = JavaScriptPackageGraph.build_from_files({
        "index.js": "import {f} from './lib.js'; export function api(x){let y=x;y=2;return f(y);}",
        "lib.js": "export function f(z){return z;}",
    })
    edge = next(e for e in package.inter_module_call_edges if e.call_expression == "f")
    assert not edge.has_arity_or_binding_ambiguity
    source = package.file_subgraphs['index.js'].nodes[edge.argument_bindings[0].argument_node_id]
    assert source.raw_code == 'y=2'


def test_ternary_assignment_branches_and_reaches_join():
    graph = build('function f(flag, x){const y = flag ? x : 2; return y;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert len(returned.dfg_sources) == 2
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'y = x', 'y = 2'}
    guard = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'ternary_condition')
    assert guard.raw_code == 'flag'


def test_ternary_return_creates_two_effective_returns():
    graph = build('function f(flag, x){return flag ? x : 0;}')
    effective = graph.effective_function_returns['f']
    assert len(effective) == 2
    assert {graph.nodes[i].raw_code for i in effective} == {'return x;', 'return 0;'}


def test_logical_and_short_circuit_statement():
    graph = build('function f(flag){flag && doAction(); return flag;}')
    guard = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'short_circuit_condition')
    call = next(n for n in graph.nodes.values() if 'doAction' in n.calls)
    return_node = graph.nodes[graph.function_returns['f'][0]]
    assert call.node_id in guard.cfg_next
    assert return_node.node_id in guard.cfg_next
    assert (guard.node_id, 'true') in call.control_dependencies


def test_logical_or_assignment_branches():
    graph = build('function f(x, fallback){const y = x || fallback; return y;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert len(returned.dfg_sources) == 2
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'y = x', 'y = fallback'}


def test_nullish_coalescing_assignment():
    graph = build('function f(opt, d){const y = opt ?? d; return y;}')
    returned = graph.nodes[graph.function_returns['f'][0]]
    assert len(returned.dfg_sources) == 2
    assert {graph.nodes[i].raw_code for i in returned.dfg_sources} == {'y = opt', 'y = d'}


def test_nested_destructuring_with_default_call():
    graph = build('function f(req){const { a: { b = getDefault() } } = req; return b;}')
    decl = next(n for n in graph.nodes.values() if 'b' in n.var_defs)
    assert 'getDefault' in decl.calls
    assert 'req' in decl.var_uses


def test_parameter_default_expression_preserves_uses_and_calls():
    graph = build('function f(x = getDefaultVal()){return x;}')
    param = graph.nodes[graph.function_parameters['f'][0]]
    assert param.semantic_fact.get('has_default') is True
    assert 'getDefaultVal' in param.calls


def test_interprocedural_escaping_throw_flows_to_catch_param():
    graph = build('''
    function worker(){throw 1;}
    function caller(){try{worker();}catch(e){return e;}}
    ''')
    assert len(graph.effective_function_throws['worker']) == 1
    throw_node_id = graph.effective_function_throws['worker'][0]
    catch_param = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'catch_binding')
    assert throw_node_id in catch_param.dfg_sources
    caller_return = graph.nodes[graph.function_returns['caller'][0]]
    assert catch_param.node_id in caller_return.dfg_sources


def test_unhandled_call_bubbles_escaping_throw():
    graph = build('''
    function base(){throw 42;}
    function mid(){base();}
    function top(){try{mid();}catch(err){return err;}}
    ''')
    assert len(graph.effective_function_throws['base']) == 1
    assert len(graph.effective_function_throws['mid']) == 1
    assert graph.effective_function_throws['base'] == graph.effective_function_throws['mid']
    err_node = next(n for n in graph.nodes.values() if n.semantic_fact.get('kind') == 'catch_binding')
    base_throw_id = graph.effective_function_throws['base'][0]
    assert base_throw_id in err_node.dfg_sources


def test_closure_captures_reassigned_variable():
    graph = build('''
    function f(x){
        let y = 1;
        function g(){return y;}
        y = 2;
        return g();
    }
    ''')
    returned_y = graph.nodes[graph.function_returns['f.g'][0]]
    assert len(returned_y.dfg_sources) == 2
    sources_defs = [graph.nodes[i].raw_code for i in returned_y.dfg_sources]
    assert any('1' in s for s in sources_defs)
    assert any('2' in s for s in sources_defs)


def test_closure_local_shadowing_does_not_read_outer():
    graph = build('''
    function f(){
        let y = 1;
        function g(){let y = 2; return y;}
        return g();
    }
    ''')
    returned_y = graph.nodes[graph.function_returns['f.g'][0]]
    assert len(returned_y.dfg_sources) == 1
    assert graph.nodes[returned_y.dfg_sources[0]].scope_qualname == 'f.g'


def test_arrow_ternary_expression_body():
    graph = build('const f = (flag, x) => flag ? x : 0;')
    effective = graph.effective_function_returns['f']
    assert len(effective) == 2
    assert {graph.nodes[i].raw_code for i in effective} == {'x', '0'}


def test_package_reexport_chain_resolves_defining_node():
    from app.cpg_engine.javascript_package import JavaScriptPackageGraph
    pkg = JavaScriptPackageGraph.build_from_files({
        'index.js': "export { f as api } from './mid.js';",
        'mid.js': "export { f } from './leaf.js';",
        'leaf.js': "export function f(x){return x + 1;}",
    })
    api_exp = pkg.public_api_table.get('api')
    assert api_exp is not None
    assert api_exp.defining_file == 'leaf.js'
    assert api_exp.defining_node_id is not None
    defining_node = pkg.file_subgraphs['leaf.js'].nodes[api_exp.defining_node_id]
    assert 'f' in defining_node.var_defs


def test_prototype_method_naming_and_this_call_resolution():
    graph = build('''
    function MyClass() {}
    MyClass.prototype.helper = function() { return 42; };
    MyClass.prototype.entry = function() { return this.helper(); };
    ''')
    assert 'helper' in graph.function_nodes
    assert 'entry' in graph.function_nodes
    assert 'MyClass.prototype.helper' in graph.function_nodes
    helper_id = graph.function_nodes['helper']
    call_nodes = [n for n in graph.nodes.values() if 'this.helper' in n.calls]
    assert len(call_nodes) == 1
    assert helper_id in call_nodes[0].call_edge_targets


def test_object_literal_method_naming_and_registration():
    graph = build('''
    const service = {
        fetchData: function() { return 1; },
        compute: () => 2
    };
    ''')
    assert 'fetchData' in graph.function_nodes
    assert 'compute' in graph.function_nodes
    fn_node = graph.nodes[graph.function_nodes['fetchData']]
    assert fn_node.node_type == NodeType.FUNCTION_DEF
    assert 'fetchData' in fn_node.var_defs


def test_assignment_rhs_function_does_not_create_fake_call_edge():
    graph = build('exports.run = function() { return 10; };')
    assert 'run' in graph.function_nodes
    run_id = graph.function_nodes['run']
    # The assignment node that binds exports.run must not have a CALL edge to run_id
    assignment = next(n for n in graph.nodes.values() if n.ast_type == 'assignment_expression')
    assert run_id not in assignment.call_edge_targets
    call_edges = [e for e in graph.edges if e.edge_type == 'CALL' and e.source_id == assignment.node_id]
    assert len(call_edges) == 0


def test_commonjs_require_assignment_and_reexport_resolution():
    from app.cpg_engine.javascript_package import JavaScriptPackageGraph
    pkg = JavaScriptPackageGraph.build_from_files({
        'index.js': "module.exports = require('./lib');",
        'lib/index.js': "exports.add = function(a, b) { return a + b; }; exports.Sub = class Sub {};",
    })
    assert 'add' in pkg.public_api_table
    assert 'Sub' in pkg.public_api_table
    add_sym = pkg.public_api_table['add']
    assert add_sym.is_function is True
    assert add_sym.is_class is False
    assert add_sym.defining_file == 'lib/index.js'
    sub_sym = pkg.public_api_table['Sub']
    assert sub_sym.is_class is True
    assert sub_sym.is_function is False
    assert sub_sym.defining_file == 'lib/index.js'


def test_commonjs_property_require_reexport():
    from app.cpg_engine.javascript_package import JavaScriptPackageGraph
    pkg = JavaScriptPackageGraph.build_from_files({
        'index.js': "exports.calc = require('./calc');",
        'calc.js': "module.exports = function(x) { return x * 2; };",
    })
    assert 'calc' in pkg.public_api_table
    calc_sym = pkg.public_api_table['calc']
    assert calc_sym.defining_file == 'calc.js'
    assert calc_sym.is_function is True
    assert pkg.exports_by_file['index.js']['calc'].is_reexport is True


def test_cpg_builder_rejects_pathological_ast_depth_before_recursive_visit():
    depth = 70
    source = ("".join(f"function f{i}(){{" for i in range(depth))
              + "return 1;" + "}" * depth)
    graph = build(source)
    assert graph.nodes == {}
    assert graph.diagnostics == ["javascript_ast_depth_limit"]
