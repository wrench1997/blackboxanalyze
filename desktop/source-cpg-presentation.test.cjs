'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {summarize,summarizeSourceFlows}=require('./source-cpg-presentation.js');

test('source view distinguishes projected but partial CPG from model capability',()=>{
  assert.equal(summarize({status:'projected',node_count:8,edge_count:12,
    lexical_coverage:'partial',owned_terminal_count:31,source_terminal_count:34,
    model_binding:'not_registered',known_gaps:['unowned_lexical_regions']}),
    'CPG 8 节点 / 12 边 · 词法归属部分 31/34 · 模型未接入 · 1 类表示缺口');
});

test('source view preserves legacy, unavailable, and malformed count states',()=>{
  assert.equal(summarize(null),'CPG 未记录（历史记录）');
  assert.equal(summarize({status:'unavailable',reason:'analysis_worker_native_failure'}),
    'CPG 未完成：analysis_worker_native_failure');
  assert.equal(summarize({status:'projected',node_count:-1,edge_count:'x',
    model_binding:'not_registered'}),
    'CPG 未知 节点 / 未知 边 · 词法归属未记录 · 模型未接入');
});

const v2Flow=(overrides={})=>({
  schema:'bba-browser-source-flow-v2',
  status:'candidate_paths_observed',
  analysis_scope:'same_script_cpg_reaching_definitions_with_resolved_call_parameters',
  omitted_path_count:0,
  paths:[{
    source_category:'http_response_json',sink_category:'dom_markup_write',
    source_line:12,source_column:9,sink_line:40,sink_column:5,
    relation:'resolved_call_parameter',reaching_definition_hops:2,
    sanitization:'not_evaluated',control_flow:'not_evaluated',
  }],
  ...overrides,
});

test('source-flow projection exposes bounded, de-identified static candidate coordinates',()=>{
  const projection=summarizeSourceFlows([{source_sink_flow:v2Flow(),path:'https://private.invalid/app.js?token=secret'}]);
  assert.equal(projection.state,'candidate_paths_observed');
  assert.equal(projection.candidatePathCount,1);
  assert.deepEqual(projection.paths,[{
    scriptIndex:1,sourceLabel:'HTTP JSON 响应',sinkLabel:'DOM 标记写入',
    sourceLine:12,sourceColumn:9,sinkLine:40,sinkColumn:5,
    relationLabel:'已解析调用参数',hops:2,scopeLabel:'同脚本 CPG 定义 / 调用参数关系',
  }]);
  assert.equal(JSON.stringify(projection).includes('private.invalid'),false);
  assert.equal(JSON.stringify(projection).includes('secret'),false);
});

test('source-flow v3 displays prototype mutation candidates and rejects them under legacy schemas',()=>{
  const prototypeFlow={
    schema:'bba-browser-source-flow-v3',
    status:'candidate_paths_observed',
    analysis_scope:'same_script_cpg_reaching_definitions_with_resolved_call_parameters_and_explicit_prototype_sinks',
    omitted_path_count:0,
    paths:[{
      source_category:'url_location',sink_category:'prototype_set_operation',
      source_line:3,source_column:21,sink_line:4,sink_column:1,
      relation:'reaching_definition',reaching_definition_hops:1,
      sanitization:'not_evaluated',control_flow:'not_evaluated',
    }],
  };
  const projection=summarizeSourceFlows([{source_sink_flow:prototypeFlow}]);
  assert.equal(projection.state,'candidate_paths_observed');
  assert.equal(projection.paths[0].sinkLabel,'原型设置操作');
  assert.match(projection.paths[0].scopeLabel,/显式原型操作候选/);
  const legacy={...prototypeFlow,schema:'bba-browser-source-flow-v2',
    analysis_scope:'same_script_cpg_reaching_definitions_with_resolved_call_parameters'};
  const rejected=summarizeSourceFlows([{source_sink_flow:legacy}]);
  assert.equal(rejected.state,'partial');
  assert.equal(rejected.invalidCount,1);
});

test('source-flow projection reports complete no-path only when every script says so',()=>{
  const noPath={schema:'bba-browser-source-flow-v1',status:'no_local_path_observed',
    analysis_scope:'same_script_same_function_reaching_definitions',omitted_path_count:0,paths:[]};
  assert.equal(summarizeSourceFlows([{source_sink_flow:noPath}]).state,'no_local_path_observed');
  const partial=summarizeSourceFlows([{source_sink_flow:noPath},{}]);
  assert.equal(partial.state,'partial');
  assert.equal(partial.notRecordedCount,1);
});

test('source-flow projection keeps unavailable and malformed scripts visible as incomplete',()=>{
  const unavailable={schema:'bba-browser-source-flow-v2',status:'unavailable',
    reason:'analysis_worker_native_failure',omitted_path_count:0,paths:[]};
  const bad=v2Flow({paths:[{...v2Flow().paths[0],control_flow:'safe'}]});
  const projection=summarizeSourceFlows([{source_sink_flow:unavailable},{source_sink_flow:bad}]);
  assert.equal(projection.state,'partial');
  assert.equal(projection.unavailableCount,1);
  assert.equal(projection.invalidCount,1);
  assert.equal(projection.paths.length,0);
  const prototypeKey=summarizeSourceFlows([{source_sink_flow:v2Flow({schema:'constructor'})}]);
  assert.equal(prototypeKey.state,'partial');
  assert.equal(prototypeKey.invalidCount,1);
});

test('source-flow projection distinguishes collector omissions from UI truncation',()=>{
  const many=Array.from({length:3},(_,index)=>({
    ...v2Flow({paths:[{...v2Flow().paths[0],source_line:index+1}]}),
    omitted_path_count:index===0?2:0,
  }));
  const projection=summarizeSourceFlows(many.map(source_sink_flow=>({source_sink_flow})),1);
  assert.equal(projection.state,'candidate_paths_observed');
  assert.equal(projection.candidatePathCount,3);
  assert.equal(projection.collectorOmittedCount,2);
  assert.equal(projection.displayOmittedCount,2);
  assert.equal(projection.paths.length,1);
});

test('source-flow projection never promotes an empty browser capture to a clean result',()=>{
  assert.equal(summarizeSourceFlows([]).state,'no_scripts');
  assert.equal(summarizeSourceFlows(null).state,'not_recorded');
});
