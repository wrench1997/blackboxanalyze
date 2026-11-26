"""Explicit immutable candidate identities, not a deployment/promotion switch."""
PROFILE='axis_grammar_pilot_v1'
PINS={
 'A':('bba-A-axis-grammar-v1','research/website_hybrid_a_grammar_coordinates_v1/candidate.pt','cabe2ab2b286bedd140fd428745766ca2bb0c9d0c047e16db966249d50521444'),
 'B':('bba-B-class-initializer-pilot-v1','research/website_hybrid_b_pilot_v1/candidate.pt','f3091a7e05786937dbda7cc3878567f94fb3252d359cef38a17637d8edeb639a')}
CODE_FILES=('app/audit_candidate_model_worker.py','app/audit_candidate_registry.py','app/audit_axis_composed_model.py',
 'app/audit_axis_readout.py','app/audit_candidate_compatibility.py','app/audit_web_observation.py','app/pg331_web_tokenizer.py','app/audit_policy_supervision.py','scripts/run_pg375_composed_rule_ir_candidate.py','app/pg295_causal_moe.py','app/logic_pair_model.py','app/anonymous_logic_projection.py','app/abstract_logic_input.py')

UNCERTAINTY_PROFILE='axis_uncertainty_pilot_v1'
PROFILES={PROFILE:PINS,UNCERTAINTY_PROFILE:{
 'A':('bba-A-axis-uncertainty-v1','research/website_hybrid_a_uncertainty_coordinates_v1/candidate.pt','5b58aa844e14e18864fdf8a7bc85d0f47a5cf68911bdce8447dea4e9a75164a0'),
 'B':PINS['B']}}

COLLECTOR_PROFILE='axis_collector_pilot_v1'
PROFILES[COLLECTOR_PROFILE]={
 'A':('bba-A-collector-coordinates-v1','research/website_hybrid_plan_execution_v1/collector_coordinates_v1/candidate.pt','343447493065ac65bfad17f72e85fa266e1cace4e164f25691cb2f58b8320c8d'),
 'B':PINS['B']}
SCHEMAS={PROFILE:'bba-A-grammar-coordinates-v1',UNCERTAINTY_PROFILE:'bba-A-uncertainty-coordinates-v1',
         COLLECTOR_PROFILE:'bba-A-collector-coordinates-v1'}

COLLECTOR_V2_PROFILE='axis_collector_pilot_v2'
PROFILES[COLLECTOR_V2_PROFILE]={
 'A':('bba-A-collector-coordinates-v2','research/website_hybrid_plan_execution_v1/collector_coordinates_v2/candidate.pt','c3b444587fa2175bcdcb4dec78a228453e030a849f7e55d9ee178385c305af1c'),
 'B':PINS['B']}
SCHEMAS[COLLECTOR_V2_PROFILE]='bba-A-collector-coordinates-v2'
