import pytest
from app.audit_source_target_admission import admit_source_target
from app.audit_source_preflight import issue_source_preflight
from app.audit_source_post_adapter import SourceBoundBrowserAdapter

def test_web_dict_and_impostor_and_subclass_never_admitted():
    from app.audit_property_holdout_fixture import PropertyHeldoutFixture
    class Impostor:
        def verify(self):return True
    class Subclass(PropertyHeldoutFixture):pass
    for target in [{},Impostor(),object.__new__(Subclass)]:
        with pytest.raises(ValueError,match='untrusted_source_target_type'):admit_source_target(target)

def test_unregistered_exact_object_never_becomes_live(monkeypatch):
    from app.audit_property_holdout_fixture import PropertyHeldoutFixture
    target=object.__new__(PropertyHeldoutFixture);target.origin='http://127.0.0.1:18700';target.session_id='test';target.container_id='fake'
    with pytest.raises(ValueError,match='session_unregistered'):admit_source_target(target)

def test_untrusted_pair_context_stops_before_store_or_send(monkeypatch):
    class Target:
        origin='http://127.0.0.1:18700';script_sha256='a'*64
    monkeypatch.setattr('app.audit_source_preflight.admit_source_target',lambda _: {'intended_transport':'http_post_json'})
    task={'id':'test','status':'preflight','target_origin':Target.origin}
    with pytest.raises(ValueError,match='two_model'):issue_source_preflight(task,Target(),[])
    forged=[{'body':{'slot':slot},'signature':'invalid'} for slot in ['A','B']]
    with pytest.raises(ValueError,match='untrusted_model'):issue_source_preflight(task,Target(),forged)

def test_adapter_failed_preflight_never_proposes_or_dispatches(monkeypatch):
    class Store:
        def get(self,_):return {}
        def transition(self,*args,**kwargs):raise AssertionError('must not transition')
        def propose_action(self,*args,**kwargs):raise AssertionError('must not propose')
    class Browser:
        def new_context(self,*args,**kwargs):raise AssertionError('must not open browser')
    def fail(*args,**kwargs):raise ValueError('required_real_capture_pair_plan')
    monkeypatch.setattr('app.audit_source_post_adapter.issue_source_preflight',fail)
    with pytest.raises(ValueError,match='required_real'):SourceBoundBrowserAdapter(Browser()).execute_plan(Store(),'id',None,None,[],object())

def test_adapter_atomic_dispatch_failure_precedes_browser_work(monkeypatch):
    class Target:session_id='session'
    class Store:
        def get(self,_):return {}
        def dispatch_local(self,*args):raise ValueError('already_dispatched')
    class Browser:
        def new_context(self,*args,**kwargs):raise AssertionError('must not redispatch browser')
    monkeypatch.setattr('app.audit_source_post_adapter.admit_source_target',lambda _: {})
    monkeypatch.setattr('app.audit_source_post_adapter.verify_execution_grant',lambda *_:True)
    adapter=SourceBoundBrowserAdapter(Browser());monkeypatch.setattr(adapter,'specification',lambda _: {'fixed':'spec'})
    with pytest.raises(ValueError,match='already_dispatched'):adapter.execute(Store(),'task',{'id':'action','spec':{'fixed':'spec'}},{'body':{'session_id':'session'}},Target())

@pytest.mark.parametrize('axis',['method','surface_context','surface_family','parameter_role','encoding_observed','filter_state','filter_class','surface_syntax_observed','surface_shape_observed','response_shape_observed','history_action','belief_state','step_budget'])
def test_unit_missing_axis_guard_with_real_store_not_real_model_ASK(axis,monkeypatch,tmp_path):
    # Pure contract fixture: no invented receipt is presented as a real forward.
    from sqlalchemy import create_engine
    from app.audit_task_store import AuditTaskStore,metadata
    engine=create_engine('sqlite:///'+str(tmp_path/'tasks.sqlite'));metadata.create_all(engine);store=AuditTaskStore(engine)
    class Target:
        origin='http://127.0.0.1:18700';session_id='session';script_sha256='a'*64;script='unit_source'
    task=store.create(Target.origin);task=store.control(task['id'],'start')
    monkeypatch.setattr('app.audit_source_preflight.admit_source_target',lambda _: {'intended_transport':'http_post_json'})
    monkeypatch.setattr('app.audit_source_preflight.verify_signed',lambda *_:True)
    monkeypatch.setattr('app.audit_source_preflight.verify_baseline',lambda *_:True)
    monkeypatch.setattr('app.audit_source_preflight.build_context',lambda *_:{'missing_axes':[axis]})
    receipts=[{'body':{'slot':slot,'forward_count':1,'source_sha256':Target.script_sha256,'baseline_task_id':task['id'],'baseline_session_id':'session'}} for slot in ['A','B']]
    capture={'receipt':{'body':{'origin':Target.origin,'session_id':'session'}}}
    try:
        with pytest.raises(ValueError,match='execution_observation_missing'):issue_source_preflight(task,Target(),receipts,store=store,capture=capture,plan={})
        assert store.action_list(task['id'])==[]
    finally:engine.dispose()
