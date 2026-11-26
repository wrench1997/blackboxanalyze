"""Disposable network-none Node target and loopback-only bounded HTTP relay."""
import hashlib
import http.server
import json
import subprocess
import threading
import uuid

SCRIPT_UNGUARDED="""function render(value) { document.getElementById('result').innerHTML = value; }
document.getElementById('probe').addEventListener('submit', function(event) {
  event.preventDefault(); render(document.getElementById('value').value);
});"""
SCRIPT_GUARDED=SCRIPT_UNGUARDED.replace('.innerHTML = value', '.textContent = value')
PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body><form id="probe"><input id="value" name="value"><button type="submit">Submit</button></form>
<div id="result"></div><script src="/app.js"></script></body></html>"""
TARGET="""const http=require('http');
const page=Buffer.from(process.env.BBA_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_SCRIPT,'base64').toString();
const server=http.createServer((q,r)=>{
  if(q.method!=='GET'){r.writeHead(405);r.end();return;}
  if(q.url==='/health'){r.writeHead(200);r.end('ready');return;}
  if(q.url==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
  if(q.url==='/app.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
  r.writeHead(404);r.end('not found');
});server.listen(8080,'127.0.0.1');"""
CLIENT="""const http=require('http');http.get({host:'127.0.0.1',port:8080,path:process.argv[1]},r=>{
let b='';r.on('data',d=>b+=d);r.on('end',()=>console.log(JSON.stringify({status:r.statusCode,body:b,type:r.headers['content-type']||'text/plain'})));
}).on('error',()=>process.exit(2));"""
from .audit_local_fixture import _LIVE

def docker(*args):
    p=subprocess.run(['docker',*args],capture_output=True,text=True,timeout=30)
    if p.returncode:raise RuntimeError('fixture_docker_operation_failed')
    return p.stdout.strip()

class HeldoutHigherOrderFixture:
    def __init__(self,*,entry_v5_case_ref):
        import base64,time,os
        from pathlib import Path
        from .audit_higher_order_sources_v8 import case_source
        from .audit_runtime_contract import digest
        gate_root=Path(__file__).resolve().parents[1]/'research/website_hybrid_plan_execution_v1/B_entry_repair_v12'
        report=json.loads((gate_root/'training_report.json').read_text());report_pin=report.pop('report_sha256')
        assert digest(report)==report_pin and report['status']=='completed_small_set_diagnostic_only'
        assert report['small_set_gate_passed'] and report['reloaded_train_root_forwards']==84 and report['heldout_rows_seen']==0
        assert hashlib.sha256((gate_root/'candidate.pt').read_bytes()).hexdigest()==report['candidate_sha256']
        control=json.loads((gate_root/'old60_control/training_report.json').read_text());cp=control.pop('report_sha256');assert digest(control)==cp and control['status']=='completed_small_set_diagnostic_only' and control['small_set_gate_passed']
        assert hashlib.sha256((gate_root/'old60_control/candidate.pt').read_bytes()).hexdigest()==control['candidate_sha256']
        if entry_v5_case_ref not in {r['case_ref'] for r in json.loads((gate_root/'new_heldout_protocol.json').read_text())['cases']}:raise ValueError('unknown_higher_order_heldout_case')
        from .audit_runtime_contract import digest
        # Resolve the gated frozen heldout case before touching Docker/network.
        script=case_source(entry_v5_case_ref)
        if os.getenv('BBA_ENTRY_V12_HELDOUT_EVAL')!='1':raise ValueError('explicit_v12_heldout_eval_required')
        root=Path(__file__).resolve().parents[1]
        protocol=json.loads((gate_root/'new_heldout_protocol.json').read_text())
        pin=protocol.pop('protocol_sha256');assert digest(protocol)==pin
        for name,code_pin in protocol['code_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==code_pin
        row=next(r for r in protocol['cases'] if r['case_ref']==entry_v5_case_ref)
        assert row['split']=='test' and row['source_sha256']==hashlib.sha256(script.encode()).hexdigest()
        self.session_id=uuid.uuid4().hex
        self.name='bba-a2-fixture-'+self.session_id[:12]
        self.script=script
        self.script_sha256=hashlib.sha256(self.script.encode()).hexdigest()
        self.container_id=None;self.server=None;self.thread=None;self.request_count=0
        self.image_id=docker('image','inspect','node:22-bookworm-slim','--format','{{.Id}}')
        try:
            self.container_id=docker('run','-d','--name',self.name,'--network','none','--read-only',
                '--memory','128m','--cpus','1','--pids-limit','64','--cap-drop','ALL',
                '--security-opt','no-new-privileges','--user','node','--tmpfs','/tmp:rw,size=16m',
                '--label','bba-a2-session='+self.session_id,
                '-e','BBA_PAGE='+base64.b64encode(PAGE.encode()).decode(),
                '-e','BBA_SCRIPT='+base64.b64encode(self.script.encode()).decode(),
                self.image_id,'node','-e',TARGET)
            deadline=time.monotonic()+15
            while True:
                try:
                    if self.fetch('/health')['body']=='ready':break
                except RuntimeError:pass
                if time.monotonic()>deadline:raise RuntimeError('fixture_start_timeout')
                time.sleep(.2)
            outer=self
            class Relay(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    # No URL query, target-controlled redirects or arbitrary routes.
                    if self.path not in {'/','/app.js','/missing'}:
                        self.send_error(403);return
                    try: result=outer.fetch(self.path)
                    except Exception:self.send_error(502);return
                    body=result['body'].encode()
                    self.send_response(result['status']);self.send_header('Content-Type',result['type'])
                    self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
                def log_message(self,*_):pass
            self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Relay)
            self.origin='http://127.0.0.1:'+str(self.server.server_port)
            self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
            self.attestation={'session_id':self.session_id,'container_id':self.container_id,
                'image_id':self.image_id,'network':'none','readonly_root':True,'mounts':[],
                'page_sha256':hashlib.sha256(PAGE.encode()).hexdigest(),
                'target_implementation_sha256':hashlib.sha256(TARGET.encode()).hexdigest(),
                'domain_state':'fresh_stateless_process','source_sha256':self.script_sha256,
                'reset_strategy':'new_container_and_browser_context_per_role'}
            _LIVE[self.session_id]=self
            if not self.verify():raise RuntimeError('fixture_attestation_failed')
        except BaseException:self.close();raise
    def fetch(self,path):
        if path not in {'/','/app.js','/missing','/health'}:raise ValueError('route_not_allowlisted')
        result=json.loads(docker('exec',self.name,'node','-e',CLIENT,path))
        if len(result['body'].encode())>32768:raise ValueError('response_capacity')
        self.request_count+=1
        return result
    def verify(self):
        if _LIVE.get(self.session_id) is not self:return False
        obj=json.loads(docker('inspect',self.name))[0]
        return (obj['Id']==self.container_id and obj['Image']==self.image_id and obj['State']['Running'] and
            obj['Config']['Labels'].get('bba-a2-session')==self.session_id and
            obj['HostConfig']['NetworkMode']=='none' and obj['HostConfig']['ReadonlyRootfs'] and
            not obj['Mounts'] and self.fetch('/app.js')['body']==self.script and self.fetch('/')['body']==PAGE)
    def close(self):
        _LIVE.pop(self.session_id,None)
        if self.server:self.server.shutdown();self.server.server_close()
        if self.thread:self.thread.join(5)
        if self.container_id:
            assert docker('inspect',self.name,'--format','{{ index .Config.Labels "bba-a2-session" }}')==self.session_id
            docker('rm','-f',self.name);self.container_id=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

def session_live(session_id,origin,source_hash):
    obj=_LIVE.get(session_id)
    return bool(obj and obj.origin==origin and obj.script_sha256==source_hash and obj.verify())
