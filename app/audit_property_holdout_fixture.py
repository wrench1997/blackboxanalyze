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
http.createServer((q,r)=>{
 if(q.method==='GET'){
  const routes={'/health':['ready','text/plain'],'/':[page,'text/html; charset=utf-8'],'/app.js':[script,'application/javascript']};
  const item=routes[q.url];if(!item){r.writeHead(404);r.end('not found');return;}
  r.writeHead(200,{'Content-Type':item[1]});r.end(item[0]);return;
 }
 if(q.method!=='POST'||q.url!=='/echo'){r.writeHead(405);r.end();return;}
 const type=q.headers['content-type'];let chunks=[];let size=0;
 q.on('data',c=>{size+=c.length;if(size>16384){q.destroy();return;}chunks.push(c);});
 q.on('end',()=>{try{
  const raw=Buffer.concat(chunks).toString('utf8');let value;
  if(type==='application/json'){const obj=JSON.parse(raw);if(Object.keys(obj).length!==1||!Object.hasOwn(obj,'value'))throw Error();value=obj.value;}
  else if(type==='application/x-www-form-urlencoded'){const params=new URLSearchParams(raw);if([...params.keys()].length!==1||!params.has('value'))throw Error();value=params.get('value');}
  else {r.writeHead(415);r.end();return;}
  if(!['string','boolean'].includes(typeof value)||String(value).length>2048)throw Error();
  r.writeHead(200,{'Content-Type':'application/json'});r.end(JSON.stringify({value:String(value)}));
 }catch(e){r.writeHead(400);r.end();}});
}).listen(8080,'127.0.0.1');"""
CLIENT="""const http=require('http');const method=process.argv[1],path=process.argv[2];
const body=Buffer.from(process.argv[3],'base64'),type=process.argv[4];
const q=http.request({host:'127.0.0.1',port:8080,path,method,headers:body.length?{'Content-Type':type,'Content-Length':body.length}:{}},r=>{
let parts=[];r.on('data',c=>parts.push(c));r.on('end',()=>console.log(JSON.stringify({status:r.statusCode,body:Buffer.concat(parts).toString(),type:r.headers['content-type']||'text/plain'})));
});q.on('error',()=>process.exit(2));if(body.length)q.write(body);q.end();"""
from .audit_local_fixture import _LIVE

def docker(*args):
    p=subprocess.run(['docker',*args],capture_output=True,text=True,timeout=30)
    if p.returncode:raise RuntimeError('fixture_docker_operation_failed')
    return p.stdout.strip()

class PropertyHeldoutFixture:
    def __init__(self,*,case_ref):
        import base64,time,os
        from pathlib import Path
        from .audit_property_sources_v14 import case_source,describe
        from .audit_runtime_contract import digest
        # Resolve the closed train-only case before touching Docker/network.
        script=case_source(case_ref);self.intended_transport=describe(case_ref)[2]
        if os.getenv('BBA_PROPERTY_HELDOUT_ORACLE_EVAL')!='1':raise ValueError('explicit_property_heldout_oracle_eval_required')
        root=Path(__file__).resolve().parents[1]
        protocol=json.loads((root/'research/website_hybrid_plan_execution_v1/property_holdout_v14/protocol.json').read_text())
        pin=protocol.pop('protocol_sha256');assert digest(protocol)==pin
        for name,code_pin in protocol['code_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==code_pin
        row=next(r for r in protocol['cases'] if r['case_ref']==case_ref)
        assert row['split']=='test' and row['source_sha256']==hashlib.sha256(script.encode()).hexdigest()
        self.session_id=uuid.uuid4().hex
        self.name='bba-p14-fixture-'+self.session_id[:12]
        self.script=script
        self.script_sha256=hashlib.sha256(self.script.encode()).hexdigest()
        self.container_id=None;self.server=None;self.thread=None;self.request_count=0
        self.image_id='sha256:83f487e0a63425e5b4d146fb5e5be574bcbe1b7b843d3ebafdd95eaf7767a7e5'
        assert docker('image','inspect',self.image_id,'--format','{{.Id}}')==self.image_id
        self.transport_events=[]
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
                def do_POST(self):
                    if self.path!='/echo' or not outer.intended_transport.startswith('http_post'):
                        self.send_error(403);return
                    try:
                        length=int(self.headers.get('Content-Length','0'))
                        content_type=self.headers.get('Content-Type','')
                        if not 0<length<=16384 or content_type not in {'application/json','application/x-www-form-urlencoded'}:
                            self.send_error(413);return
                        result=outer.fetch('/echo',method='POST',body=self.rfile.read(length),content_type=content_type)
                    except Exception:self.send_error(502);return
                    body=result['body'].encode();self.send_response(result['status']);self.send_header('Content-Type',result['type'])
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
                'reset_strategy':'new_container_and_browser_context_per_role',
                'intended_transport':self.intended_transport,'fixture_scope':'synthetic_transport_effect_only_not_product_CVE'}
            _LIVE[self.session_id]=self
            if not self.verify():raise RuntimeError('fixture_attestation_failed')
        except BaseException:self.close();raise
    def fetch(self,path,*,method='GET',body=b'',content_type=''):
        import base64
        if method=='GET':
            if path not in {'/','/app.js','/missing','/health'} or body:raise ValueError('route_not_allowlisted')
        elif method=='POST':
            if path!='/echo' or not self.intended_transport.startswith('http_post') or not 0<len(body)<=16384 or content_type not in {'application/json','application/x-www-form-urlencoded'}:
                raise ValueError('POST_transport_not_allowlisted')
        else:raise ValueError('method_not_allowlisted')
        result=json.loads(docker('exec',self.name,'node','-e',CLIENT,method,path,base64.b64encode(body).decode(),content_type))
        if len(result['body'].encode())>32768:raise ValueError('response_capacity')
        self.request_count+=1
        if method=='POST':self.transport_events.append(dict(method=method,route='/echo',content_type=content_type,request_body_sha256=hashlib.sha256(body).hexdigest(),request_bytes=len(body),response_body_sha256=hashlib.sha256(result['body'].encode()).hexdigest(),response_bytes=len(result['body'].encode()),status=result['status']))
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
