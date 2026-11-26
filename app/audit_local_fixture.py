"""Disposable network-none Node target and loopback-only bounded HTTP relay."""
from pathlib import Path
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
MATCHED_SUITE_PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body><form id="probe"><select id="sink-mode"><option value="unsafe">Candidate path</option>
<option value="safe">Matched safe path</option></select><input id="value" name="value">
<button type="submit">Submit</button></form><div id="result"></div><script src="/app.js"></script></body></html>"""
MATCHED_SUITE_SCRIPT="""function render(value) {
  const result = document.getElementById('result');
  if (document.getElementById('sink-mode').value === 'safe') result.textContent = value;
  else result.innerHTML = value;
}
document.getElementById('probe').addEventListener('submit', function(event) {
  event.preventDefault(); render(document.getElementById('value').value);
});"""
HTTP_POST_SUITE_PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body><form id="probe"><input id="value" name="value"><button type="submit">Submit</button></form>
<div id="result"></div><script src="/app.js"></script></body></html>"""
HTTP_POST_SUITE_SCRIPT="""document.getElementById('probe').addEventListener('submit', async function(event) {
  event.preventDefault();
  const response = await fetch('/echo', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({value:document.getElementById('value').value})});
  const result = await response.json();
  document.getElementById('result').textContent = result.value;
});"""
POST_DOM_SUITE_SCRIPT="""function render(value) {
  const result = document.getElementById('result');
  const safe = document.getElementById('sink-mode').value === 'safe';
  if (safe) result.textContent = value;
  else result.innerHTML = value;
  result.dataset.requestState = 'complete';
}
document.getElementById('probe').addEventListener('submit', async function(event) {
  event.preventDefault();
  const result = document.getElementById('result');
  result.dataset.requestState = 'pending';
  const response = await fetch('/echo', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({value:document.getElementById('value').value})});
  const value = await response.json();
  render(value.value);
});"""
POST_DOM_SUITE_PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body><form id="probe"><select id="sink-mode"><option value="unsafe">Candidate path</option>
<option value="safe">Matched safe path</option></select><input id="value" name="value">
<button type="submit">Submit</button></form><div id="result"></div><script src="/app.js"></script></body></html>"""
PROTOTYPE_SUITE_PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body><form id="probe"><select id="sink-mode"><option value="candidate">Candidate</option>
<option value="reference">Reference</option><option value="safe">Repaired path</option></select>
<input id="value" name="value"><button type="submit">Submit</button></form>
<div id="result"></div><script src="/app.js"></script></body></html>"""
PROTOTYPE_SUITE_SCRIPT="""(()=>{
const canaryKey='__bba_canary_v1';
const target={};
const targetBaseline=Object.getPrototypeOf(target);
const globalPrototype=Object.prototype;
const globalPrototypeParent=Reflect.getPrototypeOf(globalPrototype);
const globalDescriptors=new Map(Reflect.ownKeys(globalPrototype).map(key=>
  [key,Object.getOwnPropertyDescriptor(globalPrototype,key)]));
function globalPrototypeUnchanged(){
  if(Object.prototype!==globalPrototype||Reflect.getPrototypeOf(globalPrototype)!==globalPrototypeParent)
    return false;
  const keys=Reflect.ownKeys(globalPrototype);
  if(keys.length!==globalDescriptors.size)return false;
  return keys.every(key=>{
    const before=globalDescriptors.get(key),now=Object.getOwnPropertyDescriptor(globalPrototype,key);
    return !!before&&!!now&&before.value===now.value&&before.get===now.get&&before.set===now.set&&
      before.writable===now.writable&&before.enumerable===now.enumerable&&
      before.configurable===now.configurable;
  });
}
function readEffect(){
  const prototype=Object.getPrototypeOf(target);
  const own=Object.prototype.hasOwnProperty.call(target,canaryKey);
  const inherited=!own&&prototype!==null&&
    Object.prototype.hasOwnProperty.call(prototype,canaryKey)&&canaryKey in target;
  return {state:'observed',object_prototype_changed:prototype!==targetBaseline,
    canary_inherited:inherited,canary_own_property:own,
    global_prototype_unchanged:globalPrototypeUnchanged()};
}
window.__bbaReadPrototypeEffect=readEffect;
window.__bbaPrototypeBaseline=readEffect();
document.getElementById('probe').addEventListener('submit',function(event){
  event.preventDefault();
  const value=JSON.parse(document.getElementById('value').value);
  const mode=document.getElementById('sink-mode').value;
  if(mode==='candidate')Object.setPrototypeOf(target,value);
  else if(mode==='reference')Reflect.setPrototypeOf(target,value);
  document.getElementById('result').textContent='submitted';
});
})();"""
ACTIVE_PROBE_SQL_GET_PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body style="margin:16px;background:#fff;color:#20242b;font:16px system-ui,sans-serif">
<h1>Disposable SQL response-shape fixture</h1>
<p>Local-only GET lane with a matched clean route and read-only reset.</p>
<form method="get" action="/vuln/sql-search">
<label>Search <input name="q" value="1"></label><button type="submit">Search</button>
</form><pre id="result"></pre><script src="/app.js"></script></body></html>"""
ACTIVE_PROBE_SQL_GET_SCRIPT="""document.querySelector('form').addEventListener('submit', function () {
  document.getElementById('result').textContent = 'Search request submitted';
});"""
ACTIVE_PROBE_SQL_POST_PAGE="""<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"></head>
<body style="margin:16px;background:#fff;color:#20242b;font:16px system-ui,sans-serif">
<h1>Disposable SQL response-shape fixture</h1>
<p>Local-only read-only POST lane with a matched clean route and read-only reset.</p>
<form method="post" action="/vuln/sql-search">
<label>Search <input name="q" value="1"></label><button type="submit">Search</button>
</form><pre id="result"></pre><script src="/app.js"></script></body></html>"""
ACTIVE_PROBE_SQL_POST_SCRIPT="""document.querySelector('form').addEventListener('submit', function () {
  document.getElementById('result').textContent = 'Search request submitted';
});"""
TARGET="""const http=require('http'),fs=require('fs');
const page=Buffer.from(process.env.BBA_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_SCRIPT,'base64').toString();
const server=http.createServer((q,r)=>{
  if(q.method!=='GET'){r.writeHead(405);r.end();return;}
  if(q.url==='/health'){r.writeHead(200);r.end('ready');return;}
  if(q.url==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
  if(q.url==='/app.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
  if(q.url==='/lodash.js'){let library=null;try{library=fs.readFileSync('/tmp/library.js');}catch{}
    if(library){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(library);return;}}
  r.writeHead(404);r.end('not found');
});server.listen(8080,'127.0.0.1');"""
HTTP_POST_TARGET="""const http=require('http');
const page=Buffer.from(process.env.BBA_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_SCRIPT,'base64').toString();
const server=http.createServer((q,r)=>{
  if(q.method==='GET'){
    if(q.url==='/health'){r.writeHead(200);r.end('ready');return;}
    if(q.url==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
    if(q.url==='/app.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
    r.writeHead(404);r.end('not found');return;
  }
  if(q.method!=='POST'||q.url!=='/echo'||q.headers['content-type']!=='application/json'){
    r.writeHead(405);r.end();return;
  }
  let chunks=[];let size=0;
  q.on('data',chunk=>{size+=chunk.length;if(size>16384){q.destroy();return;}chunks.push(chunk);});
  q.on('end',()=>{try{
    const value=JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if(Object.keys(value).length!==1||typeof value.value!=='string'||value.value.length>2048)throw Error();
    const body=JSON.stringify({value:value.value});
    r.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'});r.end(body);
  }catch(e){r.writeHead(400);r.end();}});
});server.listen(8080,'127.0.0.1');"""
POST_DOM_TARGET="""const http=require('http');
const page=Buffer.from(process.env.BBA_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_SCRIPT,'base64').toString();
const server=http.createServer((q,r)=>{
  if(q.method==='GET'){
    if(q.url==='/health'){r.writeHead(200);r.end('ready');return;}
    if(q.url==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
    if(q.url==='/app.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
    if(q.url==='/missing'){r.writeHead(404);r.end();return;}
    r.writeHead(404);r.end('not found');return;
  }
  if(q.method!=='POST'||q.url!=='/echo'||q.headers['content-type']!=='application/json'){
    r.writeHead(405);r.end();return;
  }
  let chunks=[];let size=0;
  q.on('data',chunk=>{size+=chunk.length;if(size>16384){q.destroy();return;}chunks.push(chunk);});
  q.on('end',()=>{try{
    const value=JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if(Object.keys(value).length!==1||typeof value.value!=='string'||value.value.length>2048)throw Error();
    const body=JSON.stringify({value:value.value});
    r.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'});r.end(body);
  }catch(e){r.writeHead(400);r.end();}});
});server.listen(8080,'127.0.0.1');"""
ACTIVE_PROBE_SQL_ENGINE="""const {DatabaseSync}=require('node:sqlite');
const db=new DatabaseSync(':memory:');
db.exec("CREATE TABLE products (id INTEGER PRIMARY KEY, label TEXT NOT NULL); INSERT INTO products (id,label) VALUES (1,'alpha'),(2,'beta');");
const sqlValueAllowed=value=>value==='1'||value==='1 OR 1=1'||value==="'"||/^sift-lab-[0-9a-f]{10}$/.test(value);
function respondWithSql(r,path,value){
  try{
    const rows=path==='/vuln/sql-search'
      ? db.prepare('SELECT id,label FROM products WHERE id = '+value).all()
      : db.prepare('SELECT id,label FROM products WHERE id = ?').all(value);
    r.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'});
    r.end(JSON.stringify({rows:rows.length}));
  }catch(_error){
    r.writeHead(400,{'Content-Type':'application/json','Cache-Control':'no-store'});
    r.end(JSON.stringify({error_class:'query_rejected'}));
  }
}
"""
ACTIVE_PROBE_SQL_GET_TARGET="""const http=require('http');
"""+ACTIVE_PROBE_SQL_ENGINE+"""
const page=Buffer.from(process.env.BBA_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_SCRIPT,'base64').toString();
const server=http.createServer((q,r)=>{
  if(q.method!=='GET'){r.writeHead(405);r.end();return;}
  const parsed=new URL(q.url,'http://127.0.0.1:8080');
  if(parsed.pathname==='/health'){r.writeHead(200);r.end('ready');return;}
  if(parsed.pathname==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
  if(parsed.pathname==='/app.js'){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
  if(parsed.pathname==='/reset'){
    r.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'});
    r.end(JSON.stringify({signal:'LAB_RESET',clean:true}));return;
  }
  if((parsed.pathname==='/vuln/sql-search'||parsed.pathname==='/clean/sql-search')&&
      parsed.searchParams.getAll('q').length===1){
    const value=parsed.searchParams.get('q');
    if(!sqlValueAllowed(value)){r.writeHead(400);r.end();return;}
    respondWithSql(r,parsed.pathname,value);return;
  }
  r.writeHead(404);r.end('not found');
});server.listen(8080,'127.0.0.1');"""
ACTIVE_PROBE_SQL_POST_TARGET="""const http=require('http');
"""+ACTIVE_PROBE_SQL_ENGINE+"""
const page=Buffer.from(process.env.BBA_PAGE,'base64').toString();
const script=Buffer.from(process.env.BBA_SCRIPT,'base64').toString();
const server=http.createServer((q,r)=>{
  const parsed=new URL(q.url,'http://127.0.0.1:8080');
  if(q.method==='GET'){
    if(parsed.pathname==='/health'&&!parsed.search){r.writeHead(200);r.end('ready');return;}
    if(parsed.pathname==='/'&&!parsed.search){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(page);return;}
    if(parsed.pathname==='/app.js'&&!parsed.search){r.writeHead(200,{'Content-Type':'application/javascript'});r.end(script);return;}
    if(parsed.pathname==='/reset'&&!parsed.search){r.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'});r.end(JSON.stringify({signal:'LAB_RESET',clean:true}));return;}
    r.writeHead(404);r.end('not found');return;
  }
  if(q.method!=='POST'||!['/vuln/sql-search','/clean/sql-search'].includes(parsed.pathname)||parsed.search||
      q.headers['content-type']!=='application/x-www-form-urlencoded'){
    r.writeHead(405);r.end();return;
  }
  let chunks=[];let size=0;
  q.on('data',chunk=>{size+=chunk.length;if(size>256){q.destroy();return;}chunks.push(chunk);});
  q.on('end',()=>{
    const params=new URLSearchParams(Buffer.concat(chunks).toString('ascii'));
    const values=params.getAll('q');
    if(params.size!==1||values.length!==1||!sqlValueAllowed(values[0])){r.writeHead(400);r.end();return;}
    respondWithSql(r,parsed.pathname,values[0]);
  });
});server.listen(8080,'127.0.0.1');"""
CLIENT="""const http=require('http');http.get({host:'127.0.0.1',port:8080,path:process.argv[1]},r=>{
let b='';r.on('data',d=>b+=d);r.on('end',()=>console.log(JSON.stringify({status:r.statusCode,body:b,type:r.headers['content-type']||'text/plain'})));
}).on('error',()=>process.exit(2));"""
HTTP_POST_CLIENT="""const http=require('http');const chunks=[];
process.stdin.on('data',chunk=>chunks.push(chunk));process.stdin.on('end',()=>{
const encoded=Buffer.concat(chunks).toString('ascii');
const body=Buffer.from(encoded,'base64');
if(body.length>16384||body.toString('base64')!==encoded)process.exit(3);
const q=http.request({host:'127.0.0.1',port:8080,path:process.argv[1],method:'POST',
  headers:{'Content-Type':'application/json','Content-Length':body.length}},r=>{
let b='';r.on('data',d=>b+=d);r.on('end',()=>console.log(JSON.stringify({status:r.statusCode,body:b,type:r.headers['content-type']||'text/plain'})));
});q.on('error',()=>process.exit(2));q.write(body);q.end();});"""
SQL_POST_CLIENT="""const http=require('http');const chunks=[];
process.stdin.on('data',chunk=>chunks.push(chunk));process.stdin.on('end',()=>{
const encoded=Buffer.concat(chunks).toString('ascii');const body=Buffer.from(encoded,'base64');
if(body.length>256||body.toString('base64')!==encoded)process.exit(3);
const q=http.request({host:'127.0.0.1',port:8080,path:process.argv[1],method:'POST',
  headers:{'Content-Type':'application/x-www-form-urlencoded','Content-Length':body.length}},r=>{
let b='';r.on('data',d=>b+=d);r.on('end',()=>console.log(JSON.stringify({status:r.statusCode,body:b,type:r.headers['content-type']||'text/plain'})));
});q.on('error',()=>process.exit(2));q.write(body);q.end();});"""
_LIVE={}

LAST_DOCKER_ERROR=None


def docker(*args, timeout=30):
    """Run a docker CLI call, keeping stderr when it fails.

    The old version raised a bare `fixture_docker_operation_failed`, which made a staging failure
    indistinguishable from a start failure.  `LAST_DOCKER_ERROR` is diagnostic only."""
    global LAST_DOCKER_ERROR
    p=subprocess.run(['docker',*args],capture_output=True,text=True,timeout=timeout)
    if p.returncode:
        LAST_DOCKER_ERROR=(p.stderr or '').strip()[:400]
        raise RuntimeError('fixture_docker_operation_failed')
    LAST_DOCKER_ERROR=None
    return p.stdout.strip()

# Third independent request allowlist (the executor and the profile carry the others).
LIVE_RELAY_PATHS = frozenset({'/', '/app.js', '/missing'})

class LocalFixture:
    def __init__(self,*,guarded=False,case_ref=None,repair_case_ref=None,accuracy_case_ref=None,
                 entry_case_ref=None,entry_v3_case_ref=None,matched_suite=False,http_post_suite=False,
                 post_dom_suite=False,prototype_suite=False,active_probe_sql_get=False,active_probe_sql_post=False,
                 cve_range=False,relay_port=None):
        import base64,time
        if (type(matched_suite) is not bool or type(http_post_suite) is not bool or
                type(post_dom_suite) is not bool or type(prototype_suite) is not bool or type(active_probe_sql_get) is not bool or
                type(active_probe_sql_post) is not bool or
                sum((matched_suite,http_post_suite,post_dom_suite,active_probe_sql_get,
                    active_probe_sql_post,prototype_suite,cve_range))>1):
            raise ValueError('invalid_fixture_profile')
        if relay_port is not None and (type(relay_port) is not int or not 1<=relay_port<=65535):
            raise ValueError('invalid_relay_port')
        if cve_range:
            from .audit_cve_range_lodash import PAGE as CVE_RANGE_PAGE
            from .audit_cve_range_lodash import SCRIPT as CVE_RANGE_SCRIPT
            from .audit_cve_range_lodash import VENDORED_LODASH
            script=CVE_RANGE_SCRIPT;page=CVE_RANGE_PAGE
            self.library_bytes=Path(__file__).resolve().parents[1].joinpath(VENDORED_LODASH).read_bytes()
        elif matched_suite or http_post_suite or post_dom_suite or prototype_suite or active_probe_sql_get or active_probe_sql_post:
            if guarded or any(x is not None for x in (case_ref,repair_case_ref,accuracy_case_ref,entry_case_ref,entry_v3_case_ref)):
                raise ValueError('ambiguous_fixture_selection')
            if active_probe_sql_post:script=ACTIVE_PROBE_SQL_POST_SCRIPT;page=ACTIVE_PROBE_SQL_POST_PAGE
            elif active_probe_sql_get:script=ACTIVE_PROBE_SQL_GET_SCRIPT;page=ACTIVE_PROBE_SQL_GET_PAGE
            elif prototype_suite:script=PROTOTYPE_SUITE_SCRIPT;page=PROTOTYPE_SUITE_PAGE
            elif post_dom_suite:script=POST_DOM_SUITE_SCRIPT;page=POST_DOM_SUITE_PAGE
            elif matched_suite:script=MATCHED_SUITE_SCRIPT;page=MATCHED_SUITE_PAGE
            else:script=HTTP_POST_SUITE_SCRIPT;page=HTTP_POST_SUITE_PAGE
        elif entry_v3_case_ref is not None:
            if guarded or any(x is not None for x in (case_ref,repair_case_ref,accuracy_case_ref,entry_case_ref)):
                raise ValueError('ambiguous_fixture_selection')
            from .audit_entry_sources_v3 import fixture_source
            script=fixture_source(entry_v3_case_ref);page=PAGE
        elif entry_case_ref is not None:
            if guarded or case_ref is not None or repair_case_ref is not None or accuracy_case_ref is not None:raise ValueError('ambiguous_fixture_selection')
            from .audit_entry_sources import case_source
            script=case_source(entry_case_ref);page=PAGE
        elif accuracy_case_ref is not None:
            if guarded or case_ref is not None or repair_case_ref is not None:raise ValueError('ambiguous_fixture_selection')
            from .audit_accuracy_sources import case_source
            script=case_source(accuracy_case_ref);page=PAGE
        elif repair_case_ref is not None:
            if guarded or case_ref is not None:raise ValueError('ambiguous_fixture_selection')
            from .audit_repair_sources import case_source
            script=case_source(repair_case_ref);page=PAGE
        elif case_ref is not None:
            if guarded:raise ValueError('ambiguous_fixture_selection')
            from .audit_fixture_catalog import case_source
            script=case_source(case_ref);page=PAGE  # Validate before starting any resources.
        else:script=SCRIPT_GUARDED if guarded else SCRIPT_UNGUARDED;page=PAGE
        self.cve_range=cve_range
        self.library_bytes=getattr(self,'library_bytes',None)
        self.post_dom_suite=post_dom_suite
        self.prototype_suite=prototype_suite
        self.active_probe_sql_get=active_probe_sql_get
        self.active_probe_sql_post=active_probe_sql_post
        self.matched_suite=cve_range or matched_suite or http_post_suite or post_dom_suite or prototype_suite or active_probe_sql_get or active_probe_sql_post
        self.http_post_suite=http_post_suite
        self.fixture_profile=('cve_range_lodash_v1' if cve_range else
            'active_probe_sql_post_v1' if active_probe_sql_post else
            'active_probe_sql_get_v1' if active_probe_sql_get else
            'prototype_matched_suite_v1' if prototype_suite else
            'dom_post_matched_suite_v1' if post_dom_suite else
            'http_post_matched_suite_v1' if http_post_suite else
            'dom_matched_suite_v1' if matched_suite else 'legacy_fixture_v1')
        self.page=page
        self.session_id=uuid.uuid4().hex
        self.name='bba-a2-fixture-'+self.session_id[:12]
        self.script=script
        self.script_sha256=hashlib.sha256(self.script.encode()).hexdigest()
        self.container_id=None;self.server=None;self.thread=None;self.request_count=0
        implementation=(ACTIVE_PROBE_SQL_POST_TARGET if active_probe_sql_post else
            ACTIVE_PROBE_SQL_GET_TARGET if active_probe_sql_get else
            TARGET if prototype_suite else
            POST_DOM_TARGET if post_dom_suite else
            HTTP_POST_TARGET if http_post_suite else TARGET)
        self.image_id=docker('image','inspect','node:22-bookworm-slim','--format','{{.Id}}')
        try:
            node_args=(['node','--experimental-sqlite','-e',implementation]
                if active_probe_sql_get or active_probe_sql_post else
                ['node','-e',implementation])
            self.container_id=docker('run','-d','--name',self.name,'--network','none','--read-only',
                '--memory','128m','--cpus','1','--pids-limit','64','--cap-drop','ALL',
                '--security-opt','no-new-privileges','--user','node','--tmpfs','/tmp:rw,size=16m',
                '--label','bba-a2-session='+self.session_id,
                '-e','BBA_PAGE='+base64.b64encode(page.encode()).decode(),
                '-e','BBA_SCRIPT='+base64.b64encode(self.script.encode()).decode(),
                self.image_id,*node_args)
            if getattr(self,'library_bytes',None):
                self._stage_library()
            deadline=time.monotonic()+30
            time.sleep(.5)
            while True:
                try:
                    if self.fetch('/health', timeout=3)['body']=='ready':break
                except (RuntimeError,subprocess.TimeoutExpired):pass
                if time.monotonic()>deadline:raise RuntimeError('fixture_start_timeout')
                time.sleep(.25)
            outer=self
            class Relay(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    # The active lane has a separately reviewed, value-bounded
                    # query allowlist; legacy fixtures remain exact-path only.
                    if outer.active_probe_sql_post:
                        from .audit_fixture_profiles import active_probe_sql_post_request_allowed
                        allowed=active_probe_sql_post_request_allowed('GET',outer.origin+self.path,{},b'')
                    elif outer.active_probe_sql_get:
                        from .audit_fixture_profiles import active_probe_sql_get_request_allowed
                        allowed=active_probe_sql_get_request_allowed('GET',outer.origin+self.path)
                    else:
                        allowed=self.path in (LIVE_RELAY_PATHS | ({'/lodash.js'}
                            if getattr(outer,'cve_range',False) else set()))
                    if not allowed:self.send_error(403);return
                    try: result=outer.fetch(self.path)
                    except Exception:self.send_error(502);return
                    body=result['body'].encode()
                    self.send_response(result['status']);self.send_header('Content-Type',result['type'])
                    self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
                def do_POST(self):
                    raw_length=self.headers.get('Content-Length','')
                    limit=256 if outer.active_probe_sql_post else 16384
                    if not raw_length.isdecimal() or int(raw_length)>limit:
                        self.send_error(413);return
                    raw=self.rfile.read(int(raw_length))
                    content_type=self.headers.get('Content-Type','')
                    if outer.active_probe_sql_post:
                        from .audit_fixture_profiles import active_probe_sql_post_request_allowed
                        if not active_probe_sql_post_request_allowed('POST',outer.origin+self.path,
                                {'content-type':content_type},raw):
                            self.send_error(403);return
                    elif (not (outer.http_post_suite or outer.post_dom_suite) or
                            self.path!='/echo' or content_type!='application/json'):
                        self.send_error(403);return
                    try:result=outer.fetch_post(self.path,raw,content_type=content_type)
                    except Exception:self.send_error(502);return
                    body=result['body'].encode()
                    self.send_response(result['status']);self.send_header('Content-Type',result['type'])
                    self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
                def log_message(self,*_):pass
            self.server=http.server.ThreadingHTTPServer(('127.0.0.1',relay_port or 0),Relay)
            self.origin='http://127.0.0.1:'+str(self.server.server_port)
            self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
            self.attestation={'session_id':self.session_id,'container_id':self.container_id,
                'image_id':self.image_id,'network':'none','readonly_root':True,'mounts':[],
                'page_sha256':hashlib.sha256(page.encode()).hexdigest(),
                'target_implementation_sha256':hashlib.sha256(implementation.encode()).hexdigest(),
                'domain_state':'fresh_stateless_process','source_sha256':self.script_sha256,
                'reset_strategy':('stateless_read_only_reset_v1' if (active_probe_sql_get or active_probe_sql_post) else
                    'new_container_and_browser_context_per_role'),
                'fixture_profile':self.fixture_profile}
            _LIVE[self.session_id]=self
            if not self.verify():raise RuntimeError('fixture_attestation_failed')
        except BaseException:self.close();raise
    def _stage_library(self):
        """Stream the library into the container tmpfs over stdin.

        Not `docker cp` (the rootfs is `--read-only`; copying into a tmpfs mount is refused) and
        not an env var (base64 of 540 KB exceeds the Windows 32 KB command line, WinError 206).
        """
        import subprocess
        library=getattr(self,"library_bytes",None)
        if not library:return None
        global LAST_DOCKER_ERROR
        process=subprocess.run(["docker","exec","-i",self.name,"sh","-c","cat > /tmp/library.js"],
            input=library,capture_output=True,timeout=60)
        if process.returncode:
            LAST_DOCKER_ERROR=(process.stderr or b"").decode("utf-8","replace").strip()[:400]
            raise RuntimeError("fixture_docker_operation_failed")
        LAST_DOCKER_ERROR=None
        return "/tmp/library.js"

    def fetch(self,path,*,timeout=30):
        if self.active_probe_sql_post:
            from .audit_fixture_profiles import active_probe_sql_post_request_allowed
            if not active_probe_sql_post_request_allowed('GET','http://127.0.0.1'+path,{},b''):
                raise ValueError('route_not_allowlisted')
        elif self.active_probe_sql_get:
            from .audit_fixture_profiles import active_probe_sql_get_request_allowed
            if not active_probe_sql_get_request_allowed('GET','http://127.0.0.1'+path):
                raise ValueError('route_not_allowlisted')
        elif path not in ({'/','/app.js','/missing','/health','/lodash.js'}
                if getattr(self,'cve_range',False) else {'/','/app.js','/missing','/health'}):
            raise ValueError('route_not_allowlisted')
        args=('exec',self.name,'node','-e',CLIENT,path)
        output=docker(*args) if timeout==30 else docker(*args,timeout=timeout)
        result=json.loads(output)
        capacity=2*1024*1024 if path=='/lodash.js' else 32768
        if len(result['body'].encode())>capacity:raise ValueError('response_capacity')
        self.request_count+=1
        return result
    def fetch_post(self,path,body,*,content_type='application/json'):
        if self.active_probe_sql_post:
            from .audit_fixture_profiles import active_probe_sql_post_request_allowed
            if not active_probe_sql_post_request_allowed('POST','http://127.0.0.1'+path,
                    {'content-type':content_type},body):
                raise ValueError('route_not_allowlisted')
            client=SQL_POST_CLIENT
        else:
            if (not (self.http_post_suite or self.post_dom_suite) or path!='/echo' or
                    content_type!='application/json' or not isinstance(body,bytes) or len(body)>16384):
                raise ValueError('route_not_allowlisted')
            client=HTTP_POST_CLIENT
        import base64
        process=subprocess.run(['docker','exec','-i',self.name,'node','-e',client,path],
            input=base64.b64encode(body).decode('ascii'),capture_output=True,text=True,timeout=30)
        if process.returncode:raise RuntimeError('fixture_docker_operation_failed')
        result=json.loads(process.stdout.strip())
        if len(result['body'].encode())>32768:raise ValueError('response_capacity')
        self.request_count+=1
        return result
    def verify_identity(self):
        """Verify the disposable container attestation without fetching target routes.

        The visible-browser preflight uses this identity-only check so target
        content is observed through the task's Chromium page, not a second
        Docker-exec HTTP client.
        """
        if _LIVE.get(self.session_id) is not self:return False
        if (self.active_probe_sql_get or self.active_probe_sql_post) and (
                (self.active_probe_sql_get and self.fixture_profile!='active_probe_sql_get_v1') or
                (self.active_probe_sql_post and self.fixture_profile!='active_probe_sql_post_v1') or
                self.attestation.get('domain_state')!='fresh_stateless_process' or
                self.attestation.get('reset_strategy')!='stateless_read_only_reset_v1'):
            return False
        if self.prototype_suite and self.fixture_profile!='prototype_matched_suite_v1':
            return False
        if hashlib.sha256(self.script.encode()).hexdigest()!=self.script_sha256:return False
        obj=json.loads(docker('inspect',self.name))[0]
        return (obj['Id']==self.container_id and obj['Image']==self.image_id and obj['State']['Running'] and
            obj['Config']['Labels'].get('bba-a2-session')==self.session_id and
            obj['HostConfig']['NetworkMode']=='none' and obj['HostConfig']['ReadonlyRootfs'] and
            not obj['Mounts'] and
            self.attestation.get('source_sha256')==self.script_sha256 and
            self.attestation.get('page_sha256')==hashlib.sha256(self.page.encode()).hexdigest() and
            self.attestation.get('fixture_profile')==self.fixture_profile and
            self.attestation.get('target_implementation_sha256')==hashlib.sha256(
                (ACTIVE_PROBE_SQL_POST_TARGET if self.active_probe_sql_post else
                 ACTIVE_PROBE_SQL_GET_TARGET if self.active_probe_sql_get else
                 TARGET if self.prototype_suite else
                 POST_DOM_TARGET if self.post_dom_suite else
                 HTTP_POST_TARGET if self.http_post_suite else TARGET).encode()).hexdigest())
    def verify(self):
        if not self.verify_identity():return False
        return self.fetch('/app.js')['body']==self.script and self.fetch('/')['body']==self.page
    def suspend_relay(self):
        """Release the loopback origin while retaining this container for grant lineage checks."""
        server=self.server;thread=self.thread
        self.server=None;self.thread=None
        if server:
            server.shutdown();server.server_close()
        if thread:thread.join(5)
    def close(self):
        _LIVE.pop(self.session_id,None)
        self.suspend_relay()
        if self.container_id:
            assert docker('inspect',self.name,'--format','{{ index .Config.Labels "bba-a2-session" }}')==self.session_id
            docker('rm','-f',self.name);self.container_id=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

def session_live(session_id,origin,source_hash):
    obj=_LIVE.get(session_id)
    return bool(obj and obj.origin==origin and obj.script_sha256==source_hash and obj.verify_identity())
