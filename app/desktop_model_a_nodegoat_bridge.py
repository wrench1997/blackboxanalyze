"""GET-only stdio bridge into the disposable network-none NodeGoat target."""
from __future__ import annotations

import json
import subprocess
import threading
from typing import Any
from urllib.parse import unquote, urlsplit


_DENIED_SEGMENTS = {"logout", "delete", "remove", "reset", "clear", "destroy", "submit",
    "save", "update", "create", "upload", "download", "checkout", "transfer"}


def safe_target_path(path: str) -> str | None:
    if not isinstance(path, str) or not path or len(path) > 2048 or not path.startswith("/") or path.startswith("//"):
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return None
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or parsed.path != path:
        return None
    decoded = unquote(parsed.path)
    if decoded.startswith("//") or "\\" in decoded or "://" in decoded:
        return None
    if any(segment in {".", ".."} or segment.casefold() in _DENIED_SEGMENTS for segment in decoded.split("/")):
        return None
    return parsed.path


NODE_BRIDGE = r'''const http=require('http');const readline=require('readline');
const rl=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
function safe(p){try{if(typeof p!=='string'||!p.startsWith('/')||p.startsWith('//')||p.length>2048||/[\x00-\x1f\x7f]/.test(p))return false;const u=new URL(p,'http://127.0.0.1');const d=decodeURIComponent(u.pathname);if(u.pathname!==p||u.search||u.hash||d.startsWith('//')||d.includes('\\')||d.includes('://'))return false;return !d.split('/').some(x=>['.','..','logout','delete','remove','reset','clear','destroy','submit','save','update','create','upload','download','checkout','transfer'].includes(x.toLowerCase()));}catch{return false;}}
rl.on('line',line=>{let x;try{x=JSON.parse(line);if(!x||Object.keys(x).sort().join(',')!=='host,method,path'||x.method!=='GET'||typeof x.host!=='string'||!/^127\.0\.0\.1:[0-9]{1,5}$/.test(x.host)||!safe(x.path))throw Error();const req=http.request({hostname:'127.0.0.1',port:4000,path:x.path,method:'GET',headers:{Host:x.host,Accept:'text/html,application/xhtml+xml,application/javascript,text/css,*/*','User-Agent':'BBA-local-training-observer/1'}},res=>{const keep=new Set(['content-type','location','cache-control','etag','last-modified','content-length']);const headers={};for(const [k,v] of Object.entries(res.headers))if(keep.has(k.toLowerCase())&&typeof v==='string')headers[k.toLowerCase()]=v;const chunks=[];let size=0,tooLarge=false;res.on('data',b=>{size+=b.length;if(size>2097152){tooLarge=true;chunks.length=0;}else if(!tooLarge)chunks.push(b);});res.on('end',()=>{const body=tooLarge?Buffer.alloc(0):Buffer.concat(chunks);process.stdout.write(JSON.stringify({status:tooLarge?413:res.statusCode,headers,body:body.toString('base64')})+'\n');});});req.setTimeout(8000,()=>req.destroy());req.on('error',()=>process.stdout.write(JSON.stringify({error:'request_failed'})+'\n'));req.end();}catch{process.stdout.write(JSON.stringify({error:'request_rejected'})+'\n');}});
'''


class NodeGoatStdioBridge:
    """Use Node's built-in HTTP client within the network-none container."""

    def __init__(self, container: str, relay_host: str) -> None:
        if not container.startswith("bba-model-a-train-nodegoat-"):
            raise ValueError("nodegoat_container_identity_invalid")
        port_text = relay_host.rsplit(":", 1)[-1] if isinstance(relay_host, str) else ""
        if (not isinstance(relay_host, str) or not relay_host.startswith("127.0.0.1:")
                or not port_text.isdigit() or not 1 <= int(port_text) <= 65535):
            raise ValueError("nodegoat_relay_host_invalid")
        self._lock = threading.Lock()
        self.relay_host = relay_host
        self.process = subprocess.Popen(
            ["docker", "exec", "-i", container, "node", "-e", NODE_BRIDGE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )

    def request(self, path: str) -> dict[str, Any]:
        if safe_target_path(path) is None:
            raise ValueError("unsafe_target_path")
        if self.process.stdin is None or self.process.stdout is None or self.process.poll() is not None:
            raise RuntimeError("target_bridge_unavailable")
        with self._lock:
            request = {"method": "GET", "path": path, "host": self.relay_host}
            self.process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("target_bridge_no_response")
        value = json.loads(line)
        if value.get("error"):
            raise RuntimeError("target_bridge_request_rejected")
        import base64
        body = base64.b64decode(str(value.get("body", "")), validate=True)
        if len(body) > 2 * 1024 * 1024:
            raise RuntimeError("target_response_capacity_exceeded")
        return {"status": int(value["status"]), "headers": dict(value.get("headers") or {}), "body": body}

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                if self.process.stdin:
                    self.process.stdin.close()
                self.process.terminate()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)

