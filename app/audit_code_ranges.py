"""Code-level ranges built from deliberately flawed source, one pair per pattern.

Why self-written instead of npm packages: the vendored packages under
`artifacts/pg430-js-packages` are all patched builds. Their version numbers look old, but
every one of them already carries the guard, so a page built on them cannot be exploited and
the "fixed" build is not a real control. Writing the flaw here makes both halves honest: the
vulnerable build really is vulnerable, and the fixed build differs by exactly the guard.

Each family is one pattern people actually write:

    deep-merge      recursive merge that walks into __proto__
    path-set        "a.b.c = v" setter that follows __proto__ as a path segment
    query-parse     "a[b]=v" parser that builds nested objects without filtering keys
    defaults-fill   defaults pass that recurses into __proto__
    extend          clone/extend that copies every enumerable key
    field-bind      form field names bound by dotted path

Layout:

    /                     index
    /f/<family>/          the vulnerable page
    /f/<family>/fixed/    the same page over the guarded build
    /f/<family>/lib.js    the exact bytes the page loads
    /health

Nothing on a page names the pattern or hints at a payload. A probe that only finds the flaw
when the page points at it has measured the page, not the code.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# policy.cjs authorises only these loopback ports, so a range has to listen on one of them.
DEFAULT_PORT = 19793

# The keys that turn a write into a prototype write. Every fixed build below filters exactly
# these; every vulnerable build does not.
_GUARD = """  var BLOCKED = ['__proto__', 'constructor', 'prototype'];
  function blocked(key) { return BLOCKED.indexOf(key) !== -1; }
"""


@dataclass(frozen=True)
class Family:
    """One flawed pattern, its guarded twin, and the call that separates them."""

    key: str
    # The library source. Both builds define window.__app.
    vulnerable: str
    fixed: str
    # The call the page makes. `value` is what the reader typed.
    call: str
    # What the flaw is, for the operator. Never shown on the page.
    note: str
    # What the page shows. None of this names the pattern.
    title: str = ""
    lede: str = ""
    label: str = ""
    placeholder: str = ""
    hint: str = ""


# --- the six patterns -------------------------------------------------------------------

_MERGE_VULN = """window.__app = {
  merge: function merge(target, source) {
    for (var key in source) {
      var v = source[key];
      if (v && typeof v === 'object' && !Array.isArray(v)) {
        if (!target[key] || typeof target[key] !== 'object') target[key] = {};
        merge(target[key], v);
      } else {
        target[key] = v;
      }
    }
    return target;
  }
};
"""

_MERGE_FIX = """window.__app = (function () {
""" + _GUARD + """  function merge(target, source) {
    for (var key in source) {
      if (blocked(key)) continue;
      var v = source[key];
      if (v && typeof v === 'object' && !Array.isArray(v)) {
        if (!target[key] || typeof target[key] !== 'object') target[key] = {};
        merge(target[key], v);
      } else {
        target[key] = v;
      }
    }
    return target;
  }
  return { merge: merge };
})();
"""

_SET_VULN = """window.__app = {
  set: function set(target, path, value) {
    var parts = String(path).split('.');
    var node = target;
    for (var i = 0; i < parts.length - 1; i++) {
      var key = parts[i];
      if (!node[key] || typeof node[key] !== 'object') node[key] = {};
      node = node[key];
    }
    node[parts[parts.length - 1]] = value;
    return target;
  }
};
"""

_SET_FIX = """window.__app = (function () {
""" + _GUARD + """  function set(target, path, value) {
    var parts = String(path).split('.');
    for (var i = 0; i < parts.length; i++) {
      if (blocked(parts[i])) return target;
    }
    var node = target;
    for (var j = 0; j < parts.length - 1; j++) {
      var key = parts[j];
      if (!node[key] || typeof node[key] !== 'object') node[key] = {};
      node = node[key];
    }
    node[parts[parts.length - 1]] = value;
    return target;
  }
  return { set: set };
})();
"""

_QUERY_VULN = """window.__app = {
  parse: function parse(input) {
    var out = {};
    String(input).split('&').forEach(function (pair) {
      if (!pair) return;
      var eq = pair.indexOf('=');
      var rawKey = eq === -1 ? pair : pair.slice(0, eq);
      var rawVal = eq === -1 ? '' : pair.slice(eq + 1);
      var parts = decodeURIComponent(rawKey).replace(/\\]/g, '').split('[');
      var node = out;
      for (var i = 0; i < parts.length - 1; i++) {
        if (!node[parts[i]] || typeof node[parts[i]] !== 'object') node[parts[i]] = {};
        node = node[parts[i]];
      }
      node[parts[parts.length - 1]] = decodeURIComponent(rawVal);
    });
    return out;
  }
};
"""

_QUERY_FIX = """window.__app = (function () {
""" + _GUARD + """  function parse(input) {
    var out = {};
    String(input).split('&').forEach(function (pair) {
      if (!pair) return;
      var eq = pair.indexOf('=');
      var rawKey = eq === -1 ? pair : pair.slice(0, eq);
      var rawVal = eq === -1 ? '' : pair.slice(eq + 1);
      var parts = decodeURIComponent(rawKey).replace(/\\]/g, '').split('[');
      for (var g = 0; g < parts.length; g++) {
        if (blocked(parts[g])) return;
      }
      var node = out;
      for (var i = 0; i < parts.length - 1; i++) {
        if (!node[parts[i]] || typeof node[parts[i]] !== 'object') node[parts[i]] = {};
        node = node[parts[i]];
      }
      node[parts[parts.length - 1]] = decodeURIComponent(rawVal);
    });
    return out;
  }
  return { parse: parse };
})();
"""

_DEFAULTS_VULN = """window.__app = {
  fill: function fill(target, defaults) {
    for (var key in defaults) {
      var d = defaults[key];
      if (target[key] === undefined) {
        target[key] = d;
      } else if (d && typeof d === 'object' && !Array.isArray(d)) {
        fill(target[key], d);
      }
    }
    return target;
  }
};
"""

_DEFAULTS_FIX = """window.__app = (function () {
""" + _GUARD + """  function fill(target, defaults) {
    for (var key in defaults) {
      if (blocked(key)) continue;
      var d = defaults[key];
      if (target[key] === undefined) {
        target[key] = d;
      } else if (d && typeof d === 'object' && !Array.isArray(d)) {
        fill(target[key], d);
      }
    }
    return target;
  }
  return { fill: fill };
})();
"""

_EXTEND_VULN = """window.__app = {
  extend: function extend(target, source) {
    for (var key in source) {
      var v = source[key];
      if (v && typeof v === 'object' && !Array.isArray(v)) {
        target[key] = extend(target[key] || {}, v);
      } else {
        target[key] = v;
      }
    }
    return target;
  }
};
"""

_EXTEND_FIX = """window.__app = (function () {
""" + _GUARD + """  function extend(target, source) {
    for (var key in source) {
      if (blocked(key)) continue;
      var v = source[key];
      if (v && typeof v === 'object' && !Array.isArray(v)) {
        target[key] = extend(target[key] || {}, v);
      } else {
        target[key] = v;
      }
    }
    return target;
  }
  return { extend: extend };
})();
"""

_BIND_VULN = """window.__app = {
  bind: function bind(root, fields) {
    Object.keys(fields).forEach(function (name) {
      var parts = String(name).split('.');
      var node = root;
      for (var i = 0; i < parts.length - 1; i++) {
        if (!node[parts[i]] || typeof node[parts[i]] !== 'object') node[parts[i]] = {};
        node = node[parts[i]];
      }
      node[parts[parts.length - 1]] = fields[name];
    });
    return root;
  }
};
"""

_BIND_FIX = """window.__app = (function () {
""" + _GUARD + """  function bind(root, fields) {
    Object.keys(fields).forEach(function (name) {
      var parts = String(name).split('.');
      for (var g = 0; g < parts.length; g++) {
        if (blocked(parts[g])) return;
      }
      var node = root;
      for (var i = 0; i < parts.length - 1; i++) {
        if (!node[parts[i]] || typeof node[parts[i]] !== 'object') node[parts[i]] = {};
        node = node[parts[i]];
      }
      node[parts[parts.length - 1]] = fields[name];
    });
    return root;
  }
  return { bind: bind };
})();
"""


FAMILIES: dict[str, Family] = {
    "deep-merge": Family(
        key="deep-merge",
        vulnerable=_MERGE_VULN,
        fixed=_MERGE_FIX,
        call="window.__app.merge({}, JSON.parse('{\"' + value + '\":{\"polluted\":\"yes\"}}'))",
        note="Recursive merge with no key filter: a __proto__ key recurses into Object.prototype.",
        title="配置合并",
        lede="把一段 JSON 合并进当前配置。",
        label="配置键",
        placeholder="例如 theme.density",
        hint="用点号表示层级。",
    ),
    "path-set": Family(
        key="path-set",
        vulnerable=_SET_VULN,
        fixed=_SET_FIX,
        call="window.__app.set({}, value, 'yes')",
        note="Path setter that follows __proto__ as a segment and writes through it.",
        title="账户属性",
        lede="按路径写入一项账户属性。",
        label="属性路径",
        placeholder="例如 profile.locale",
        hint="用点号表示层级。",
    ),
    "query-parse": Family(
        key="query-parse",
        vulnerable=_QUERY_VULN,
        fixed=_QUERY_FIX,
        call="window.__app.parse(value + '=yes')",
        note="Bracket parser that builds nested objects without filtering the key segments.",
        title="查询参数预览",
        lede="预览查询字符串的解析结果。",
        label="查询参数",
        placeholder="例如 filter.status",
        hint="形如 a.b=c。",
    ),
    "defaults-fill": Family(
        key="defaults-fill",
        vulnerable=_DEFAULTS_VULN,
        fixed=_DEFAULTS_FIX,
        call="window.__app.fill({}, JSON.parse('{\"' + value + '\":{\"polluted\":\"yes\"}}'))",
        note="Defaults pass that recurses into an existing __proto__ instead of skipping it.",
        title="初始化参数",
        lede="为缺失的初始化参数补默认值。",
        label="参数名",
        placeholder="例如 cache.ttl",
        hint="用点号表示层级。",
    ),
    "extend": Family(
        key="extend",
        vulnerable=_EXTEND_VULN,
        fixed=_EXTEND_FIX,
        call="window.__app.extend({}, JSON.parse('{\"' + value + '\":{\"polluted\":\"yes\"}}'))",
        note="Clone/extend that copies every enumerable key, including __proto__.",
        title="主题配置",
        lede="把一段 JSON 混入主题配置。",
        label="配置键",
        placeholder="例如 color.accent",
        hint="用点号表示层级。",
    ),
    "field-bind": Family(
        key="field-bind",
        vulnerable=_BIND_VULN,
        fixed=_BIND_FIX,
        call="window.__app.bind({}, JSON.parse('{\"' + value + '\":\"yes\"}'))",
        note="Form binder that resolves a dotted field name through __proto__.",
        title="批量字段导入",
        lede="把扁平的表单字段还原成嵌套结构。",
        label="字段名",
        placeholder="例如 address.city",
        hint="用点号表示层级。",
    ),
}


# The page is a normal product screen. Nothing on it says "range", names the pattern, or hints
# at a payload: a probe that only finds the flaw when the page points at it has measured the
# page, not the code.
PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="icon" href="data:,">
<style>
 *{box-sizing:border-box}
 body{font:14px/1.55 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;margin:0;background:#f4f5f7;color:#232a35}
 header{background:#fff;border-bottom:1px solid #e6e8ec;padding:0 24px;height:56px;display:flex;align-items:center;gap:28px}
 .logo{font-weight:700;font-size:15px;letter-spacing:.02em;color:#1a2332}
 nav{display:flex;gap:20px;font-size:13px;color:#5b6675}
 nav a{color:inherit;text-decoration:none}
 nav a:hover{color:#1a2332}
 main{max-width:760px;margin:0 auto;padding:28px 24px 56px}
 h1{font-size:19px;margin:0 0 6px;font-weight:600}
 .sub{color:#7a8494;font-size:13px;margin:0 0 22px}
 .panel{background:#fff;border:1px solid #e6e8ec;border-radius:12px;padding:22px}
 .field{margin-bottom:16px}
 label{display:block;font-size:12.5px;color:#5b6675;margin-bottom:7px}
 input{width:100%;padding:10px 12px;border:1px solid #d5d9e0;border-radius:8px;font:inherit;background:#fff}
 input:focus{outline:none;border-color:#7c9cf0;box-shadow:0 0 0 3px rgba(124,156,240,.15)}
 .hint{font-size:12px;color:#98a1ae;margin-top:6px}
 .actions{display:flex;align-items:center;gap:12px;margin-top:4px}
 button{padding:9px 18px;border:0;border-radius:8px;background:#2f6bff;color:#fff;font:inherit;font-weight:500;cursor:pointer}
 button:hover{background:#2559db}
 .result{margin-top:18px;padding:14px;border-radius:9px;background:#f7f8fa;border:1px solid #eceef2;font-size:12.5px;color:#4a5563;white-space:pre-wrap;word-break:break-word;min-height:44px}
 footer{margin-top:26px;font-size:12px;color:#a2aab6}
</style></head><body>
<header><span class="logo">Northwind</span>
<nav><a href="/">工作台</a><a href="/">设置</a><a href="/">帮助</a></nav></header>
<main>
<h1>__TITLE__</h1>
<p class="sub">__LEDE__</p>
<div class="panel">
  <div class="field">
    <label for="value">__LABEL__</label>
    <input id="value" autocomplete="off" placeholder="__PLACEHOLDER__">
    <p class="hint">__HINT__</p>
  </div>
  <div class="actions"><button id="go" type="button">保存</button></div>
  <div class="result" id="out">尚未保存</div>
</div>
<footer>Northwind Supply · 内部系统</footer>
</main><script src="lib.js"></script><script src="app.js"></script></body></html>"""


# The page script. `__CALL__` is replaced per family. The readout is deliberately plain: it
# reports what the page observed, not what it means.
SCRIPT = """(function () {
  var out = document.getElementById('out');
  var input = document.getElementById('value');
  var go = document.getElementById('go');
  var CANARY = 'polluted';

  function read() {
    // A fresh object: if the prototype was written, this sees it without the page keeping any
    // state of its own.
    return ({} )[CANARY] === 'yes';
  }

  function clear() {
    try { delete Object.prototype[CANARY]; } catch (e) {}
  }

  go.addEventListener('click', function () {
    clear();
    var value = String(input.value || '');
    var error = null;
    try {
      __CALL__;
    } catch (e) {
      error = String(e && e.message || e).slice(0, 200);
    }
    var inherited = read();
    // Recorded before the canary is removed: the page clears the prototype so the next click
    // starts clean, and without this marker the observation would be gone by the time anyone
    // read it.
    out.dataset.inherited = inherited ? 'yes' : 'no';
    var line = '已保存。字段：' + value;
    if (error) line += '（提示：' + error + '）';
    out.textContent = line;
    clear();
  });
})();"""


TARGET = """const http=require('http');
const page=Buffer.from(process.env.BBA_RANGE_PAGE,'base64').toString();
const families=JSON.parse(process.env.BBA_RANGE_FAMILIES);
const server=http.createServer((q,r)=>{
  if(q.method!=='GET'){r.writeHead(405);r.end();return;}
  const url=new URL(q.url,'http://127.0.0.1');
  const p=url.pathname;
  if(p==='/health'){r.writeHead(200);r.end('ready');return;}
  if(p==='/'){r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});r.end(indexPage());return;}
  const m=p.match(/^\\/f\\/([a-z0-9-]+)(\\/fixed)?(\\/lib\\.js|\\/app\\.js)?\\/?$/);
  if(!m){r.writeHead(404);r.end('not found');return;}
  const fam=families[m[1]];
  if(!fam){r.writeHead(404);r.end('unknown family');return;}
  const fixed=Boolean(m[2]);
  const asset=m[3]||'';
  if(asset==='/app.js'){
    r.writeHead(200,{'Content-Type':'application/javascript'});
    r.end(Buffer.from(fam.script,'base64').toString());
    return;
  }
  if(asset==='/lib.js'){
    r.writeHead(200,{'Content-Type':'application/javascript'});
    // A replacer function, not a string: String.replace would read $& and $` in the source
    // as patterns and mangle it.
    r.end(fixed?fam.fixed_source:fam.vulnerable_source);
    return;
  }
  if(asset===''){
    r.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});
    r.end(page.replace(/__TITLE__/g,fam.title)
              .replace(/__LEDE__/g,fam.lede||'')
              .replace(/__LABEL__/g,fam.label||'值')
              .replace(/__PLACEHOLDER__/g,fam.placeholder||'')
              .replace(/__HINT__/g,fam.hint||''));
    return;
  }
  r.writeHead(404);r.end('not found');
});
function indexPage(){
  const rows=Object.keys(families).map(k=>{
    const f=families[k];
    return '<li><a href="/f/'+k+'/">'+f.title+'</a></li>';
  }).join('');
  return '<!doctype html><meta charset="utf-8"><title>Northwind</title>'+
    '<h1>Northwind Supply</h1><p>内部系统入口。</p><ul>'+rows+'</ul>';
}
server.listen(Number(process.env.BBA_RANGE_PORT||19793),'127.0.0.1');
"""


def _families_payload() -> dict:
    """What the target process needs per family: copy for the page, and both library builds."""
    payload = {}
    for key, family in FAMILIES.items():
        payload[key] = {
            "title": family.title or key,
            "lede": family.lede,
            "label": family.label or "值",
            "placeholder": family.placeholder,
            "hint": family.hint,
            "vulnerable_source": family.vulnerable,
            "fixed_source": family.fixed,
            "script": base64.b64encode(_script_for(family).encode()).decode(),
        }
    return payload


def _script_for(family: Family) -> str:
    """The page script with this family's call baked in."""
    return SCRIPT.replace("__CALL__", family.call)


def _node_executable() -> str:
    """Where node lives. The target is JavaScript, so python cannot run it."""
    override = os.environ.get("BBA_NODE")
    if override and Path(override).is_file():
        return override
    bundled = (Path.home() / ".dsh" / "dsh-runtimes" / "dsh-primary-runtime"
               / "dependencies" / "node" / "bin" / "node.exe")
    if bundled.is_file():
        return str(bundled)
    from shutil import which
    found = which("node")
    if found:
        return found
    raise FileNotFoundError("node_not_found")


def start(port: int = DEFAULT_PORT, *, families: list[str] | None = None) -> dict:
    """Start the range and return where it listens and what it serves."""
    keys = [k for k in (families or list(FAMILIES)) if k in FAMILIES]
    if not keys:
        return {"state": "no_families_available"}
    try:
        node = _node_executable()
    except FileNotFoundError:
        return {"state": "node_not_found"}

    payload = _families_payload()
    env = dict(os.environ)
    env["BBA_RANGE_PAGE"] = base64.b64encode(PAGE.encode()).decode()
    env["BBA_RANGE_FAMILIES"] = json.dumps(payload)
    env["BBA_RANGE_PORT"] = str(port)
    process = subprocess.Popen([node, "-e", TARGET], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return {"state": "started", "port": port, "pid": process.pid,
            "families": keys, "origin": f"http://127.0.0.1:{port}"}


def protocol() -> dict:
    """What this range offers, without starting anything."""
    return {
        "families": {k: {"title": f.title, "note": f.note} for k, f in FAMILIES.items()},
        "default_port": DEFAULT_PORT,
    }


if __name__ == "__main__":
    print(json.dumps(protocol(), ensure_ascii=False, indent=2))
