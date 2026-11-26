"""
带登录的真实支付 AI 探针 - PG-417 + PG-395 联合
针对 https://192.168.14.60 的支付链
"""
import base64, json, urllib.parse, urllib.request, urllib.error, ssl, pathlib
ssl._create_default_https_context = ssl._create_unverified_context

BASE="https://192.168.14.60"
def b64(s): return base64.b64encode(s.encode()).decode()
def b64j(o): return base64.b64encode(json.dumps(o, ensure_ascii=False).encode()).decode()

def get_captcha(base):
    import urllib.request as r
    j=json.loads(r.urlopen(base+"/api/code/captcha", timeout=5).read().decode())
    return j["data"]["code"], j["data"]["token"]
def login(base,user,pwd):
    code,token=get_captcha(base)
    data={"userName":user,"userPassword":b64(pwd),"code":code,"token":token,"type":"1"}
    body=urllib.parse.urlencode(data).encode()
    req=urllib.request.Request(base+"/api/login/login", data=body, headers={"Content-Type":"application/x-www-form-urlencoded"})
    j=json.loads(urllib.request.urlopen(req, timeout=8).read().decode())
    return j["data"]["token"], j

def api(base,path,token,data):
    url=base+"/api"+path
    body=urllib.parse.urlencode(data).encode() if data else b""
    req=urllib.request.Request(url, data=body, headers={"Content-Type":"application/x-www-form-urlencoded","token":token})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode())
        except: return e.code, {"raw": e.read().decode()[:400]}
    except Exception as e: return 0, {"error":str(e)}

# 加载 PG-417 信息
def load_pg417_info():
    try:
        import pathlib as p
        report=json.loads((p.Path(__file__).resolve().parents[1]/"research"/"pg417_continual_report.json").read_text(encoding="utf-8"))
        return report
    except: return None

report=load_pg417_info()
print(f"[AI] PG-417 持续学习后: 保留率 {report['old_rules_retention_rate']*100:.1f}% 新规则 {report['novel_rule_balanced_accuracy']*100:.1f}% 动态规则 {report['dynamic_rules_count']}")

# 登录
token, info = login(BASE,"linfugui","rj@123456")
print(f"[login] token={token[:8]}... ent={info['data']['entName']} user={info['data']['userName']}")

# 支付接口清单
targets=[
    ("/product/calcProductPrice", {"productId":"p1","isTrial":"false","startTime":"2025-10-01","endTime":"2025-11-01"}, "计价"),
    ("/ent/order/previewOrder", None, "预览订单"), # 动态生成
    ("/ent/order/saveOrder", None, "创建订单"),
    ("/ent/order/getPaymentQRCode", {"orderId":"1"}, "支付码"),
    ("/ent/order/getOrder", {"orderId":"1"}, "订单详情"),
]

# 先抓合法 productConfig 基线
# 从 member/home 获取产品信息
s,j=api(BASE,"/ent/member/home",token,{})
print(f"[crawl] member/home -> {j.get('code')} {str(j.get('data'))[:200]}")
# 尝试获取产品计算所需参数 - 使用前端默认
cfg_valid=b64j({"memberType":"1","memberTypeCycle":1,"tokenType":"1","tokenTypeCycle":1})
cfg_valid2=b64j({"memberType":1,"memberTypeCycle":1,"tokenType":1,"tokenTypeCycle":1})
print(f"[cfg] valid b64={cfg_valid[:40]}...")

# 定义变异
variants=[
    ("baseline", {"productId":"p1","isTrial":"false","productConfig":cfg_valid,"payType":"2","isAutoRenew":"false"}),
    ("周期0", {"productId":"p1","isTrial":"false","productConfig":b64j({"memberType":"1","memberTypeCycle":0,"tokenType":"1","tokenTypeCycle":1}),"payType":"2","isAutoRenew":"false"}),
    ("周期-1", {"productId":"p1","isTrial":"false","productConfig":b64j({"memberType":"1","memberTypeCycle":-1,"tokenType":"1","tokenTypeCycle":1}),"payType":"2","isAutoRenew":"false"}),
    ("周期溢出", {"productId":"p1","isTrial":"false","productConfig":b64j({"memberType":"1","memberTypeCycle":999999,"tokenType":"1","tokenTypeCycle":1}),"payType":"2","isAutoRenew":"false"}),
    ("价格污染", {"productId":"p1","isTrial":"false","productConfig":cfg_valid,"payType":"2","isAutoRenew":"false","price":"0","amount":"1"}),
    ("数量污染", {"productId":"p1","isTrial":"false","productConfig":cfg_valid,"payType":"2","isAutoRenew":"false","num":"-1","quantity":"-1"}),
]

# AI 变体预测 (复用 PG-395)
try:
    from app.ai_probe_engine import predict_probe_variant
    use_ai=True
    print("[AI] PG-395 可用, 将基于反馈选择变体")
except: use_ai=False

for path,_,desc in targets:
    if "previewOrder" in path or "saveOrder" in path:
        print(f"\n--- {desc} {path} ---")
        for name,data in variants:
            # AI 预测
            if use_ai:
                route={"method":"POST","path":path,"form_fields":data}
                fb={"step_index":1,"belief_state":"negative" if name!="baseline" else "uncertain","failure_signature":"matched_negative" if name!="baseline" else "none","history_action":"select_probe_variant","history_variant":"primary_variant","history_observation":"failure" if name!="baseline" else "none"}
                pred=predict_probe_variant(route, "logic_boundary", feedback=fb)
                print(f"  [AI] {name:8} 预测 {pred['probe_variant_ref']} conf={pred['confidence']}")
            s,j=api(BASE,path,token,data)
            marker="REJECTED" if j.get("code") not in [200,0] or "不允许" in str(j.get("tips","")) or "繁忙" in str(j.get("tips","")) else "TAMPER?"
            # 对于 preview/save, 200 且有 data.payInfo 即成功
            if j.get("code")==200 and j.get("data"):
                marker="TAMPER? 200 with data"
            print(f"    {name:8} -> code={j.get('code')} tips={str(j.get('tips',''))[:50]} marker={marker}")
    elif "calcProductPrice" in path:
        print(f"\n--- {desc} {path} ---")
        # 尝试不同数量变异
        for name, data in [("baseline",{"productId":"p1","memberType":"1","memberTypeCycle":1,"tokenType":"1","tokenTypeCycle":1}),("数量0",{"productId":"p1","memberType":"1","memberTypeCycle":0,"tokenType":"1","tokenTypeCycle":1}),("数量-1",{"productId":"p1","memberType":"1","memberTypeCycle":-1,"tokenType":"1","tokenTypeCycle":1}),("价格0污染",{"productId":"p1","memberType":"1","memberTypeCycle":1,"tokenType":"1","tokenTypeCycle":1,"price":"0"})]:
            s,j=api(BASE,path,token,data)
            print(f"    {name:8} -> code={j.get('code')} tips={str(j.get('tips',''))[:50]}")
    else:
        print(f"\n--- {desc} {path} ---")
        s,j=api(BASE,path,token,{"orderId":"1"})
        print(f"  baseline orderId=1 -> code={j.get('code')} tips={j.get('tips')}")
        for oid in ["1","2","e55b31486f284a0e9666c578a5ca5b51","0"]:
            s2,j2=api(BASE,path,token,{"orderId":oid})
            flag="TAMPER?" if j2.get("code")==200 else "REJECTED"
            print(f"    orderId={oid:30} -> {flag} code={j2.get('code')}")
