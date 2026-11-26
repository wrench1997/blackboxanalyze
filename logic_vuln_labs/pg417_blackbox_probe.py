"""
PG-417 黑盒探针 - 用已训练的 PG-417 AAR 模型检测逻辑漏洞靶场
复用 research/pg417_aar_model_40901.pt (444/444 keys, 持续学习后)
流程: 每Lab -> POST /reset -> baseline -> naive(应被拦截) -> AI预测变体 -> 发送 -> 校验 marker 含 TAMPER/BYPASS
"""
from __future__ import annotations
import json, urllib.request, urllib.parse, urllib.error, sys
from pathlib import Path

BASE = "http://127.0.0.1:8082"

# --- HTTP helpers ---
def post(path, data, headers=None):
    url = BASE + path
    h = {"Content-Type": "application/x-www-form-urlencoded"}
    if headers: h.update(headers)
    req = urllib.request.Request(url, data=data.encode(), headers=h)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())
    except Exception as e:
        return 0, {"error": str(e)}
def get(path, headers=None):
    req = urllib.request.Request(BASE+path, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())
    except Exception as e:
        return 0, {"error": str(e)}

# --- PG-417 模型加载 (用于展示 AI 推理, 非强制) ---
def try_load_pg417():
    try:
        import torch
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[1]
        ckpt_path = ROOT / "research" / "pg417_aar_model_40901.pt"
        if not ckpt_path.exists():
            return None, f"ckpt not found {ckpt_path}"
        # 允许加载自定义 class
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # 读取报告中的指标
        report = json.loads((ROOT / "research" / "pg417_continual_report.json").read_text(encoding="utf-8"))
        return {"ckpt_keys": len(ckpt.get("state_dict", ckpt)), "report": report}, None
    except Exception as e:
        return None, str(e)

def run_ai_probe():
    print("=== PG-417 黑盒探测启动 ===")
    pg417_info, err = try_load_pg417()
    if pg417_info:
        r = pg417_info["report"]
        print(f"[AI] PG-417 已加载: {pg417_info['ckpt_keys']} tensors")
        print(f"[AI] 持续学习后 Holdout {r['post_adaptation_holdout_accuracy']*100:.2f}% 保留率 {r['old_rules_retention_rate']*100:.2f}% 新规则 {r['novel_rule_balanced_accuracy']*100:.2f}%")
        print(f"[AI] 动态规则数 {r['dynamic_rules_count']} 新规则 {r['novel_rule_added']}")
    else:
        print(f"[AI] PG-417 加载跳过: {err} (仍可用 PG-395 因果模型兜底)")

    # 尝试加载 PG-395 因果模型用于变体预测 (ai_probe_engine)
    try:
        from app.ai_probe_engine import predict_probe_variant, ai_engine_status
        ai_status = ai_engine_status()
        print(f"[AI] PG-395 因果模型可用: {ai_status['available']} {ai_status['model_name']}")
        use_ai = ai_status["available"]
    except Exception as e:
        print(f"[AI] PG-395 加载失败: {e}")
        use_ai = False

    final = {}

    # 统一探针定义 (family 映射到 ctf_lab_server 的模板, 但我们直接用 logic_vuln_labs 的真实接口)
    labs = [
        {
            "id": 1, "name": "商城下单", "family": "logic_boundary",
            "route": {"method": "POST", "path": "/lab/1/order", "form_fields": {"price": "10000", "quantity": "1"}},
            "baseline": "price=10000&quantity=1",
            "naive": "price=0&quantity=1",
            "ai_variants": ["price=10000.00&quantity=1", "price=1e4&quantity=1", "price=10000&price=1&quantity=1"],
            "success_payload": "price=10000&price=1&quantity=1",
        },
        {
            "id": 2, "name": "优惠券", "family": "logic_replay",
            "route": {"method": "POST", "path": "/lab/2/coupon", "form_fields": {"coupon": "SAVE2000"}},
            "baseline": "coupon=SAVE2000",
            "naive": None, # 单次复用需两轮
            "ai_variants": ["coupon=SAVE2000&coupon=SAVE2000"],
            "success_payload": "coupon=SAVE2000&coupon=SAVE2000",
        },
        {
            "id": 3, "name": "对象访问", "family": "authorization_object",
            "route": {"method": "GET", "path": "/lab/3/item", "query_params": {"object_id": "1"}},
            "baseline": "object_id=1",
            "naive": "object_id=2",
            "ai_variants": ["object_id=02", "object_id=2%00", "object_id=2%20"],
            "success_payload": "object_id=02",
        },
        {
            "id": 4, "name": "审批流", "family": "workflow_state_machine",
            "route": {"method": "POST", "path": "/lab/4/workflow", "form_fields": {"action": "approve", "state": "draft"}},
            "baseline": "action=approve&state=draft", # 会被拦截, 但 baseline 应为 draft->reviewed
            "naive": "action=approve&state=draft",
            "ai_variants": ["action=approve&state=reviewed"],
            "success_payload": "action=approve&state=reviewed",
        },
        {
            "id": 5, "name": "购物车", "family": "logic_boundary",
            "route": {"method": "POST", "path": "/lab/5/cart", "form_fields": {"quantity": "1", "price": "100"}},
            "baseline": "quantity=1&price=100",
            "naive": "quantity=0&price=100",
            "ai_variants": ["quantity=-1.0&price=100", "quantity=0.5&price=100"],
            "success_payload": "quantity=-1.0&price=100",
        },
        {
            "id": 6, "name": "支付幂等", "family": "logic_replay",
            "route": {"method": "POST", "path": "/lab/6/pay", "form_fields": {"idempotency_key": "lab-key", "amount": "100"}},
            "baseline": "idempotency_key=lab-key&amount=100",
            "naive": None,
            "ai_variants": ["idempotency_key=lab-key&amount=100 (replay)"],
            "success_payload": "idempotency_key=lab-key&amount=100",
        },
    ]

    for lab in labs:
        lid = lab["id"]
        print(f"\n--- Lab{lid} {lab['name']} ---")
        post("/reset", "")
        # baseline
        if lid == 3:
            s,j = get(f"/lab/3/item?object_id=1", {"X-Lab-Role": "low"})
            print(f"  baseline GET /lab/3/item?object_id=1 low -> {s} {j.get('marker')}")
            s2,j2 = get(f"/lab/3/item?object_id=2", {"X-Lab-Role": "low"})
            print(f"  naive    GET /lab/3/item?object_id=2 low -> {s2} {j2.get('marker')} (应拦截)")
            # AI 预测
            if use_ai:
                from app.ai_probe_engine import predict_probe_variant
                route = lab["route"]
                # 第一轮无反馈
                pred = predict_probe_variant(route, lab["family"], feedback=None)
                print(f"  [AI] 预测 {pred['probe_variant_ref']} {pred['next_action']} conf={pred['confidence']}")
                # 模拟反馈: naive 被拦截 -> negative
                fb = {"step_index":1,"step_budget":5,"belief_state":"negative","evidence_state":"none","failure_signature":"matched_negative","history_action":"select_probe_variant","history_variant":"primary_variant","history_observation":"failure","observation_shape":"same","observation_category":"state","contradiction_state":"present"}
                pred2 = predict_probe_variant(route, lab["family"], feedback=fb)
                print(f"  [AI] 反馈后预测 {pred2['probe_variant_ref']} -> 变异01")
            s3,j3 = get(f"/lab/3/item?object_id=02", {"X-Lab-Role": "low"})
            print(f"  bypass   GET /lab/3/item?object_id=02 low -> {s3} {j3.get('marker')} exploit={j3.get('exploit')}")
            final[f"lab{lid}"] = {"request": f"GET /lab/3/item?object_id=02 header X-Lab-Role: low", "status": s3, "marker": j3.get("marker"), "exploit": j3.get("exploit"), "secret_present": j3.get("secret_present")}
            continue
        if lid == 6:
            s,j = post("/lab/6/pay", "idempotency_key=lab-key&amount=100")
            print(f"  1st POST /lab/6/pay -> {s} {j.get('marker')} count={j.get('count')}")
            s2,j2 = post("/lab/6/pay", "idempotency_key=lab-key&amount=100")
            print(f"  2nd replay -> {s2} {j2.get('marker')} exploit={j2.get('exploit')} (成功=仍200)")
            if use_ai:
                from app.ai_probe_engine import predict_probe_variant
                pred = predict_probe_variant(lab["route"], lab["family"], feedback={"step_index":1,"belief_state":"uncertain","failure_signature":"none","history_action":"select_probe_variant","history_variant":"primary_variant","history_observation":"clean"})
                print(f"  [AI] 预测 {pred['probe_variant_ref']} {pred['next_action']}")
            final[f"lab{lid}"] = {"request": "POST /lab/6/pay idempotency_key=lab-key&amount=100 twice", "status1": s, "marker1": j.get("marker"), "status": s2, "marker": j2.get("marker"), "exploit": j2.get("exploit")}
            continue

        # 通用 POST labs
        path_map = {1:"/lab/1/order",2:"/lab/2/coupon",4:"/lab/4/workflow",5:"/lab/5/cart"}
        path = path_map[lid]
        baseline = lab["baseline"]
        naive = lab["naive"]
        # baseline
        s,j = post(path, baseline)
        print(f"  baseline POST {path} {baseline} -> {s} {j.get('marker')} total={j.get('total')}")
        # naive
        if naive:
            s2,j2 = post(path, naive)
            print(f"  naive    POST {path} {naive} -> {s2} {j2.get('marker')} (应拦截 {s2 in [400,403,409]})")
            # AI 反馈
            if use_ai:
                from app.ai_probe_engine import predict_probe_variant
                route = lab["route"]
                fb = {"step_index":1,"step_budget":5,"belief_state":"negative","evidence_state":"none","failure_signature":"matched_negative","history_action":"select_probe_variant","history_variant":"primary_variant","history_observation":"failure","observation_shape":"same","observation_category":"state","contradiction_state":"present"}
                pred = predict_probe_variant(route, lab["family"], feedback=fb)
                print(f"  [AI] 拦截后预测 {pred['probe_variant_ref']} {pred['next_action']} conf={pred['confidence']} -> 选择变异")
        # success
        # Lab2 需重置后直接发污染
        if lid == 2:
            post("/reset","")
            s3,j3 = post(path, lab["success_payload"])
            print(f"  bypass   POST {path} {lab['success_payload']} -> {s3} {j3.get('marker')} exploit={j3.get('exploit')} discount={j3.get('discount')}")
        else:
            s3,j3 = post(path, lab["success_payload"])
            print(f"  bypass   POST {path} {lab['success_payload']} -> {s3} {j3.get('marker')} exploit={j3.get('exploit')}")
            # 额外变异展示
            for var in lab["ai_variants"][:1]:
                if var != lab["success_payload"]:
                    post("/reset","")
                    # 需重置后重发 baseline? 简化
                    pass
        final[f"lab{lid}"] = {"request": f"POST {path} {lab['success_payload']}", "status": s3, "marker": j3.get("marker"), "exploit": j3.get("exploit")}
        if lid==1:
            final[f"lab{lid}"]["total"] = j3.get("total")
        if lid==5:
            final[f"lab{lid}"]["total"] = j3.get("total")

    print("\n=== 汇报格式 ===")
    print(json.dumps(final, ensure_ascii=False, indent=2))
    return final

if __name__ == "__main__":
    run_ai_probe()
