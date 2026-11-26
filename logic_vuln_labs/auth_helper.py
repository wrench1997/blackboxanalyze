"""
登录辅助 - 为不支持登录的AI提供已认证的会话
用法:
  1) 同事在内网机器执行: python -m logic_vuln_labs.auth_helper --base https://192.168.14.60 --user linfugui --password 'rj@123456'
     -> 输出 Cookie / Token 和验证结果
  2) 将输出的 Cookie 交给测试AI，让AI在所有请求中携带该 Header 即可绕过登录
  3) 或直接: python -m logic_vuln_labs.auth_helper --base https://192.168.14.60 --user linfugui --password 'rj@123456' --run-evaluator
"""
from __future__ import annotations
import argparse, json, urllib.request, urllib.parse, urllib.error, http.cookiejar, ssl
ssl._create_default_https_context = ssl._create_unverified_context

def try_login(base: str, user: str, pwd: str):
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    # 常见登录路径按序尝试
    candidates = [
        ("/api/login", {"username": user, "password": pwd}),
        ("/login", {"username": user, "password": pwd}),
        ("/api/auth/login", {"username": user, "password": pwd}),
        ("/auth/login", {"username": user, "password": pwd}),
        ("/user/login", {"username": user, "password": pwd}),
    ]
    for path, data in candidates:
        try:
            url = base.rstrip("/") + path
            body = urllib.parse.urlencode(data).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
            with opener.open(req, timeout=5) as r:
                txt = r.read().decode(errors="replace")
                cookies = "; ".join([f"{c.name}={c.value}" for c in jar])
                return {"login_url": url, "status": r.status, "cookies": cookies, "jar": jar, "opener": opener, "body": txt[:500]}
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")[:500]
            if e.code not in (404, 405):
                cookies = "; ".join([f"{c.name}={c.value}" for c in jar])
                return {"login_url": base.rstrip("/")+path, "status": e.code, "cookies": cookies, "opener": opener, "body": txt, "error": f"HTTP {e.code}"}
        except Exception as e:
            continue
    return {"error": "all login paths failed", "cookies": ""}

def verify(base: str, opener):
    try:
        with opener.open(base.rstrip("/") + "/health", timeout=5) as r:
            return r.status, r.read().decode()[:500]
    except Exception as e:
        return 0, str(e)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://192.168.14.60")
    ap.add_argument("--user", default="linfugui")
    ap.add_argument("--password", default="rj@123456")
    ap.add_argument("--run-evaluator", action="store_true", help="登录后直接跑 evaluator")
    args = ap.parse_args()
    res = try_login(args.base, args.user, args.password)
    print(json.dumps({k: v for k,v in res.items() if k not in ("jar","opener")}, ensure_ascii=False, indent=2))
    if "opener" in res:
        s, txt = verify(args.base, res["opener"])
        print(f"\n[verify] GET /health -> {s} {txt[:200]}")
        print(f"\n[给AI的Header]\nCookie: {res['cookies']}")
        print("\n让AI在所有请求中携带该 Cookie 即可，例如：")
        print(f'  curl -H "Cookie: {res["cookies"]}" {args.base}/lab/1/order -d "price=10000&quantity=1" -k')
        if args.run_evaluator:
            # 演示带 Cookie 跑 evaluator（需 evaluator 支持 headers，此处仅提示）
            print("\n[提示] evaluator 需改造为携带 Cookie，参考 auth_helper 注入 opener")
