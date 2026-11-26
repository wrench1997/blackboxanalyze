# 真实支付可疑界面 - 192.168.14.60 智能企业云平台

通过 `curl -k` 绕过自签名证书抓取 SPA 并逆向 `js/index-BZHze4LR.js` 与路由表得到:

## 前端支付入口 (需登录, token 校验)
- `/member/open` - **开通会员** (核心支付页, 4步: 选择配置->确认订单->二维码->账单明细) `memberOverview: path /member`
- `/cost` - 账户总览 (待支付/30天内待续费/待开票金额) `costOverview`
- `/cost/detail` - 账单详情
- `/cost/statis` - 统计
- `/cost/invoice` - 开票
- `/resource/settlement` - 月结账单
- `/resource/detail` - 资源详情

## 后端计费链 (baseURL /api/, header token, POST x-www-form-urlencoded)
从 `bzh.js` 提取 `src` 映射:

| 代号 | 接口 | 说明 | 可疑点 |
|------|------|------|--------|
| `Zm` | `POST /api/product/calcProductPrice` | 前端实时计价, 依赖 `productConfig` base64 JSON | 篡改 `tokenTypeCycle/memberTypeCycle` 负数/0/溢出, 价格由前端 `q*P*ae*V*y*h*$` 计算, 后端是否二次校验 |
| `qm` | `POST /api/ent/order/previewOrder` | 预览订单, 参数 `productId, isTrial, productConfig(b64), payType, isAutoRenew` | 同上, productConfig 解码后篡改 |
| `zm` | `POST /api/ent/order/saveOrder` | 创建订单 | 重放/并发, 篡改 productConfig 后价格异常 |
| `m`  | `POST /api/ent/order/getPaymentQRCode` | 获取支付二维码, 参数 `orderId` | 订单IDOR, 篡改 orderId 访问他人订单 |
| `Xm` | `POST /api/ent/order/getOrder` | 订单详情 | IDOR |
| `eh` | `POST /api/ent/order/cancelOrder` | 取消订单 | 状态机绕过 |
| `Wm` | `POST /api/ent/member/autoRenew` | 自动续费开关 | 篡改 isAutoRenew |
| `s`  | `POST /api/ent/bill/home` | 账单首页 | 信息泄露 |

## productConfig 结构 (base64 JSON)
- 会员购买: `{"memberType":1, "memberTypeCycle":1, "tokenType":1, "tokenTypeCycle":1}` -> b64
- 补充包: `{"tokenType":1, "tokenTypeCycle":1}` -> b64
- 价格公式前端: `total = q*P*ae*V*y*h*$` (q=单价, P=套餐份数等), 后端应重算, 若信任前端 total 即漏洞

## 抓取验证
```bash
# 登录 (已验证 linfugui/rj@123456 可用)
curl -k https://192.168.14.60/api/code/captcha | jq
TOKEN=$(curl -k -s -X POST https://192.168.14.60/api/login/login -d "userName=linfugui&userPassword=cmpAMTIzNDU2&code=LYTL&token=A5F...&type=1" | jq -r .data.token)
# 账单
curl -k -H "token: $TOKEN" -d "page=1&limit=10" https://192.168.14.60/api/ent/bill/home
# 订单预览 (示例, 需合法 productConfig)
CFG=$(echo -n '{"memberType":1,"memberTypeCycle":1,"tokenType":1,"tokenTypeCycle":1}' | base64 -w0)
curl -k -H "token: $TOKEN" -d "productId=p1&isTrial=false&productConfig=$CFG&payType=2&isAutoRenew=false" https://192.168.14.60/api/ent/order/previewOrder
```

## 已提供脚本
- `real_payment_probe.py` - 登录->crawl->probe, 含 6 类变异 (数量0/-1/小数/溢出, 价格0, productConfig 周期篡改, 重放, IDOR)
- 用法: `python -m logic_vuln_labs.real_payment_probe --base https://192.168.14.60 --user linfugui --password 'rj@123456' --probe`
- 输出以 `code`+`tips`+`REJECTED/TAMPER?` 判定, 200 即可能绕过
