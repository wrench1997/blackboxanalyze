'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {
  PDF_PRINT_OPTIONS,
  parseMarkdownToRongjiModel,
  buildRongjiReportHtml,
} = require('./rongji-report-template.cjs');

const SAMPLE_MD = `
### 一、总体概况
- 本次对 https://yiban.io/blog 进行了授权渗透测试。
- 结论：确认 3 项可复现发现。

### 二、风险汇总统计
| 风险等级 | 漏洞数量 |
| --- | --- |
| 高 | 0 |
| 中 | 1 |
| 低 | 2 |

### 三、已确认发现

#### MEDIUM · QAPress 未授权用户数据枚举（IDOR）
- **接口**：\`POST /blog/wp-admin/admin-ajax.php\`
- **载荷**：\`action=QAPress_user_questions&user=<id>&page=<n>\`
- **现象**：未授权 POST 返回 200 及全部提问列表；泄露作者邮箱 \`md5\`。
- **修复建议**：为 \`QAPress_user_questions\` 补充 \`current_user_can\` 登录校验。

#### LOW · WordPress 登录接口用户名枚举（无限速）
- **接口**：\`POST /blog/wp-login.php\`
- **现象**：用户名 \`yiban\` 存在与不存在响应报错不一致。

#### LOW · XML-RPC 开放（system.multicall 放大爆破）
- **接口**：\`POST /blog/xmlrpc.php\`
- **现象**：开放且支持 \`system.multicall\`。

### 四、已排除 / 未命中
| 检查项 | 结果 |
| --- | --- |
| REST \`/wp-json/wp/v2/users\` | 401/403 被封死 |
| wp-postviews 1.68 | 不受 CVE-2013-3252 影响 |

### 五、修复建议
1. QAPress 补充 \`current_user_can\` 登录校验
2. 关闭登录 \`无效用户名\` 提示差异
3. 关闭 \`xmlrpc.php\`

---

## RJ_Model 研判小脑双脑复核意见
- **复核判定**：\`confirmed\`（模型：\`RJ_Model\`）
- **一句话结论**：双脑复核确认 1 项中危 IDOR 与 2 项低危暴露，证据链完整。
`;

test('parseMarkdownToRongjiModel ignores summary count tables and accurately parses severity-prefixed findings', () => {
  const model = parseMarkdownToRongjiModel({
    title: '壹伴博客(yiban.io/blog) 渗透测试报表',
    target: 'https://yiban.io/blog',
    markdown: SAMPLE_MD,
    operator: '安全审计员',
    generatedAt: new Date('2026-12-09T05:30:00Z'),
  });

  assert.equal(model.riskSummary.total, 3);
  assert.equal(model.riskSummary.high, 0);
  assert.equal(model.riskSummary.medium, 1);
  assert.equal(model.riskSummary.low, 2);
  assert.equal(model.riskSummary.info, 0);
  assert.equal(model.hosts[0].score, 12);
  assert.equal(model.hosts[0].grade, '比较安全');
  assert.equal(model.networkStatus.grade, '比较安全');

  assert.equal(model.vulnDetails[0].name, 'QAPress 未授权用户数据枚举（IDOR）');
  assert.equal(model.vulnDetails[0].severityKey, 'medium');
  assert.ok(model.vulnDetails[0].endpoint.includes('/blog/wp-admin/admin-ajax.php'));
  assert.ok(model.vulnDetails[0].payload.includes('QAPress_user_questions'));
  assert.ok(model.vulnDetails[0].remediation.includes('current_user_can'));
  assert.equal(model.vulnDetails.some(v => v.name === '高' || v.name === '中' || v.name === '低'), false);
});

test('buildRongjiReportHtml renders Rongji logos, SVG icons, modern charts, inline code, and preserves strict CSP', () => {
  const model = parseMarkdownToRongjiModel({
    title: '测试报告 <img onerror=alert(1)>',
    target: 'https://example.test/app',
    markdown: SAMPLE_MD + '\n\n#### HIGH · XSS 测试 <script>alert(1)</script>\n- **现象**：注入 `<img src=x>` 载荷\n',
  });
  const html = buildRongjiReportHtml(model);

  assert.match(html, /^<!doctype html>/);
  assert.match(html, /Content-Security-Policy/);
  assert.equal(html.includes('<img'), false, 'must contain zero <img> tags under img-src none CSP');
  assert.equal(html.includes('<script'), false, 'must contain zero <script> tags');
  assert.equal(html.includes('https://'), false, 'must sanitize https:// display URLs');
  assert.match(html, /&lt;img/);
  assert.match(html, /&lt;script&gt;/);
  assert.match(html, /brand-lockup/);
  assert.match(html, /donut-svg/);
  assert.match(html, /class="review-callout"/);
  assert.match(html, /<code class="inline-code">current_user_can<\/code>/);
  assert.match(html, /<ol class="report-olist">/);
  assert.equal(html.includes('<li>---</li>'), false);
  assert.match(PDF_PRINT_OPTIONS.headerTemplate, /<svg/);
  assert.match(PDF_PRINT_OPTIONS.footerTemplate, /pageNumber/);
});
