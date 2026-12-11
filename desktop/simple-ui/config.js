'use strict';
/**
 * 工作台可调项集中在这里。改文案、改工具显示名、加一条模型预设，
 * 通常只需要动这个文件，不用碰聊天或任务逻辑。
 *
 * 安全约定：
 * - tools[*].safeArgs 是“允许出现在轨迹里的参数名”，其余参数一律显示为已隐藏。
 * - tools[*].result 决定结果摘要的解析方式；未登记的工具不会展示原始结果。
 */
window.BBA_UI_CONFIG = Object.freeze({
  product: {
    name: 'Blackbox Analyze',
    subtitle: '安全调查工作台',
    stage: 'Tauri 2 · 迁移预览',
  },
  limits: {
    traceEntries: 200,
    toolArgumentChars: 240,
    toolResultChars: 600,
    assistantChars: 200000,
  },
  // 新增 BBA 工具时在这里加一行即可；group=control 的控制动作会在轨迹里单独标色。
  // kind drives which component the transcript uses:
  //   think  -> a quiet italic line
  //   shell  -> a terminal block with the command and its output
  //   read   -> a file row that opens in the side panel
  //   edit   -> a diff block with +/- lines
  //   tool   -> the generic one-line step
  tools: {
    bba_audit_status: { label: '审计服务状态', group: 'collect', kind: 'tool', safeArgs: [], result: 'audit_status' },
    bba_page_observations: { label: '查看网页观察摘要', group: 'collect', kind: 'tool', safeArgs: ['task_id'], result: 'page_observations' },
    bba_explain_crossing: { label: '跨脚本写入线索', group: 'collect', kind: 'tool', safeArgs: ['task_id'], result: 'crossing' },
    bba_freeze_page: { label: '冻结页面', group: 'control', kind: 'tool', safeArgs: ['task_id', 'enabled', 'reason'], result: 'freeze' },
    bba_open_task: { label: '打开调查任务', group: 'control', kind: 'tool', safeArgs: ['target_url'], result: 'open_task' },
    analyze_current_page: { label: '分析当前页面', group: 'collect', kind: 'tool', safeArgs: ['task_id'], result: 'page_analysis' },
    bba_audit_capabilities: { label: '审计能力清单', group: 'collect', kind: 'tool', safeArgs: [], result: 'unknown' },
    // 渗透。这两个工具是把 pentest/ 下九个模块接进对话的唯一入口：
    // 没有它们，那些模块只能从渗透面板用，问一句话什么也做不了。
    // safeArgs 只列不敏感的参数——授权编号、密码、收集到的输出都不进轨迹。
    bba_pentest_help: { label: '渗透能力清单', group: 'collect', kind: 'tool',
      safeArgs: [], result: 'pentest_help' },
    bba_pentest: { label: '网络/资产渗透探测', group: 'control', kind: 'tool',
      safeArgs: ['action', 'target_url', 'host', 'ports', 'paths', 'username'],
      result: 'pentest' },
    bba_pen_test_help: { label: '应用层探测能力清单', group: 'collect', kind: 'tool',
      safeArgs: [], result: 'unknown' },
    bba_pen_test: { label: '应用层漏洞载荷测试', group: 'control', kind: 'tool',
      safeArgs: ['action', 'target_url', 'confirm_stateful'], result: 'unknown' },
    bba_record_finding: { label: '记录漏洞证据', group: 'control', kind: 'control',
      safeArgs: ['title', 'severity', 'endpoint', 'method'], result: 'record_finding' },
    // 下面这几个工具之前完全没登记，所以轨迹里只有「工具已返回，详细结果暂未展示」。
    // 登记之后，参数按 safeArgs 显示，结果按 result 解析。
    bba_bound_task: { label: '绑定任务', group: 'control', kind: 'tool',
      safeArgs: ['task_id'], result: 'bind_task' },
    bba_analyze_page: { label: '分析页面', group: 'collect', kind: 'tool',
      safeArgs: ['target_url', 'task_id'], result: 'page_analysis' },
    bba_reproduce_pattern: { label: '复现候选模式', group: 'collect', kind: 'tool',
      safeArgs: ['url', 'library_path', 'task_id', 'pattern', 'source_sha256'], result: 'reproduce' },
    web_fetch: { label: '抓取网页', group: 'collect', kind: 'tool',
      safeArgs: ['url'], result: 'web_fetch' },
    // 走 https.request 的同源读取，绕开内核 web_fetch 对 fake-IP 的拒绝。
    bba_fetch_source: { label: '读取页面源码', group: 'collect', kind: 'tool',
      safeArgs: ['url', 'path', 'task_id', 'excerpt_chars', 'pattern'], result: 'fetch_source' },
    // 读页面文字：只给对话看，不落库（采集里只存文字的形状）。
    bba_read_page_text: { label: '读取页面文字', group: 'collect', kind: 'tool',
      safeArgs: ['url', 'path', 'task_id'], result: 'read_page_text' },
    // 按浏览器语义解析 URL：判定开放重定向的最后一步。
    bba_resolve_url: { label: '解析 URL', group: 'collect', kind: 'tool',
      safeArgs: ['value', 'base'], result: 'resolve_url' },
    // 在页面里读一个值：静态源码定不了的事，运行时一问就知道。
    bba_eval_in_page: { label: '读取页面运行时值', group: 'collect', kind: 'tool',
      safeArgs: ['expression'], result: 'eval_in_page' },
    // 辅助代码复核工具：快速探测策略规划、代码风险复核与项目白盒全量快扫。
    bba_cerebellum_plan: { label: '探测策略规划', group: 'collect', kind: 'tool',
      safeArgs: ['route', 'method', 'params'], result: 'cerebellum_plan' },
    bba_cerebellum_review: { label: '源码风险复核', group: 'collect', kind: 'tool',
      safeArgs: ['focus'], result: 'cerebellum_review' },
    bba_cerebellum_scan_workspace: { label: '项目白盒快扫', group: 'collect', kind: 'tool',
      safeArgs: ['subdir', 'max_files', 'focus'], result: 'cerebellum_scan' },
    bba_export_pdf_report: { label: '生成 PDF 报告', group: 'collect', kind: 'tool',
      safeArgs: ['title', 'target', 'filename'], result: 'pdf_report' },
    bba_browser_open: { label: '打开侧边浏览器', group: 'control', kind: 'control',
      safeArgs: ['url'], result: 'unknown' },
    bba_browser_inspect: { label: '查看页面元素与风险初筛', group: 'collect', kind: 'tool',
      safeArgs: [], result: 'browser_inspect' },
    bba_browser_click: { label: '点击页面按钮', group: 'control', kind: 'control',
      safeArgs: ['text', 'selector'], result: 'unknown' },
    bba_browser_fill: { label: '填写页面表单', group: 'control', kind: 'control',
      safeArgs: ['selector', 'placeholder'], result: 'unknown' },
    bba_browser_vision: { label: '页面截图视觉分析', group: 'collect', kind: 'tool',
      safeArgs: ['question'], result: 'browser_vision' },
    bba_logic_race_check: { label: '并发竞态/重放检测 (L10/L15)', group: 'control', kind: 'control',
      safeArgs: ['url', 'method', 'concurrency'], result: 'logic_race' },
    bba_logic_idor_check: { label: '双账号越权隔离检测 (L11)', group: 'control', kind: 'control',
      safeArgs: ['url', 'method'], result: 'logic_idor' },
    // Kernel-native tools.
    think: { label: '思考', group: 'other', kind: 'think', safeArgs: [], result: 'unknown' },
    run_command: { label: '运行命令', group: 'other', kind: 'shell', safeArgs: ['command'], result: 'unknown' },
    pwsh: { label: '运行命令', group: 'other', kind: 'shell', safeArgs: ['command'], result: 'unknown' },
    bash: { label: '运行命令', group: 'other', kind: 'shell', safeArgs: ['command'], result: 'unknown' },
    read: { label: '读取', group: 'other', kind: 'read', safeArgs: ['path'], result: 'unknown' },
    write: { label: '写入', group: 'other', kind: 'edit', safeArgs: ['path'], result: 'unknown' },
    edit: { label: '编辑', group: 'other', kind: 'edit', safeArgs: ['path'], result: 'unknown' },
    glob: { label: '查找文件', group: 'other', kind: 'tool', safeArgs: ['pattern'], result: 'unknown' },
    grep: { label: '搜索内容', group: 'other', kind: 'tool', safeArgs: ['pattern'], result: 'unknown' },
  },
  // 只用于填表单；不会自动发起连接，也不会替用户保存密钥。
  presets: [
    { label: '默认分析服务', role: 'brain', baseUrl: 'http://112.111.7.91:7980/deepseek/v1' },
    { label: '本机默认服务', role: 'brain', baseUrl: 'http://127.0.0.1:8861/v1' },
  ],
  dualBrain: {
    brain: {
      roleLabel: '主分析引擎',
      defaultName: 'DeepSeek-V4-Flash-0731',
      defaultUrl: 'http://112.111.7.91:7980/deepseek/v1',
    },
    cerebellum: {
      roleLabel: '代码复核引擎',
      defaultName: 'RJ_Model',
      defaultUrl: 'http://112.111.7.91:7980/RJ_Model/v1',
    },
  },
  shortcuts: {
    palette: 'Ctrl+K',
    panel: 'Ctrl+Shift+E',
    trace: 'Ctrl+Shift+T',
  },
  starters: [
    {
      title: '帮我渗透 xxxxx 网站',
      text: '帮我渗透测试 https://xxxxx ，自动侦察暴露面、端口服务、登录与业务逻辑越权、SQL 注入 / XSS / SSRF 等风险，并给出验证证据。',
    },
    {
      title: '帮我分析这套框架 xxxx 有没有 CVE 漏洞',
      text: '帮我分析这套框架 xxxx（如 WordPress 5.7.2 / Tomcat 9.0 / Spring Boot）及第三方组件是否存在已知 CVE 漏洞，给出影响范围与可验证路径。',
    },
    {
      title: '帮我逆向分析这款软件',
      text: '帮我逆向分析这款软件（或审计当前项目源码），排查硬编码凭据、危险函数、反序列化、认证绕过与业务逻辑漏洞。',
    },
    {
      title: '帮我用侧边浏览器排查越权 / 竞态',
      text: '帮我用右侧安全浏览器打开目标系统，完成登录态交互并排查 IDOR 越权与并发竞态漏洞，最后导出正式 PDF 报告。',
    },
  ],
});
