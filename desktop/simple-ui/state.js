'use strict';
/**
 * 工作台的少量共享状态：连接、任务、忙碌、模型名。
 * 其他模块只通过 CustomEvent 或 BBAWorkbench 更新，避免每个视图各自猜状态。
 */
(function () {
  const state = {
    connected: false,
    busy: false,
    taskId: null,
    conversationId: null,
    target: '',
    model: '',
    statusText: '未连接',
    cerebellum: 'RJ_Model',
    cerebellumState: 'configured',
    cerebellumModels: [],
    agentMode: 'dual',
    kernel: '',
  };
  const $ = id => document.getElementById(id);

  function shortModel(name, fallback) {
    const raw = String(name || '').trim();
    if (!raw) return fallback;
    if (/deepseek/i.test(raw)) return 'DeepSeek';
    if (/rj[_-]?model|qwen/i.test(raw)) return 'RJ_Model';
    return raw.length > 22 ? raw.slice(0, 20) + '…' : raw;
  }

  function paint() {
    document.body.classList.toggle('connected', state.connected);
    const core = $('onboard-core');
    core?.classList.toggle('done', state.connected);
    if (core) core.querySelector('em').textContent = state.connected ? '已连接' : '未连接';

    const hasConversation = Boolean(state.taskId || state.conversationId);
    const task = $('onboard-task');
    task?.classList.toggle('done', hasConversation);
    if (task) task.querySelector('em').textContent = hasConversation ? '已打开' : '等待开始';

    const ask = $('onboard-ask');
    ask?.classList.toggle('done', hasConversation && state.connected);
    if (ask) ask.querySelector('em').textContent = state.busy ? '处理中' : hasConversation && state.connected ? '可以开始' : '等待开始';

    // 按智能体模式显示：ds-only 只显示主脑，rj-only 主脑位显示 RJ。
    const mode = state.agentMode || 'dual';
    const brainLabel = mode === 'rj-only'
      ? shortModel(state.cerebellum, 'RJ_Model')
      : shortModel(state.model, 'DeepSeek');
    const cerebellumLabel = mode === 'ds-only'
      ? '小脑未启用'
      : shortModel(state.cerebellum, 'RJ_Model');

    const pill = $('dual-brain-pill');
    if (pill) {
      pill.dataset.state = state.connected ? (state.busy ? 'busy' : 'connected') : 'offline';
      pill.title = `AI 模型：${state.model || '未配置'}（${state.statusText || (state.connected ? '已连接' : '未连接')}）\n点击打开模型设置`;
    }
    const brainEl = $('dual-brain-name');
    if (brainEl) brainEl.textContent = brainLabel;
    const cereEl = $('dual-cerebellum-name');
    if (cereEl) cereEl.textContent = cerebellumLabel;

    const composerPill = $('composer-brain-pill');
    if (composerPill) {
      composerPill.dataset.state = state.connected ? (state.busy ? 'busy' : 'connected') : 'offline';
      const labelEl = composerPill.querySelector('.brain-pill-text');
      if (labelEl) {
        labelEl.textContent = state.connected
          ? brainLabel
          : `${state.statusText || '未连接'} · ${brainLabel}`;
      }
    }

    const introBrain = $('intro-brain-model');
    if (introBrain) introBrain.textContent = brainLabel;
    const introCere = $('intro-cerebellum-model');
    if (introCere) introCere.textContent = cerebellumLabel;

    const footer = $('footer-model');
    if (footer) footer.textContent = state.model ? `模型 ${state.model}` : '模型未配置';
    const context = $('panel-context');
    if (context) {
      let host = '';
      if (state.target) {
        try { host = new URL(state.target).hostname; } catch { host = state.target; }
      }
      context.textContent = host || (state.taskId ? '已绑定任务' : state.conversationId ? '当前会话' : '新对话');
    }
  }

  window.addEventListener('bba-connection', event => {
    state.connected = Boolean(event.detail && event.detail.connected);
    state.model = event.detail && typeof event.detail.model === 'string' ? event.detail.model : state.model;
    paint();
  });
  window.addEventListener('bba-task-binding', event => {
    state.taskId = event.detail && typeof event.detail.id === 'string' ? event.detail.id : null;
    state.conversationId = null;
    state.target = event.detail && typeof event.detail.target === 'string' ? event.detail.target : '';
    paint();
  });
  window.addEventListener('bba-binding-cleared', () => { state.taskId = null; paint(); });
  window.addEventListener('bba-independent-context', event => {
    state.conversationId = typeof event.detail?.id === 'string' ? event.detail.id : null;
    paint();
  });
  window.addEventListener('bba-busy', event => { state.busy = Boolean(event.detail && event.detail.busy); paint(); });

  window.BBAWorkbench = {
    state,
    paint,
    setConnection(connected, model, statusText) {
      state.connected = Boolean(connected);
      if (typeof model === 'string') state.model = model;
      if (typeof statusText === 'string') state.statusText = statusText;
      paint();
    },
    setCerebellum(model, status = 'configured', models = []) {
      if (typeof model === 'string' && model) state.cerebellum = model;
      state.cerebellumState = status;
      if (Array.isArray(models)) state.cerebellumModels = models;
      paint();
    },
    setAgentMode(mode) {
      if (['ds-only', 'dual', 'rj-only'].includes(mode)) state.agentMode = mode;
      paint();
    },
  };
  window.addEventListener('DOMContentLoaded', paint);
})();
