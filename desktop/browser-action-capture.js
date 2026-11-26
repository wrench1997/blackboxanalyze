(() => {
  const publish = globalThis.__bbaRecordActionV1;
  if (typeof publish !== 'function' || globalThis.__bbaActionObserverInstalled) return;
  globalThis.__bbaActionObserverInstalled = true;

  const allowedRoles = new Set([
    'button', 'checkbox', 'combobox', 'form', 'link', 'listbox', 'menuitem',
    'option', 'radio', 'searchbox', 'switch', 'textbox', 'other'
  ]);
  const allowedTypes = new Set([
    'button', 'checkbox', 'color', 'date', 'datetime-local', 'email', 'file',
    'hidden', 'image', 'month', 'number', 'password', 'radio', 'range', 'reset',
    'search', 'submit', 'tel', 'text', 'time', 'url', 'week', 'select-one',
    'select-multiple', 'textarea', 'not_applicable', 'other'
  ]);
  const lastInput = new WeakMap();

  function tagOf(element) {
    const name = String(element?.localName || '').toLowerCase();
    return ['a', 'button', 'form', 'input', 'select', 'textarea', 'summary'].includes(name)
      ? name : 'other';
  }

  function roleOf(element, tag, type) {
    const explicit = String(element?.getAttribute?.('role') || '').trim().toLowerCase();
    if (explicit) return allowedRoles.has(explicit) ? explicit : 'other';
    if (tag === 'a') return 'link';
    if (tag === 'button' || type === 'button' || type === 'submit' || type === 'reset') return 'button';
    if (type === 'checkbox') return 'checkbox';
    if (type === 'radio') return 'radio';
    if (tag === 'select') return 'combobox';
    if (tag === 'input' || tag === 'textarea') return 'textbox';
    if (tag === 'form') return 'form';
    return 'other';
  }

  function inputKind(event) {
    const type = String(event.inputType || '').toLowerCase();
    if (type.startsWith('insert')) return 'insert';
    if (type.startsWith('delete')) return 'delete';
    if (type.startsWith('replace')) return 'replace';
    if (type.startsWith('history')) return 'history';
    if (type.startsWith('format')) return 'format';
    return event.type === 'input' ? 'other' : 'not_applicable';
  }

  function actionable(element) {
    if (!element || element.nodeType !== 1) return false;
    const tag = String(element.localName || '').toLowerCase();
    const role = String(element.getAttribute?.('role') || '').toLowerCase();
    return tag === 'a' || tag === 'button' || tag === 'input' || tag === 'select' ||
      tag === 'textarea' || tag === 'summary' || allowedRoles.has(role);
  }

  function onAction(event) {
    if (!event.isTrusted || !globalThis.top || globalThis.top !== globalThis) return;
    let target = event.target;
    if (event.type === 'click') {
      const path = typeof event.composedPath === 'function' ? event.composedPath() : [];
      target = path.find(actionable) || (actionable(target) ? target : null);
      if (!target) return;
    }
    if (!target || target.nodeType !== 1) return;
    if (event.type === 'input') {
      const now = performance.now();
      const previous = lastInput.get(target) || 0;
      if (now - previous < 250) return;
      lastInput.set(target, now);
    }

    const tag = tagOf(target);
    const rawType = String(target.type || (tag === 'select' ? target.multiple ? 'select-multiple' : 'select-one' :
      tag === 'textarea' ? 'textarea' : '')).toLowerCase();
    const type = allowedTypes.has(rawType) ? rawType : rawType ? 'other' : 'not_applicable';
    const form = tag === 'form' ? target : target.form || target.closest?.('form') || null;
    const method = form ? String(form.method || 'get').toLowerCase() : 'not_applicable';
    let sameOrigin = 'not_applicable';
    if (form) {
      try { sameOrigin = new URL(form.action || globalThis.location.href, globalThis.location.href).origin === globalThis.location.origin ? 'yes' : 'no'; }
      catch { sameOrigin = 'unknown'; }
    }
    const formControls = form ? Array.from(form.elements || []).slice(0, 256) : [];
    const controlCount = form ? Math.min(256, form.elements?.length || 0) : 0;
    const requiredCount = formControls.filter(control => control?.required === true).length;
    let state = 'not_applicable';
    if (type === 'password' || type === 'hidden' || !['input', 'select', 'textarea'].includes(tag)) {
      state = 'not_observed';
    } else if (type === 'checkbox' || type === 'radio') {
      state = target.checked ? 'checked' : 'unchecked';
    } else {
      state = String(target.value || '').length ? 'nonempty' : 'empty';
    }
    const role = roleOf(target, tag, type);
    const payload = {
      schema: 'bba-browser-action-v1',
      event_type: event.type,
      is_trusted: true,
      target_tag: tag,
      semantic_role: role,
      control_type: type,
      control_state: state,
      form_method: form ? (['get', 'post'].includes(method) ? method : method === 'dialog' ? 'dialog' : 'other') : 'not_applicable',
      form_control_count: controlCount,
      form_required_count: Math.min(controlCount, requiredCount),
      same_origin_form: sameOrigin,
      input_kind: inputKind(event)
    };
    try { publish(JSON.stringify(payload)); } catch {}
  }

  for (const type of ['click', 'input', 'change', 'submit']) {
    document.addEventListener(type, onAction, true);
  }
})();
