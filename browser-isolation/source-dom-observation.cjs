'use strict';
// Private in-memory DOM summary. This does not establish authorization or
// document identity; the session owner must check both before and after it.
async function readDomObservation(call, { availableSlots, usedBytes } = {}) {
  if (typeof call !== 'function' || !Number.isSafeInteger(availableSlots) || availableSlots < 0 || availableSlots > 32 ||
      !Number.isSafeInteger(usedBytes) || usedBytes < 0 || usedBytes > 8388608) throw Error('source_dom_configuration_invalid');
  const result = await call('Runtime.evaluate', { expression: `(() => {
    const elements = document.querySelectorAll('*');
    if (elements.length > 100000 || document.scripts.length > 10000) return null;
    let handlers = 0;
    for (const el of elements) for (const attr of el.attributes) if (/^on[a-z]+$/i.test(attr.name)) handlers++;
    const dom = { element_count: elements.length, form_count: document.forms.length,
      control_count: document.querySelectorAll('input,textarea,select,button').length,
      link_count: document.querySelectorAll('a[href]').length, script_element_count: document.scripts.length,
      inline_event_handler_count: handlers };
    const inline = []; let omitted = 0, chars = 0;
    for (const el of document.scripts) {
      if (el.hasAttribute('src')) continue;
      const source = el.textContent || '';
      if (inline.length >= 31 || source.length > 262144 || chars + source.length > 262144) { omitted++; continue; }
      inline.push(source); chars += source.length;
    }
    return { dom, inline, omitted };
  })()`, returnByValue: true });
  const value = result?.result?.value;
  if (result?.exceptionDetails || !value || !Array.isArray(value.inline) || !Number.isSafeInteger(value.omitted) || value.omitted < 0) throw Error('source_dom_incomplete');
  const inline = []; let total = usedBytes, omitted = value.omitted;
  for (const source of value.inline) {
    if (typeof source !== 'string') throw Error('source_dom_incomplete');
    const bytes = Buffer.byteLength(source, 'utf8');
    if (inline.length >= availableSlots || bytes > 1048576 || total + bytes > 8388608) { omitted++; continue; }
    inline.push(source); total += bytes;
  }
  return { dom: value.dom, inline, omitted };
}
module.exports = { readDomObservation };
