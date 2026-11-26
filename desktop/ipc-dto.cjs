'use strict';

class IpcDtoError extends TypeError {
  constructor(path, reason) {
    super(`ipc_dto_not_cloneable:${path}:${reason}`);
    this.name = 'IpcDtoError';
    this.code = 'ipc_dto_not_cloneable';
    this.fieldPath = path;
    this.reason = reason;
  }
}

function toIpcDto(value, root = '$') {
  const active = new WeakSet();
  let nodes = 0;

  function visit(item, path, depth) {
    nodes += 1;
    if (nodes > 200000) throw new IpcDtoError(path, 'node_limit');
    if (depth > 96) throw new IpcDtoError(path, 'depth_limit');

    if (item === null || typeof item === 'string' || typeof item === 'boolean') return item;
    if (typeof item === 'number') {
      if (!Number.isFinite(item)) throw new IpcDtoError(path, 'non_finite_number');
      return item;
    }
    if (item === undefined) return undefined;
    if (typeof item === 'function') throw new IpcDtoError(path, 'function');
    if (typeof item === 'symbol') throw new IpcDtoError(path, 'symbol');
    if (typeof item === 'bigint') throw new IpcDtoError(path, 'bigint');
    if (typeof item !== 'object') throw new IpcDtoError(path, typeof item);

    if (item instanceof Error) {
      const result = { name: String(item.name || 'Error'), message: String(item.message || '') };
      if (typeof item.code === 'string' && item.code.length <= 128) result.code = item.code;
      return result;
    }
    if (item instanceof Date) {
      if (!Number.isFinite(item.getTime())) throw new IpcDtoError(path, 'invalid_date');
      return item.toISOString();
    }
    if (Buffer.isBuffer(item) || ArrayBuffer.isView(item) || item instanceof ArrayBuffer)
      throw new IpcDtoError(path, 'binary_object');

    if (active.has(item)) throw new IpcDtoError(path, 'cycle');
    active.add(item);
    try {
      if (Array.isArray(item)) {
        return item.map((entry, index) => visit(entry, `${path}[${index}]`, depth + 1));
      }

      const prototype = Object.getPrototypeOf(item);
      if (prototype !== Object.prototype && prototype !== null)
        throw new IpcDtoError(path, 'non_plain_object');
      if (Object.getOwnPropertySymbols(item).length)
        throw new IpcDtoError(path, 'symbol_key');

      const result = {};
      for (const key of Object.keys(item)) {
        const descriptor = Object.getOwnPropertyDescriptor(item, key);
        if (!descriptor || !Object.hasOwn(descriptor, 'value'))
          throw new IpcDtoError(`${path}.${key}`, 'accessor');
        const converted = visit(descriptor.value, `${path}.${key}`, depth + 1);
        Object.defineProperty(result, key, { value: converted, enumerable: true, writable: true, configurable: true });
      }
      return result;
    } finally {
      active.delete(item);
    }
  }

  return visit(value, root, 0);
}

function ipcErrorDto(error) {
  const message = String(error?.message || error || '操作失败').slice(0, 512);
  const code = typeof error?.code === 'string' && /^[a-z0-9_:-]{1,128}$/i.test(error.code)
    ? error.code : 'workbench_action_failed';
  const result = { __workbenchIpcError: true, message, code };
  if (error?.code === 'ipc_dto_not_cloneable' && typeof error.fieldPath === 'string')
    result.field_path = error.fieldPath.slice(0, 256);
  return result;
}

module.exports = { IpcDtoError, toIpcDto, ipcErrorDto };
