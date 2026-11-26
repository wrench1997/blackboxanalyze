'use strict';

const REDACTED = '[redacted]';
const HIDDEN = '[custom header value hidden]';
const SENSITIVE_HEADER = /(?:authorization|cookie|token|secret|password|passwd|credential|session|api[-_]?key|csrf|jwt|signature)/i;
const RESPONSE_SHAPE_SCHEMA = 'bba-http-response-shape-v1';
const REQUEST_SHAPE_SCHEMA_V1 = 'bba-http-request-shape-v1';
const REQUEST_SHAPE_SCHEMA = 'bba-http-request-shape-v2';
const MAX_REQUEST_BODY_BYTES = 32768;
const MAX_REQUEST_PARAMETERS = 32;
const MAX_JSON_DEPTH = 64;
const JSON_NUMBER = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y;
const REQUEST_MEDIA_TYPES = new Set(['urlencoded', 'multipart', 'json', 'text', 'binary', 'other', 'unknown']);
const REQUEST_BODY_SHAPES = new Set([
  'empty', 'urlencoded_pairs', 'json_object', 'json_array', 'json_scalar',
  'multipart_parts', 'opaque', 'not_observed',
]);
const REQUEST_COUNT_BUCKETS = new Set(['0', '1', '2-3', '4-7', '8-15', '16+', 'unknown', 'not_observed']);
const REQUEST_LENGTH_BUCKETS = new Set([
  '0-255', '256-1023', '1024-4095', '4096-16383', '16384+', 'unknown', 'not_observed',
]);
const REQUEST_ENCODINGS = new Set([
  'none', 'url_percent', 'form_urlencoded', 'json_utf8', 'multipart', 'mixed', 'unknown', 'not_observed',
]);
const REQUEST_CHARSETS = new Set(['utf8', 'legacy', 'other', 'unknown', 'not_observed']);
const PARAMETER_PROJECTION_STATES = new Set(['observed', 'partial', 'not_observed']);
const PARAMETER_PLACEMENTS = new Set(['query', 'body']);
const PARAMETER_ROLES = new Set([
  'security_token_hint', 'credential_hint', 'account_identifier_hint', 'contact_hint',
  'query_text_hint', 'filter_choice_hint', 'sort_direction_hint', 'pagination_hint',
  'record_identifier_hint', 'form_field', 'json_field', 'json_value', 'query_parameter', 'unknown',
]);
const PARAMETER_NAME_SHAPES = new Set(['empty', 'alpha', 'word_mixed', 'mixed', 'not_observed']);
const PARAMETER_VALUE_TYPES = new Set([
  'empty', 'numeric', 'alpha', 'word_mixed', 'mixed', 'boolean', 'null', 'object', 'array', 'not_observed',
]);
const TRANSPORT_ERROR_CLASSES = new Set(['name_resolution', 'connection', 'timeout', 'tls', 'blocked', 'aborted', 'other']);

const SAFE_REQUEST_HEADERS = new Set([
  'accept', 'accept-encoding', 'accept-language', 'cache-control', 'connection',
  'content-length', 'content-type', 'dnt', 'host', 'if-modified-since',
  'if-none-match', 'if-range', 'origin', 'pragma', 'range', 'referer',
  'upgrade-insecure-requests', 'user-agent', 'x-requested-with',
  'sec-fetch-dest', 'sec-fetch-mode', 'sec-fetch-site', 'sec-fetch-user',
  'sec-ch-ua', 'sec-ch-ua-mobile', 'sec-ch-ua-platform',
]);

const SAFE_RESPONSE_HEADERS = new Set([
  'allow', 'cache-control', 'content-length', 'content-location', 'content-type',
  'content-security-policy', 'cross-origin-embedder-policy',
  'cross-origin-opener-policy', 'cross-origin-resource-policy', 'etag',
  'last-modified', 'location', 'permissions-policy', 'referrer-policy',
  'server', 'strict-transport-security', 'vary', 'x-content-type-options',
  'x-frame-options',
]);

function redactURL(value, base) {
  try {
    const url = base ? new URL(value, base) : new URL(value);
    url.username = '';
    url.password = '';
    const keys = [...url.searchParams.keys()];
    url.search = '';
    for (const key of keys) url.searchParams.append(key, REDACTED);
    url.hash = '';
    return url.href;
  } catch {
    return '[invalid URL]';
  }
}

function headerEntries(headers) {
  if (!headers || typeof headers !== 'object') return [];
  if (Array.isArray(headers)) return headers
    .filter(row => row && typeof row === 'object')
    .map(row => [row.name, row.value]);
  return Object.entries(headers);
}

function cleanValue(value) {
  return String(value ?? '').replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, 320);
}

function sanitizeHeaders(headers, direction, baseURL) {
  const safe = direction === 'response' ? SAFE_RESPONSE_HEADERS : SAFE_REQUEST_HEADERS;
  return headerEntries(headers).filter(([rawName]) =>
    String(rawName ?? '').toLowerCase() !== 'x-bba-runtime-trace-correlation').slice(0, 80).map(([rawName, rawValue]) => {
    const name = cleanValue(rawName).slice(0, 128);
    const normalized = name.toLowerCase();
    const values = Array.isArray(rawValue) ? rawValue : [rawValue];
    let value;
    if (SENSITIVE_HEADER.test(normalized)) value = REDACTED;
    else if (!safe.has(normalized)) value = HIDDEN;
    else if (['referer', 'location', 'content-location'].includes(normalized)) {
      value = values.map(item => redactURL(cleanValue(item), baseURL)).join(', ').slice(0, 640);
    } else value = values.map(cleanValue).join(', ').slice(0, 640);
    return { name, value };
  }).filter(row => row.name);
}

function contentTypeClass(value) {
  if (typeof value !== 'string' || value.length > 128) return 'unknown';
  const mediaType = value.split(';', 1)[0].trim().toLowerCase();
  if (!/^[a-z0-9!#$&^_.+-]+\/[a-z0-9!#$&^_.+-]+$/.test(mediaType)) return 'unknown';
  if (mediaType === 'text/html' || mediaType === 'application/xhtml+xml') return 'html';
  if (mediaType === 'application/json' || mediaType === 'text/json' || mediaType.endsWith('+json')) return 'json';
  if (/^(?:application|text)\/(?:x-)?(?:java|ecma)script$/.test(mediaType) ||
      mediaType === 'application/x-javascript') return 'javascript';
  if (mediaType === 'text/css') return 'css';
  if (mediaType.startsWith('image/')) return 'image';
  if (mediaType === 'text/xml' || mediaType === 'application/xml' || mediaType.endsWith('+xml')) return 'xml';
  if (mediaType.startsWith('font/') || /\/(?:x-)?font-|\/(?:woff|woff2|ttf|otf)$/.test(mediaType)) return 'font';
  if (mediaType.startsWith('audio/') || mediaType.startsWith('video/')) return 'media';
  if (mediaType === 'application/pdf') return 'document';
  return 'other';
}

function declaredLengthBucket(headers) {
  const values = headerEntries(headers)
    .filter(([name]) => String(name ?? '').toLowerCase() === 'content-length')
    .flatMap(([, value]) => Array.isArray(value) ? value : [value]);
  if (!values.length) return 'not_observed';
  if (values.length !== 1) return 'unknown';
  const raw = String(values[0] ?? '').trim();
  if (!/^(?:0|[1-9][0-9]{0,15})$/.test(raw)) return 'unknown';
  const length = Number(raw);
  if (!Number.isSafeInteger(length)) return 'unknown';
  if (length <= 255) return '0-255';
  if (length <= 1023) return '256-1023';
  if (length <= 4095) return '1024-4095';
  if (length <= 16383) return '4096-16383';
  return '16384+';
}

function contentTypeFromHeaders(headers) {
  const values = headerEntries(headers)
    .filter(([name]) => String(name ?? '').toLowerCase() === 'content-type')
    .flatMap(([, value]) => Array.isArray(value) ? value : [value]);
  return values.length === 1 && typeof values[0] === 'string' ? values[0] : '';
}

function requestMediaTypeClass(value) {
  if (typeof value !== 'string' || value.length > 256) return 'unknown';
  const mediaType = value.split(';', 1)[0].trim().toLowerCase();
  if (!/^[a-z0-9!#$&^_.+-]+\/[a-z0-9!#$&^_.+-]+$/.test(mediaType)) return 'unknown';
  if (mediaType === 'application/x-www-form-urlencoded') return 'urlencoded';
  if (mediaType === 'multipart/form-data') return 'multipart';
  if (mediaType === 'application/json' || mediaType === 'text/json' || mediaType.endsWith('+json')) return 'json';
  if (mediaType.startsWith('text/')) return 'text';
  if (mediaType === 'application/octet-stream') return 'binary';
  return 'other';
}

function requestCountBucket(value) {
  if (!Number.isSafeInteger(value) || value < 0) return 'unknown';
  if (value === 0) return '0';
  if (value === 1) return '1';
  if (value <= 3) return '2-3';
  if (value <= 7) return '4-7';
  if (value <= 15) return '8-15';
  return '16+';
}

function requestLengthBucket(value) {
  if (!Number.isSafeInteger(value) || value < 0) return 'unknown';
  if (value <= 255) return '0-255';
  if (value <= 1023) return '256-1023';
  if (value <= 4095) return '1024-4095';
  if (value <= 16383) return '4096-16383';
  return '16384+';
}

function sanitizeRequestShape(value) {
  const invalid = { schema: value?.schema === REQUEST_SHAPE_SCHEMA_V1
    ? REQUEST_SHAPE_SCHEMA_V1 : REQUEST_SHAPE_SCHEMA, state: 'invalid' };
  if (!value || typeof value !== 'object' || Array.isArray(value)) return invalid;
  const base = [
    'schema', 'state', 'media_type_class', 'body_shape', 'item_count_bucket', 'body_length_bucket',
  ];
  const v1 = value.schema === REQUEST_SHAPE_SCHEMA_V1;
  const required = v1 ? base : [...base, 'encoding_chain', 'charset_class',
    'parameter_projection_state', 'parameters_truncated', 'parameters'];
  if (Object.keys(value).length !== required.length || required.some(key => !Object.hasOwn(value, key)) ||
      (!v1 && value.schema !== REQUEST_SHAPE_SCHEMA) || !['observed', 'not_observed'].includes(value.state) ||
      !REQUEST_MEDIA_TYPES.has(value.media_type_class) || !REQUEST_BODY_SHAPES.has(value.body_shape) ||
      !REQUEST_COUNT_BUCKETS.has(value.item_count_bucket) || !REQUEST_LENGTH_BUCKETS.has(value.body_length_bucket)) {
    return invalid;
  }
  if (value.state === 'not_observed' && (value.body_shape !== 'not_observed' ||
      value.item_count_bucket !== 'not_observed' || value.body_length_bucket !== 'not_observed')) return invalid;
  if (value.state === 'observed' && value.body_shape === 'not_observed') return invalid;
  if ((value.body_shape === 'urlencoded_pairs' && value.media_type_class !== 'urlencoded') ||
      (['json_object', 'json_array', 'json_scalar'].includes(value.body_shape) && value.media_type_class !== 'json') ||
      (value.body_shape === 'multipart_parts' && value.media_type_class !== 'multipart')) return invalid;
  if (value.body_shape === 'empty' && (value.item_count_bucket !== '0' || value.body_length_bucket !== '0-255')) return invalid;
  if (['urlencoded_pairs', 'json_object', 'json_array'].includes(value.body_shape) &&
      ['unknown', 'not_observed'].includes(value.item_count_bucket)) return invalid;
  if (v1) return Object.fromEntries(base.map(key => [key, value[key]]));

  if (!REQUEST_ENCODINGS.has(value.encoding_chain) || !REQUEST_CHARSETS.has(value.charset_class) ||
      !PARAMETER_PROJECTION_STATES.has(value.parameter_projection_state) ||
      typeof value.parameters_truncated !== 'boolean' || !Array.isArray(value.parameters) ||
      value.parameters.length > MAX_REQUEST_PARAMETERS) return invalid;
  if ((value.parameter_projection_state === 'not_observed' &&
       (value.parameters.length !== 0 || value.parameters_truncated)) ||
      (value.parameters_truncated && value.parameter_projection_state !== 'partial') ||
      (value.parameter_projection_state === 'observed' && value.parameters_truncated)) return invalid;
  const orderByPlacement = { query: 0, body: 0 };
  const parameters = [];
  for (const item of value.parameters) {
    const fields = ['placement', 'role', 'name_shape', 'value_type', 'presence', 'order'];
    if (!item || typeof item !== 'object' || Array.isArray(item) ||
        Object.keys(item).length !== fields.length || fields.some(key => !Object.hasOwn(item, key)) ||
        !PARAMETER_PLACEMENTS.has(item.placement) || !PARAMETER_ROLES.has(item.role) ||
        !PARAMETER_NAME_SHAPES.has(item.name_shape) || !PARAMETER_VALUE_TYPES.has(item.value_type) ||
        item.presence !== 'present' || !Number.isSafeInteger(item.order) || item.order < 1 ||
        item.order !== orderByPlacement[item.placement] + 1) return invalid;
    orderByPlacement[item.placement] = item.order;
    parameters.push(Object.fromEntries(fields.map(key => [key, item[key]])));
  }
  if ((value.encoding_chain === 'form_urlencoded' &&
       (value.media_type_class !== 'urlencoded' || !['urlencoded_pairs', 'opaque'].includes(value.body_shape))) ||
      (value.encoding_chain === 'json_utf8' &&
       (value.media_type_class !== 'json' || !['json_object', 'json_array', 'json_scalar'].includes(value.body_shape))) ||
      (value.encoding_chain === 'multipart' &&
       (value.media_type_class !== 'multipart' || !['multipart_parts', 'opaque'].includes(value.body_shape))) ||
      (value.encoding_chain === 'url_percent' && !parameters.some(item => item.placement === 'query'))) return invalid;
  return { ...Object.fromEntries(base.map(key => [key, value[key]])),
    encoding_chain: value.encoding_chain, charset_class: value.charset_class,
    parameter_projection_state: value.parameter_projection_state,
    parameters_truncated: value.parameters_truncated, parameters };
}

function parameterNameShape(name) {
  if (!name) return 'empty';
  if (/^[A-Za-z]+$/.test(name)) return 'alpha';
  if (/^[A-Za-z0-9_.-]+$/.test(name)) return 'word_mixed';
  return 'mixed';
}

function parameterRole(name, fallback) {
  const words = String(name ?? '').replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  const joined = words.join('');
  if (words.some(word => ['csrf', 'xsrf', 'nonce'].includes(word)) ||
      joined.includes('authenticitytoken') || words.includes('token')) return 'security_token_hint';
  if (words.some(word => ['password', 'passwd', 'passphrase', 'secret', 'credential'].includes(word))) return 'credential_hint';
  if (words.some(word => ['username', 'login', 'account'].includes(word))) return 'account_identifier_hint';
  if (words.some(word => ['email', 'phone', 'telephone', 'mobile'].includes(word))) return 'contact_hint';
  if (words.some(word => ['search', 'query', 'keyword', 'term'].includes(word)) || words.includes('q')) return 'query_text_hint';
  if (words.some(word => ['filter', 'status', 'category', 'state'].includes(word))) return 'filter_choice_hint';
  if (words.some(word => ['sort', 'order', 'direction', 'orderby'].includes(word))) return 'sort_direction_hint';
  if (words.some(word => ['cursor', 'offset', 'limit', 'page', 'perpage'].includes(word))) return 'pagination_hint';
  if (words.includes('uuid') || words.includes('recordid') || words.includes('profileid') ||
      (words.includes('id') && words.length > 1)) return 'record_identifier_hint';
  return fallback;
}

function stringValueType(value) {
  if (value === '') return 'empty';
  if (/^[0-9]+$/.test(value)) return 'numeric';
  if (/^[A-Za-z]+$/.test(value)) return 'alpha';
  if (/^[A-Za-z0-9_.-]+$/.test(value)) return 'word_mixed';
  return 'mixed';
}

function jsonValueType(value) {
  if (value === null) return 'null';
  if (typeof value === 'boolean') return 'boolean';
  if (typeof value === 'number') return 'numeric';
  if (typeof value === 'string') return stringValueType(value);
  if (Array.isArray(value)) return 'array';
  if (typeof value === 'object') return 'object';
  return 'not_observed';
}

function projectedParameter(name, valueType, placement, order, fallback) {
  return {
    placement,
    role: name === null ? fallback : parameterRole(name, fallback),
    name_shape: name === null ? 'not_observed' : parameterNameShape(name),
    value_type: valueType,
    presence: 'present',
    order,
  };
}

function validPercentEscapes(value) {
  return !/%(?![0-9a-f]{2})/i.test(value);
}

function assertUniqueJsonObjectKeys(text) {
  let offset = 0;
  const skipWhitespace = () => {
    while (offset < text.length && /[\t\n\r ]/.test(text[offset])) offset += 1;
  };
  const readString = () => {
    if (text[offset] !== '"') throw new Error('invalid_json_string');
    const start = offset++;
    let escaped = false;
    while (offset < text.length) {
      const char = text[offset++];
      if (escaped) { escaped = false; continue; }
      if (char === '\\') { escaped = true; continue; }
      if (char === '"') return JSON.parse(text.slice(start, offset));
    }
    throw new Error('invalid_json_string');
  };
  const parseValue = (depth) => {
    if (depth > MAX_JSON_DEPTH) throw new Error('json_depth_exceeded');
    skipWhitespace();
    const char = text[offset];
    if (char === '"') { readString(); return; }
    if (char === '{') {
      offset += 1;
      skipWhitespace();
      if (text[offset] === '}') { offset += 1; return; }
      const keys = new Set();
      while (offset < text.length) {
        skipWhitespace();
        const key = readString();
        if (keys.has(key)) throw new Error('duplicate_json_key');
        keys.add(key);
        skipWhitespace();
        if (text[offset] !== ':') throw new Error('invalid_json_object');
        offset += 1;
        parseValue(depth + 1);
        skipWhitespace();
        if (text[offset] === '}') { offset += 1; return; }
        if (text[offset] !== ',') throw new Error('invalid_json_object');
        offset += 1;
      }
      throw new Error('invalid_json_object');
    }
    if (char === '[') {
      offset += 1;
      skipWhitespace();
      if (text[offset] === ']') { offset += 1; return; }
      while (offset < text.length) {
        parseValue(depth + 1);
        skipWhitespace();
        if (text[offset] === ']') { offset += 1; return; }
        if (text[offset] !== ',') throw new Error('invalid_json_array');
        offset += 1;
      }
      throw new Error('invalid_json_array');
    }
    for (const literal of ['true', 'false', 'null']) {
      if (text.startsWith(literal, offset)) { offset += literal.length; return; }
    }
    JSON_NUMBER.lastIndex = offset;
    const number = JSON_NUMBER.exec(text);
    if (number) { offset = JSON_NUMBER.lastIndex; return; }
    throw new Error('invalid_json_value');
  };

  parseValue(0);
  skipWhitespace();
  if (offset !== text.length) throw new Error('invalid_json_trailing_data');
}

function queryProjection(rawURL) {
  if (typeof rawURL !== 'string' || rawURL.length > 16384) {
    return { state: 'not_observed', count: null, parameters: [], truncated: false };
  }
  try {
    const url = new URL(rawURL);
    const query = url.search.slice(1);
    if (query.length > 4096 || !validPercentEscapes(query)) {
      return { state: 'not_observed', count: null, parameters: [], truncated: false };
    }
    const parameters = [];
    let count = 0;
    for (const [name, value] of url.searchParams) {
      count += 1;
      if (parameters.length < MAX_REQUEST_PARAMETERS) {
        parameters.push(projectedParameter(name, stringValueType(value), 'query',
          parameters.length + 1, 'query_parameter'));
      }
    }
    return { state: count > MAX_REQUEST_PARAMETERS ? 'partial' : 'observed', count,
      parameters, truncated: count > MAX_REQUEST_PARAMETERS };
  } catch {
    return { state: 'not_observed', count: null, parameters: [], truncated: false };
  }
}

function charsetClassFromContentType(value) {
  if (typeof value !== 'string' || value.length > 256) return 'unknown';
  const matches = [...value.matchAll(/(?:^|;)\s*charset\s*=\s*["']?([a-z0-9._-]{1,40})["']?\s*(?=;|$)/gi)];
  if (matches.length !== 1) return 'unknown';
  const charset = matches[0][1].toLowerCase();
  if (charset === 'utf-8' || charset === 'utf8') return 'utf8';
  if (['windows-1252', 'iso-8859-1', 'latin1'].includes(charset)) return 'legacy';
  return 'other';
}

function bodyProjection(mediaTypeClass, body) {
  if (mediaTypeClass === 'urlencoded') {
    let text;
    try { text = new TextDecoder('utf-8', { fatal: true }).decode(body); }
    catch { return { shape: 'opaque', count: 'unknown', parameters: [], state: 'not_observed', encoding: 'unknown' }; }
    if (!validPercentEscapes(text)) {
      return { shape: 'opaque', count: 'unknown', parameters: [], state: 'not_observed', encoding: 'form_urlencoded' };
    }
    const values = [...new URLSearchParams(text)];
    const parameters = values.slice(0, MAX_REQUEST_PARAMETERS).map(([name, value], index) =>
      projectedParameter(name, stringValueType(value), 'body', index + 1, 'form_field'));
    return { shape: 'urlencoded_pairs', count: requestCountBucket(values.length), parameters,
      state: values.length > MAX_REQUEST_PARAMETERS ? 'partial' : 'observed',
      truncated: values.length > MAX_REQUEST_PARAMETERS, encoding: 'form_urlencoded' };
  }
  if (mediaTypeClass === 'json') {
    let parsed;
    try {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(body);
      assertUniqueJsonObjectKeys(text);
      parsed = JSON.parse(text);
    }
    catch { return { shape: 'opaque', count: 'unknown', parameters: [], state: 'not_observed', encoding: 'unknown' }; }
    let shape = 'json_scalar';
    let entries = [];
    if (Array.isArray(parsed)) {
      shape = 'json_array';
      entries = parsed.map(value => [null, value]);
    } else if (parsed !== null && typeof parsed === 'object') {
      shape = 'json_object';
      entries = Object.entries(parsed);
    } else {
      entries = [[null, parsed]];
    }
    const parameters = entries.slice(0, MAX_REQUEST_PARAMETERS).map(([name, value], index) =>
      projectedParameter(name, jsonValueType(value), 'body', index + 1,
        name === null ? 'json_value' : 'json_field'));
    return { shape, count: shape === 'json_scalar' ? 'unknown' : requestCountBucket(entries.length),
      parameters, state: entries.length > MAX_REQUEST_PARAMETERS ? 'partial' : 'observed',
      truncated: entries.length > MAX_REQUEST_PARAMETERS, encoding: 'json_utf8' };
  }
  if (mediaTypeClass === 'multipart') {
    return { shape: 'multipart_parts', count: 'unknown', parameters: [], state: 'not_observed',
      truncated: false, encoding: 'multipart' };
  }
  return { shape: 'opaque', count: 'unknown', parameters: [], state: 'not_observed',
    truncated: false, encoding: 'unknown' };
}

function requestShapeForTaskObservation(details, requestHeaders) {
  const rawContentType = contentTypeFromHeaders(requestHeaders);
  const mediaTypeClass = requestMediaTypeClass(rawContentType);
  const charset = charsetClassFromContentType(rawContentType);
  const query = queryProjection(details?.url);
  const uploadData = details?.uploadData;
  let state = 'not_observed';
  let bodyShape = 'not_observed';
  let itemCount = 'not_observed';
  let bodyLength = 'not_observed';
  let bodyParameters = [];
  let bodyParameterState = 'not_observed';
  let bodyParametersTruncated = false;
  let bodyEncoding = 'not_observed';
  if (Array.isArray(uploadData) && uploadData.length === 0) {
    state = 'observed'; bodyShape = 'empty'; itemCount = '0'; bodyLength = '0-255';
    bodyParameters = []; bodyParameterState = 'observed'; bodyEncoding = 'none';
  } else if (Array.isArray(uploadData)) {
    state = 'observed';
    let totalLength = 0;
    let unsupportedPart = uploadData.length > 64;
    const byteParts = [];
    if (!unsupportedPart) {
      for (const part of uploadData) {
        const bytes = part && (Buffer.isBuffer(part.bytes) || part.bytes instanceof Uint8Array)
          ? part.bytes : null;
        if (!bytes) { unsupportedPart = true; continue; }
        totalLength += bytes.byteLength;
        if (!Number.isSafeInteger(totalLength)) { unsupportedPart = true; break; }
        if (totalLength <= MAX_REQUEST_BODY_BYTES) byteParts.push(Buffer.from(bytes));
      }
    }

    const declaredLength = declaredLengthBucket(requestHeaders);
    bodyLength = unsupportedPart
      ? (declaredLength === 'not_observed' ? 'not_observed' : declaredLength)
      : requestLengthBucket(totalLength);
    if (unsupportedPart) {
      bodyShape = mediaTypeClass === 'multipart' ? 'multipart_parts' : 'opaque';
      itemCount = 'unknown'; bodyEncoding = mediaTypeClass === 'multipart' ? 'multipart' :
        mediaTypeClass === 'urlencoded' ? 'form_urlencoded' : 'unknown';
    } else if (totalLength > MAX_REQUEST_BODY_BYTES) {
      bodyShape = 'opaque'; itemCount = 'unknown';
      bodyEncoding = mediaTypeClass === 'urlencoded' ? 'form_urlencoded'
        : mediaTypeClass === 'multipart' ? 'multipart' : 'unknown';
    } else if (totalLength === 0) {
      bodyShape = 'empty'; itemCount = '0'; bodyLength = '0-255';
      bodyParameters = []; bodyParameterState = 'observed'; bodyEncoding = 'none';
    } else {
      const projected = bodyProjection(mediaTypeClass, Buffer.concat(byteParts, totalLength));
      bodyShape = projected.shape; itemCount = projected.count; bodyParameters = projected.parameters;
      bodyParameterState = projected.state; bodyParametersTruncated = projected.truncated === true;
      bodyEncoding = projected.encoding;
    }
  }

  if (!Array.isArray(uploadData)) {
    bodyShape = 'not_observed'; itemCount = 'not_observed'; bodyLength = 'not_observed';
  }
  const combined = [...query.parameters, ...bodyParameters];
  const parameters = combined.slice(0, MAX_REQUEST_PARAMETERS);
  const truncated = query.truncated || bodyParametersTruncated || combined.length > MAX_REQUEST_PARAMETERS;
  const parameterState = query.state === 'not_observed' && bodyParameterState === 'not_observed'
    ? 'not_observed' : truncated || query.state !== 'observed' || bodyParameterState !== 'observed'
      ? 'partial' : 'observed';
  const hasQuery = query.count !== null && query.count > 0;
  const hasKnownBodyEncoding = ['form_urlencoded', 'json_utf8', 'multipart'].includes(bodyEncoding);
  let encoding = 'unknown';
  if (hasQuery && hasKnownBodyEncoding) encoding = 'mixed';
  else if (hasQuery) encoding = 'url_percent';
  else if (bodyEncoding !== 'not_observed') encoding = bodyEncoding;
  else if (state === 'observed' && bodyShape === 'empty') encoding = 'none';

  return sanitizeRequestShape({
    schema: REQUEST_SHAPE_SCHEMA, state, media_type_class: mediaTypeClass,
    body_shape: bodyShape, item_count_bucket: itemCount, body_length_bucket: bodyLength,
    encoding_chain: encoding, charset_class: charset,
    parameter_projection_state: parameterState,
    parameters_truncated: truncated, parameters,
  });
}

function transportErrorClass(value) {
  if (typeof value !== 'string' || !/^net::ERR_[A-Z0-9_]{1,56}$/.test(value)) return null;
  const error = value.slice('net::ERR_'.length);
  if (['NAME_NOT_RESOLVED', 'NAME_RESOLUTION_FAILED', 'DNS_SERVER_FAILED'].includes(error)) return 'name_resolution';
  if (error.startsWith('CERT_') || error.startsWith('SSL_')) return 'tls';
  if (error.startsWith('CONNECTION_')) return 'connection';
  if (error === 'TIMED_OUT') return 'timeout';
  if (['BLOCKED_BY_CLIENT', 'BLOCKED_BY_RESPONSE'].includes(error)) return 'blocked';
  if (error === 'ABORTED') return 'aborted';
  return 'other';
}

function responseShapeForTaskObservation(row, responseHeaders) {
  const observedStatuses = (Array.isArray(row?.redirects) ? row.redirects : [])
    .map(item => item?.status)
    .filter(status => Number.isInteger(status) && status >= 300 && status <= 399);
  const redirectCount = Number.isSafeInteger(row?.redirect_count) && row.redirect_count >= observedStatuses.length
    ? row.redirect_count : observedStatuses.length;
  const completed = Number.isInteger(row?.status) && row.status >= 100 && row.status <= 599;
  const state = completed ? 'observed' : redirectCount ? 'partial' : 'not_observed';
  const contentType = typeof row?.mime_type === 'string' && row.mime_type.trim()
    ? row.mime_type : contentTypeFromHeaders(responseHeaders);
  return {
    schema: RESPONSE_SHAPE_SCHEMA,
    state,
    content_type_class: state === 'observed' ? contentTypeClass(contentType) : 'not_observed',
    declared_length_bucket: state === 'observed' ? declaredLengthBucket(responseHeaders) : 'not_observed',
    redirect_count: state === 'not_observed' ? 0 : redirectCount,
    redirect_statuses: state === 'not_observed' ? [] : observedStatuses.slice(0, 10),
  };
}

function publicNetworkRecord(row) {
  const requestHeaders = sanitizeHeaders(row.request_headers, 'request', row.url);
  const responseHeaders = sanitizeHeaders(row.response_headers, 'response', row.url);
  const responseContentType = responseHeaders.find(header => header.name.toLowerCase() === 'content-type')?.value || '';
  const result = {
    id: String(row.id ?? ''),
    method: String(row.method ?? 'GET').toUpperCase().slice(0, 16),
    url: redactURL(row.url),
    type: String(row.type ?? 'other').slice(0, 40),
    status: typeof row.status === 'number' || typeof row.status === 'string' ? row.status : 'pending',
    time: typeof row.time === 'string' ? row.time : '',
    duration_ms: Number.isFinite(row.duration_ms) ? Math.max(0, Math.round(row.duration_ms)) : null,
    mime_type: String(row.mime_type || responseContentType).slice(0, 128),
    request_headers: requestHeaders,
    response_headers: responseHeaders,
    redirects: Array.isArray(row.redirects) ? row.redirects.slice(0, 10).map(redirect => ({
      status: typeof redirect?.status === 'number' ? redirect.status : null,
      url: redactURL(redirect?.url, row.url),
    })) : [],
  };
  if (row.request_shape && typeof row.request_shape === 'object') {
    result.request_shape = sanitizeRequestShape(row.request_shape);
  }
  const errorClass = transportErrorClass(row.status);
  if (errorClass && TRANSPORT_ERROR_CLASSES.has(errorClass)) result.transport_error_class = errorClass;
  return result;
}

module.exports = {
  HIDDEN, REDACTED, contentTypeClass, contentTypeFromHeaders, declaredLengthBucket,
  publicNetworkRecord, redactURL, requestShapeForTaskObservation, responseShapeForTaskObservation,
  sanitizeHeaders, sanitizeRequestShape, transportErrorClass,
};
