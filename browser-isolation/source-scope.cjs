'use strict';
const { validatePassiveWebScope, authorizedUrlInScope, scopePathIsExcluded } = require('../desktop/authorized-web-scope.cjs');

// This filters observations only. The caller must independently enforce the
// same scope and budget before the browser can reach a target.
function createSourceScopeAdmission(rawScope) {
  const scope = validatePassiveWebScope(rawScope);
  return value => {
    try {
      if (!authorizedUrlInScope(value, scope)) return false;
      const url = new URL(value);
      return !scopePathIsExcluded(url.pathname, scope.excluded_path_prefixes);
    } catch { return false; }
  };
}
module.exports = { createSourceScopeAdmission };
