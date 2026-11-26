'use strict';
/**
 * Offline TypeScript Compiler API extractor for package public APIs and call contracts.
 * 
 * Uses the local offline TypeScript package to extract:
 * - Public exported symbols (named exports, default export, module.exports)
 * - Function and method signatures (parameters, arity, callbacks)
 * - Class declarations and prototype method attachments
 * - Re-export chains across local files
 * 
 * Runs offline: no external network, no package execution.
 */

const fs = require('fs');
const path = require('path');

// Locate local offline typescript module
const TS_CANDIDATE_PATHS = [
  path.resolve(__dirname, '../../artifacts/pg584-behavior-dependencies-auto/820d3f568af16d51b01279fa306b26cc/node_modules/typescript'),
  path.resolve(__dirname, '../../artifacts/pg584-behavior-dependencies/node_modules/typescript'),
  path.resolve(__dirname, '../artifacts/pg584-behavior-dependencies-auto/820d3f568af16d51b01279fa306b26cc/node_modules/typescript'),
  path.resolve(__dirname, '../artifacts/pg584-behavior-dependencies/node_modules/typescript'),
  'typescript'
];

let ts = null;
for (const cand of TS_CANDIDATE_PATHS) {
  try {
    ts = require(cand);
    break;
  } catch (_) {}
}

if (!ts) {
  console.error(JSON.stringify({ error: 'typescript_module_not_found', candidates: TS_CANDIDATE_PATHS }));
  process.exit(1);
}

function resolveEntryFile(pkgDir) {
  const pkgJsonPath = path.join(pkgDir, 'package.json');
  let main = 'index.js';
  let source = null;
  if (fs.existsSync(pkgJsonPath)) {
    try {
      const manifest = JSON.parse(fs.readFileSync(pkgJsonPath, 'utf8'));
      source = manifest.source;
      main = manifest.main || manifest.module || 'index.js';
    } catch (_) {}
  }
  const candidates = [];
  if (source) {
    candidates.push(path.resolve(pkgDir, source));
    candidates.push(path.resolve(pkgDir, source + '.js'));
  }
  candidates.push(
    path.resolve(pkgDir, main),
    path.resolve(pkgDir, main + '.js'),
    path.resolve(pkgDir, main, 'index.js'),
    path.resolve(pkgDir, 'index.js'),
    path.resolve(pkgDir, 'lib/index.js'),
    path.resolve(pkgDir, 'src/index.js')
  );
  for (const c of candidates) {
    if (fs.existsSync(c) && fs.statSync(c).isFile()) {
      return c;
    }
  }
  return null;
}

function isCallbackParamName(name) {
  const lower = name.toLowerCase();
  return ['cb', 'callback', 'done', 'next', 'handler', 'fn'].includes(lower);
}

function extractParameters(paramNodes, sourceFile) {
  return paramNodes.map((param, index) => {
    const name = param.name ? param.name.getText(sourceFile) : `param_${index}`;
    const hasDefault = !!param.initializer;
    const isRest = !!param.dotDotDotToken;
    const isCallback = isCallbackParamName(name);
    return {
      index,
      name,
      has_default: hasDefault,
      is_rest: isRest,
      is_callback: isCallback,
    };
  });
}

function extractFunctionInfo(fnNode, sourceFile, relPath) {
  const params = extractParameters(fnNode.parameters || [], sourceFile);
  const requiredCount = params.filter(p => !p.has_default && !p.is_rest).length;
  const line = sourceFile ? sourceFile.getLineAndCharacterOfPosition(fnNode.getStart(sourceFile)).line + 1 : 1;
  return {
    is_function: true,
    is_class: false,
    arity: params.length,
    required_arity: requiredCount,
    parameters: params,
    has_callback: params.some(p => p.is_callback),
    defining_file: relPath,
    line,
  };
}

function extractClassInfo(classNode, sourceFile, relPath) {
  const methods = [];
  for (const member of classNode.members || []) {
    if (ts.isMethodDeclaration(member)) {
      const name = member.name ? member.name.getText(sourceFile) : 'anon_method';
      const fnInfo = extractFunctionInfo(member, sourceFile, relPath);
      methods.push({ name, ...fnInfo });
    }
  }
  const line = sourceFile ? sourceFile.getLineAndCharacterOfPosition(classNode.getStart(sourceFile)).line + 1 : 1;
  return {
    is_function: false,
    is_class: true,
    methods,
    defining_file: relPath,
    line,
  };
}

function resolveLocalRequire(reqPath, currentFilePath) {
  if (!reqPath || typeof reqPath !== 'string') return null;
  if (!reqPath.startsWith('.')) return null;
  const targetDir = path.dirname(currentFilePath);
  const resolvedBase = path.resolve(targetDir, reqPath);
  const candidates = [
    resolvedBase,
    resolvedBase + '.js',
    resolvedBase + '.ts',
    path.join(resolvedBase, 'index.js'),
    path.join(resolvedBase, 'index.ts'),
    path.join(resolvedBase, 'connect.js'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c) && fs.statSync(c).isFile() && !c.endsWith('.d.ts')) {
      return c;
    }
  }
  return null;
}

function extractRequireTarget(node, sourceFile) {
  let found = null;
  function walk(n) {
    if (found) return;
    if (ts.isCallExpression(n)) {
      const fnName = n.expression.getText(sourceFile);
      if ((fnName === 'require' || fnName.endsWith('.require')) && n.arguments.length > 0 && ts.isStringLiteral(n.arguments[0])) {
        found = n.arguments[0].text;
        return;
      }
    }
    ts.forEachChild(n, walk);
  }
  walk(node);
  return found;
}

function analyzePackage(pkgDir) {
  const entryFile = resolveEntryFile(pkgDir);
  if (!entryFile) {
    return { error: 'entry_file_not_found', pkgDir };
  }

  // Collect all JS/TS files in package (up to 64 files)
  const allFiles = [];
  function walk(dir) {
    if (allFiles.length >= 64) return;
    let entries = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch (_) {
      return;
    }
    for (const ent of entries) {
      if (['node_modules', '.git', 'test', 'tests', '__tests__', 'example', 'examples'].includes(ent.name)) continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.isFile()) {
        const ext = path.extname(ent.name).toLowerCase();
        if (['.js', '.cjs', '.mjs', '.ts', '.tsx'].includes(ext) && !ent.name.endsWith('.d.ts')) {
          allFiles.push(full);
        }
      }
    }
  }
  walk(pkgDir);

  const program = ts.createProgram(allFiles, {
    allowJs: true,
    checkJs: false,
    noEmit: true,
    target: ts.ScriptTarget.Latest,
  });

  const fileDataMap = new Map();
  const prototypeMethodsMap = new Map();

  // Pre-pass: collect declarations, imports/requires, and prototype attachments per file
  for (const file of allFiles) {
    const rel = path.relative(pkgDir, file).replace(/\\/g, '/');
    const sourceFile = program.getSourceFile(file);
    if (!sourceFile) continue;

    const declaredFunctions = new Map();
    const declaredClasses = new Map();
    const declaredObjects = new Map();
    const declaredVariables = new Map();
    const declaredAliases = new Set();
    const localRequires = new Map();

    function scanDeclarations(node) {
      if (ts.isFunctionDeclaration(node) && node.name) {
        declaredFunctions.set(node.name.text, {
          node,
          sourceFile,
          relPath: rel,
        });
      } else if (ts.isClassDeclaration(node) && node.name) {
        declaredClasses.set(node.name.text, {
          node,
          sourceFile,
          relPath: rel,
        });
      } else if (ts.isVariableDeclaration(node) && node.name && ts.isIdentifier(node.name)) {
        const varName = node.name.text;
        if (node.initializer) {
          declaredVariables.set(varName, {
            initializer: node.initializer,
            sourceFile,
            relPath: rel,
          });
          if (ts.isFunctionExpression(node.initializer) || ts.isArrowFunction(node.initializer)) {
            declaredFunctions.set(varName, {
              node: node.initializer,
              sourceFile,
              relPath: rel,
            });
          } else if (ts.isClassExpression(node.initializer)) {
            declaredClasses.set(varName, {
              node: node.initializer,
              sourceFile,
              relPath: rel,
            });
          } else if (ts.isObjectLiteralExpression(node.initializer)) {
            declaredObjects.set(varName, {
              node: node.initializer,
              sourceFile,
              relPath: rel,
            });
          }

          const initText = node.initializer.getText(sourceFile);
          if (initText === 'module.exports' || initText === 'exports') {
            declaredAliases.add(varName);
          } else if (ts.isBinaryExpression(node.initializer) && node.initializer.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
            let cur = node.initializer;
            let touchesExports = false;
            while (ts.isBinaryExpression(cur) && cur.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
              const lt = cur.left.getText(sourceFile);
              if (lt === 'module.exports' || lt === 'exports' || declaredAliases.has(lt)) {
                touchesExports = true;
              }
              cur = cur.right;
            }
            if (touchesExports) {
              declaredAliases.add(varName);
            }
          }

          const reqTarget = extractRequireTarget(node.initializer, sourceFile);
          if (reqTarget) {
            localRequires.set(varName, { module: reqTarget });
          }
        }
      } else if (ts.isImportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
        const mod = node.moduleSpecifier.text;
        if (node.importClause) {
          if (node.importClause.name) {
            localRequires.set(node.importClause.name.text, { module: mod, prop: 'default' });
          }
          if (node.importClause.namedBindings) {
            if (ts.isNamespaceImport(node.importClause.namedBindings)) {
              localRequires.set(node.importClause.namedBindings.name.text, { module: mod });
            } else if (ts.isNamedImports(node.importClause.namedBindings)) {
              for (const el of node.importClause.namedBindings.elements) {
                const localName = el.name.text;
                const origName = el.propertyName ? el.propertyName.text : localName;
                localRequires.set(localName, { module: mod, prop: origName });
              }
            }
          }
        }
      }

      if (ts.isCallExpression(node)) {
        let fn = node.expression;
        while (ts.isParenthesizedExpression(fn)) fn = fn.expression;
        if (ts.isFunctionExpression(fn) || ts.isArrowFunction(fn)) {
          const params = fn.parameters;
          for (let i = 0; i < params.length && i < node.arguments.length; i++) {
            const pName = params[i].name ? params[i].name.getText(sourceFile) : '';
            let arg = node.arguments[i];
            while (ts.isParenthesizedExpression(arg)) arg = arg.expression;
            if (pName) {
              if (ts.isFunctionExpression(arg) || ts.isArrowFunction(arg)) {
                declaredFunctions.set(pName, {
                  node: arg,
                  sourceFile,
                  relPath: rel,
                });
              } else if (ts.isIdentifier(arg)) {
                declaredVariables.set(pName, { initializer: arg, sourceFile, relPath: rel });
              }
            }
          }
        }
      }

      if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
        let cur = node;
        const targets = [];
        while (ts.isBinaryExpression(cur) && cur.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
          targets.push(cur.left);
          cur = cur.right;
        }
        const touchesExports = targets.some(t => {
          const txt = t.getText(sourceFile);
          return txt === 'module.exports' || txt === 'exports' || declaredAliases.has(txt);
        });
        if (touchesExports) {
          for (const t of targets) {
            if (ts.isIdentifier(t)) declaredAliases.add(t.text);
            else if (ts.isPropertyAccessExpression(t) && t.expression.getText(sourceFile) === 'global') {
              declaredAliases.add(t.name.text);
            }
          }
        }

        const leftText = node.left.getText(sourceFile);
        if (leftText.includes('.prototype.')) {
          const parts = leftText.split('.prototype.');
          const className = parts[0].trim();
          const methodName = parts[1].trim();
          let fnInfo = null;
          if (ts.isFunctionExpression(node.right) || ts.isArrowFunction(node.right)) {
            fnInfo = extractFunctionInfo(node.right, sourceFile, rel);
          } else if (ts.isIdentifier(node.right)) {
            const idText = node.right.text;
            if (declaredFunctions.has(idText)) {
              const d = declaredFunctions.get(idText);
              fnInfo = extractFunctionInfo(d.node, d.sourceFile, d.relPath);
            }
          }
          if (fnInfo) {
            if (!prototypeMethodsMap.has(className)) {
              prototypeMethodsMap.set(className, []);
            }
            prototypeMethodsMap.get(className).push({ name: methodName, ...fnInfo });
          }
        }
      }

      ts.forEachChild(node, scanDeclarations);
    }
    scanDeclarations(sourceFile);

    fileDataMap.set(file, {
      file,
      rel,
      sourceFile,
      declaredFunctions,
      declaredClasses,
      declaredObjects,
      declaredVariables,
      declaredAliases,
      localRequires,
    });
  }

  const fileExportsCache = new Map();
  const visitingFiles = new Set();

  function resolveFileExports(filePath) {
    if (fileExportsCache.has(filePath)) {
      return fileExportsCache.get(filePath);
    }
    if (visitingFiles.has(filePath)) {
      return new Map();
    }
    visitingFiles.add(filePath);

    const exportsMap = new Map();
    const fileData = fileDataMap.get(filePath);
    if (!fileData) {
      visitingFiles.delete(filePath);
      return exportsMap;
    }

    const { sourceFile, rel, declaredFunctions, declaredClasses, declaredObjects, declaredVariables, declaredAliases, localRequires } = fileData;

    const maxResolveDepth = 10;
    function resolveExprToInfo(expr, depth = 0) {
      if (!expr || depth > maxResolveDepth) return null;
      while (ts.isParenthesizedExpression(expr)) expr = expr.expression;

      if (ts.isFunctionExpression(expr) || ts.isArrowFunction(expr)) {
        return extractFunctionInfo(expr, sourceFile, rel);
      }
      if (ts.isClassDeclaration(expr) || ts.isClassExpression(expr)) {
        return extractClassInfo(expr, sourceFile, rel);
      }
      if (ts.isIdentifier(expr)) {
        const id = expr.text;
        if (declaredFunctions.has(id)) {
          const d = declaredFunctions.get(id);
          const fnInfo = extractFunctionInfo(d.node, d.sourceFile, d.relPath);
          if (prototypeMethodsMap.has(id)) {
            fnInfo.methods = prototypeMethodsMap.get(id);
          }
          return fnInfo;
        }
        if (declaredClasses.has(id)) {
          const d = declaredClasses.get(id);
          const clsInfo = extractClassInfo(d.node, d.sourceFile, d.relPath);
          if (prototypeMethodsMap.has(id)) {
            clsInfo.methods = [...(clsInfo.methods || []), ...prototypeMethodsMap.get(id)];
          }
          return clsInfo;
        }
        if (localRequires.has(id)) {
          const reqInfo = localRequires.get(id);
          const resolved = resolveLocalRequire(reqInfo.module, filePath);
          if (resolved) {
            const subExports = resolveFileExports(resolved);
            const targetProp = reqInfo.prop || 'default';
            if (subExports.has(targetProp)) return subExports.get(targetProp);
            if (subExports.has('default')) return subExports.get('default');
            if (subExports.size === 1) return subExports.values().next().value;
          }
        }
        if (declaredVariables.has(id)) {
          const v = declaredVariables.get(id);
          return resolveExprToInfo(v.initializer, depth + 1);
        }
        return null;
      }
      if (ts.isPropertyAccessExpression(expr)) {
        const objExpr = expr.expression;
        const propName = expr.name.text;
        if (ts.isIdentifier(objExpr)) {
          const objId = objExpr.text;
          if (localRequires.has(objId)) {
            const reqInfo = localRequires.get(objId);
            const resolved = resolveLocalRequire(reqInfo.module, filePath);
            if (resolved) {
              const subExports = resolveFileExports(resolved);
              if (subExports.has(propName)) return subExports.get(propName);
              if (propName === 'default' && subExports.has('default')) return subExports.get('default');
              if (propName === 'default' && subExports.size === 1) return subExports.values().next().value;
            }
          }
          if (declaredObjects.has(objId)) {
            const objDecl = declaredObjects.get(objId);
            for (const prop of objDecl.node.properties) {
              const pName = prop.name ? prop.name.getText(sourceFile) : '';
              if (pName === propName) {
                if (ts.isPropertyAssignment(prop)) return resolveExprToInfo(prop.initializer, depth + 1);
                if (ts.isMethodDeclaration(prop)) return extractFunctionInfo(prop, sourceFile, rel);
              }
            }
          }
          if (declaredVariables.has(objId)) {
            const v = declaredVariables.get(objId);
            if (ts.isObjectLiteralExpression(v.initializer)) {
              for (const prop of v.initializer.properties) {
                const pName = prop.name ? prop.name.getText(sourceFile) : '';
                if (pName === propName) {
                  if (ts.isPropertyAssignment(prop)) return resolveExprToInfo(prop.initializer, depth + 1);
                  if (ts.isMethodDeclaration(prop)) return extractFunctionInfo(prop, sourceFile, rel);
                }
              }
            }
          }
        }
        const directReq = extractRequireTarget(objExpr, sourceFile);
        if (directReq) {
          const resolved = resolveLocalRequire(directReq, filePath);
          if (resolved) {
            const subExports = resolveFileExports(resolved);
            if (subExports.has(propName)) return subExports.get(propName);
            if (propName === 'default' && subExports.has('default')) return subExports.get('default');
            if (propName === 'default' && subExports.size === 1) return subExports.values().next().value;
          }
        }
        return null;
      }
      if (ts.isNewExpression(expr)) {
        let ctor = expr.expression;
        while (ts.isParenthesizedExpression(ctor)) ctor = ctor.expression;
        if (ts.isIdentifier(ctor)) {
          const ctorName = ctor.text;
          if (declaredClasses.has(ctorName)) {
            const c = declaredClasses.get(ctorName);
            const clsInfo = extractClassInfo(c.node, c.sourceFile, c.relPath);
            if (prototypeMethodsMap.has(ctorName)) {
              clsInfo.methods = [...(clsInfo.methods || []), ...prototypeMethodsMap.get(ctorName)];
            }
            return clsInfo;
          }
          if (declaredFunctions.has(ctorName)) {
            const fnD = declaredFunctions.get(ctorName);
            const fnInfo = extractFunctionInfo(fnD.node, fnD.sourceFile, fnD.relPath);
            if (prototypeMethodsMap.has(ctorName)) {
              fnInfo.methods = prototypeMethodsMap.get(ctorName);
            }
            return fnInfo;
          }
        }
        return null;
      }
      if (ts.isCallExpression(expr)) {
        let fnExpr = expr.expression;
        while (ts.isParenthesizedExpression(fnExpr)) fnExpr = fnExpr.expression;
        if (ts.isIdentifier(fnExpr)) {
          const fnId = fnExpr.text;
          if (declaredFunctions.has(fnId)) {
            const fnDecl = declaredFunctions.get(fnId);
            const body = fnDecl.node.body;
            if (body && body.statements) {
              for (const stmt of body.statements) {
                if (ts.isReturnStatement(stmt) && stmt.expression) {
                  const retInfo = resolveExprToInfo(stmt.expression, depth + 1);
                  if (retInfo) return retInfo;
                }
              }
            }
          }
        }
        for (const arg of expr.arguments) {
          let unwrapped = arg;
          while (ts.isParenthesizedExpression(unwrapped)) unwrapped = unwrapped.expression;
          const argInfo = resolveExprToInfo(unwrapped, depth + 1);
          if (argInfo && (argInfo.is_function || argInfo.is_class)) {
            return argInfo;
          }
        }
        return null;
      }
      return null;
    }

    function scanNode(node) {
      if (ts.isFunctionDeclaration(node) && node.modifiers && node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) {
        const isDefault = node.modifiers.some(m => m.kind === ts.SyntaxKind.DefaultKeyword);
        const name = isDefault ? 'default' : (node.name ? node.name.text : 'default');
        exportsMap.set(name, extractFunctionInfo(node, sourceFile, rel));
      } else if (ts.isClassDeclaration(node) && node.modifiers && node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) {
        const isDefault = node.modifiers.some(m => m.kind === ts.SyntaxKind.DefaultKeyword);
        const name = isDefault ? 'default' : (node.name ? node.name.text : 'default');
        exportsMap.set(name, extractClassInfo(node, sourceFile, rel));
      } else if (ts.isVariableStatement(node) && node.modifiers && node.modifiers.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) {
        for (const decl of node.declarationList.declarations) {
          if (decl.name && ts.isIdentifier(decl.name) && decl.initializer) {
            const fnInfo = resolveExprToInfo(decl.initializer);
            if (fnInfo) {
              exportsMap.set(decl.name.text, fnInfo);
            }
          }
        }
      } else if (ts.isExportAssignment(node)) {
        const info = resolveExprToInfo(node.expression);
        if (info) {
          exportsMap.set('default', info);
        }
      } else if (ts.isExportDeclaration(node)) {
        if (node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
          const resolved = resolveLocalRequire(node.moduleSpecifier.text, filePath);
          if (resolved) {
            const subExports = resolveFileExports(resolved);
            if (!node.exportClause) {
              for (const [k, v] of subExports.entries()) {
                exportsMap.set(k, v);
              }
            } else if (ts.isNamedExports(node.exportClause)) {
              for (const spec of node.exportClause.elements) {
                const orig = spec.propertyName ? spec.propertyName.text : spec.name.text;
                const expName = spec.name.text;
                if (subExports.has(orig)) {
                  exportsMap.set(expName, subExports.get(orig));
                }
              }
            }
          }
        } else if (node.exportClause && ts.isNamedExports(node.exportClause)) {
          for (const spec of node.exportClause.elements) {
            const orig = spec.propertyName ? spec.propertyName.text : spec.name.text;
            const expName = spec.name.text;
            if (declaredFunctions.has(orig)) {
              const d = declaredFunctions.get(orig);
              exportsMap.set(expName, extractFunctionInfo(d.node, d.sourceFile, d.relPath));
            } else if (declaredClasses.has(orig)) {
              const d = declaredClasses.get(orig);
              exportsMap.set(expName, extractClassInfo(d.node, d.sourceFile, d.relPath));
            } else if (localRequires.has(orig)) {
              const reqInfo = localRequires.get(orig);
              const resolved = resolveLocalRequire(reqInfo.module, filePath);
              if (resolved) {
                const subExports = resolveFileExports(resolved);
                const targetProp = reqInfo.prop || orig;
                if (subExports.has(targetProp)) {
                  exportsMap.set(expName, subExports.get(targetProp));
                }
              }
            }
          }
        }
      } else if (ts.isCallExpression(node)) {
        const exprText = node.expression.getText(sourceFile);
        if (exprText.includes('__exportStar')) {
          for (const arg of node.arguments) {
            const reqTarget = extractRequireTarget(arg, sourceFile);
            if (reqTarget) {
              const resolved = resolveLocalRequire(reqTarget, filePath);
              if (resolved) {
                const subExports = resolveFileExports(resolved);
                for (const [k, v] of subExports.entries()) {
                  exportsMap.set(k, v);
                }
              }
            }
          }
        } else if (exprText.includes('Object.defineProperty') && node.arguments.length >= 3) {
          const targetText = node.arguments[0].getText(sourceFile);
          if (targetText === 'exports' || targetText === 'module.exports' || declaredAliases.has(targetText)) {
            if (ts.isStringLiteral(node.arguments[1])) {
              const propName = node.arguments[1].text;
              if (propName !== '__esModule') {
                const desc = node.arguments[2];
                if (ts.isObjectLiteralExpression(desc)) {
                  for (const p of desc.properties) {
                    const pName = p.name ? p.name.getText(sourceFile) : '';
                    if (pName === 'value' && ts.isPropertyAssignment(p)) {
                      const info = resolveExprToInfo(p.initializer);
                      if (info) exportsMap.set(propName, info);
                    } else if (pName === 'get') {
                      let retExpr = null;
                      function findRet(n) {
                        if (retExpr) return;
                        if (ts.isReturnStatement(n) && n.expression) {
                          retExpr = n.expression;
                          return;
                        }
                        ts.forEachChild(n, findRet);
                      }
                      findRet(p);
                      if (retExpr) {
                        const info = resolveExprToInfo(retExpr);
                        if (info) exportsMap.set(propName, info);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      } else if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
        let cur = node;
        const targets = [];
        while (ts.isBinaryExpression(cur) && cur.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
          targets.push(cur.left.getText(sourceFile));
          cur = cur.right;
        }
        const right = cur;
        const isModuleExports = targets.some(t => t === 'module.exports' || t === 'exports' || declaredAliases.has(t));
        const namedExports = [];
        for (const t of targets) {
          if (t.startsWith('exports.') || t.startsWith('module.exports.')) {
            namedExports.push(t.replace(/^(module\.)?exports\./, '').trim());
          } else if (t.startsWith('this.')) {
            namedExports.push(t.replace(/^this\./, '').trim());
          } else {
            for (const alias of declaredAliases) {
              if (t.startsWith(alias + '.')) {
                namedExports.push(t.slice(alias.length + 1).trim());
              }
            }
          }
        }

        if (isModuleExports) {
          if (ts.isConditionalExpression(right)) {
            const reqFalse = extractRequireTarget(right.whenFalse, sourceFile);
            const reqTrue = extractRequireTarget(right.whenTrue, sourceFile);
            const targetReq = reqFalse || reqTrue;
            if (targetReq) {
              const resolved = resolveLocalRequire(targetReq, filePath);
              if (resolved) {
                const subExports = resolveFileExports(resolved);
                for (const [k, v] of subExports.entries()) {
                  exportsMap.set(k, v);
                }
              }
            }
          } else {
            const directReq = extractRequireTarget(right, sourceFile);
            if (directReq) {
              const resolved = resolveLocalRequire(directReq, filePath);
              if (resolved) {
                const subExports = resolveFileExports(resolved);
                for (const [k, v] of subExports.entries()) {
                  exportsMap.set(k, v);
                }
              }
            } else if (ts.isObjectLiteralExpression(right)) {
              for (const prop of right.properties) {
                const propName = prop.name ? prop.name.getText(sourceFile) : '';
                if (!propName) continue;
                if (ts.isPropertyAssignment(prop)) {
                  const info = resolveExprToInfo(prop.initializer);
                  if (info) exportsMap.set(propName, info);
                } else if (ts.isShorthandPropertyAssignment(prop)) {
                  const info = resolveExprToInfo(prop.name);
                  if (info) exportsMap.set(propName, info);
                } else if (ts.isMethodDeclaration(prop)) {
                  exportsMap.set(propName, extractFunctionInfo(prop, sourceFile, rel));
                }
              }
            } else if (ts.isIdentifier(right) && declaredObjects.has(right.text)) {
              const objNode = declaredObjects.get(right.text).node;
              for (const prop of objNode.properties) {
                const propName = prop.name ? prop.name.getText(sourceFile) : '';
                if (!propName) continue;
                if (ts.isPropertyAssignment(prop)) {
                  const info = resolveExprToInfo(prop.initializer);
                  if (info) exportsMap.set(propName, info);
                } else if (ts.isShorthandPropertyAssignment(prop)) {
                  const info = resolveExprToInfo(prop.name);
                  if (info) exportsMap.set(propName, info);
                } else if (ts.isMethodDeclaration(prop)) {
                  exportsMap.set(propName, extractFunctionInfo(prop, sourceFile, rel));
                }
              }
            } else if (ts.isCallExpression(right) && right.expression.getText(sourceFile).includes('Object.assign')) {
              if (right.arguments.length > 0) {
                const defaultInfo = resolveExprToInfo(right.arguments[0]);
                if (defaultInfo) exportsMap.set('default', defaultInfo);
                for (let i = 1; i < right.arguments.length; i++) {
                  let src = right.arguments[i];
                  while (ts.isParenthesizedExpression(src)) src = src.expression;
                  if (ts.isObjectLiteralExpression(src)) {
                    for (const prop of src.properties) {
                      const propName = prop.name ? prop.name.getText(sourceFile) : '';
                      if (!propName) continue;
                      if (ts.isPropertyAssignment(prop)) {
                        const info = resolveExprToInfo(prop.initializer);
                        if (info) exportsMap.set(propName, info);
                      } else if (ts.isShorthandPropertyAssignment(prop)) {
                        const info = resolveExprToInfo(prop.name);
                        if (info) exportsMap.set(propName, info);
                      } else if (ts.isMethodDeclaration(prop)) {
                        exportsMap.set(propName, extractFunctionInfo(prop, sourceFile, rel));
                      }
                    }
                  }
                }
              }
            } else {
              const info = resolveExprToInfo(right);
              if (info) {
                exportsMap.set('default', info);
              }
            }
          }
        }

        for (const propName of namedExports) {
          if (ts.isObjectLiteralExpression(right)) {
            for (const prop of right.properties) {
              const subProp = prop.name ? prop.name.getText(sourceFile) : '';
              if (subProp) {
                let info = null;
                if (ts.isPropertyAssignment(prop)) info = resolveExprToInfo(prop.initializer);
                else if (ts.isShorthandPropertyAssignment(prop)) info = resolveExprToInfo(prop.name);
                else if (ts.isMethodDeclaration(prop)) info = extractFunctionInfo(prop, sourceFile, rel);
                if (info) exportsMap.set(`${propName}.${subProp}`, info);
              }
            }
          }
          const info = resolveExprToInfo(right);
          if (info) {
            exportsMap.set(propName, info);
          }
        }
      }

      ts.forEachChild(node, scanNode);
    }

    scanNode(sourceFile);

    visitingFiles.delete(filePath);
    fileExportsCache.set(filePath, exportsMap);
    return exportsMap;
  }

  const entryExports = resolveFileExports(entryFile);

  const publicApi = [];
  for (const [name, info] of entryExports.entries()) {
    const className = info.name || name;
    if (prototypeMethodsMap.has(className)) {
      const existing = info.methods || [];
      const proto = prototypeMethodsMap.get(className);
      const combined = [...existing];
      for (const m of proto) {
        if (!combined.some(c => c.name === m.name)) {
          combined.push(m);
        }
      }
      info.methods = combined;
    }
    publicApi.push({
      name,
      ...info,
    });
  }

  return {
    package_dir: pkgDir,
    entry_file: path.relative(pkgDir, entryFile).replace(/\\/g, '/'),
    total_files_analyzed: allFiles.length,
    public_api: publicApi,
    prototype_classes: Array.from(prototypeMethodsMap.entries()).map(([cls, methods]) => ({
      class_name: cls,
      method_count: methods.length,
      methods,
    })),
  };
}

function main() {
  const args = process.argv.slice(2);
  let targetDir = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--dir' && i + 1 < args.length) {
      targetDir = path.resolve(args[i + 1]);
      i++;
    }
  }
  if (!targetDir) {
    console.error(JSON.stringify({ error: 'missing_--dir_parameter' }));
    process.exit(1);
  }
  const result = analyzePackage(targetDir);
  console.log(JSON.stringify(result, null, 2));
}

main();
