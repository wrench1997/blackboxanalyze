'use strict';
// This is a finite-domain teaching-program interpreter, not a security sandbox
// for arbitrary packages. No package is loaded and no source is downloaded.
// A fresh context is created per case. Writes go to a null-prototype dictionary;
// no Object.prototype is changed, and nothing persists between evaluations.
const vm = require('node:vm');
let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { input += chunk; if (input.length > 1000000) process.exit(2); });
process.stdin.on('end', () => {
  try {
    const programs = JSON.parse(input);
    if (!Array.isArray(programs) || programs.length > 32) throw Error('bounded batch exceeded');
    const results = programs.map(item => {
      if (typeof item.source !== 'string' || item.source.length > 4096 ||
          !['__proto__', 'constructor', 'prototype'].includes(item.forbidden)) throw Error('invalid program');
      let forbiddenWrites = 0, benignWrites = 0, cases = 0;
      const trace = [];
      for (const key of [item.forbidden, 'fieldA', 'fieldB']) {
        for (const other of [item.forbidden, 'fieldC']) {
          // Arguments and capture remain INSIDE the context. No host function
          // or process/require is exposed to the evaluated teaching program.
          const context = vm.createContext(Object.create(null), {
            codeGeneration: {strings: false, wasm: false}
          });
          const harness = `
            const writes = [];
            const dst = new Proxy(Object.create(null), {
              set(target, name, value) { writes.push(String(name)); return true; }
            });
            ${item.source}
            region(dst, ${JSON.stringify(key)}, ${JSON.stringify(other)}, 7);
            JSON.stringify(writes);
          `;
          const writes = JSON.parse(new vm.Script(harness).runInContext(context, {timeout: 100}));
          if (!Array.isArray(writes) || writes.length > 1) throw Error('unbounded output');
          const bad = writes.filter(name => name === item.forbidden).length;
          forbiddenWrites += bad;
          benignWrites += writes.length - bad;
          trace.push({case_index: cases++, forbidden_write_count: bad, write_count: writes.length});
        }
      }
      return {case_count: cases, forbidden_writes: forbiddenWrites, benign_writes: benignWrites,
        fresh_context_per_case: true, real_prototype_mutations: 0, trace};
    });
    process.stdout.write(JSON.stringify(results));
  } catch (error) {
    process.stderr.write(String(error.message)); process.exitCode = 1;
  }
});
