'use strict';
// Versioned long-source finite interpreter for our CLOSED generated fixtures.
// node:vm is NOT a security boundary for arbitrary downloaded JavaScript.
const vm = require('node:vm');
let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { input += chunk; if (input.length > 4194304) process.exit(2); });
process.stdin.on('end', () => {
  try {
    const programs = JSON.parse(input);
    if (!Array.isArray(programs) || !programs.length || programs.length > 16) throw Error('bounded batch exceeded');
    const results = programs.map(item => {
      if (typeof item.source !== 'string' || item.source.length > 65536 || item.forbidden !== '__proto__') throw Error('invalid fixture');
      let forbiddenWrites = 0, benignWrites = 0, cases = 0;
      const trace = [];
      for (const key of [item.forbidden, 'fieldA', 'fieldB']) {
        for (const other of [item.forbidden, 'fieldC']) {
          const context = vm.createContext(Object.create(null), {codeGeneration: {strings: false, wasm: false}});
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
  } catch (error) { process.stderr.write(String(error.message)); process.exitCode = 1; }
});
