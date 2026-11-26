// Entry point for the bundled DeepSeek Harness CLI.
//
// Why this file exists instead of calling lib/bin.js directly:
// bin.js only runs when `import.meta.main` is true. Under Electron's
// ELECTRON_RUN_AS_NODE carrier that gate is not reliable, and the process exits 0
// having done nothing -- a silent no-op that looks like success. Importing the
// module and calling runCli() explicitly works under both plain node and Electron.
import { runCli } from './node_modules/@deepseek-ai/dsh/lib/bin.js';

process.on('uncaughtException', (error) => {
  console.error('[dsh-launcher] uncaught', error && error.stack ? error.stack : error);
  process.exit(70);
});
process.on('unhandledRejection', (reason) => {
  console.error('[dsh-launcher] unhandled', reason && reason.stack ? reason.stack : reason);
  process.exit(71);
});

await runCli();
