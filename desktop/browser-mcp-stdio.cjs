'use strict';

const { BrowserMcpServer } = require('./browser-mcp.cjs');
const { callBrowserMcpBridge } = require('./browser-mcp-bridge.cjs');

const server = new BrowserMcpServer({
  status: () => callBrowserMcpBridge('browser_status', {}),
  openLocal: url => callBrowserMcpBridge('browser_open_local', { url }),
  readPage: () => callBrowserMcpBridge('browser_read_page', {}),
  click: value => callBrowserMcpBridge('browser_click', { ...value, confirm_local_action: true }),
  fillText: value => callBrowserMcpBridge('browser_fill_text', { ...value, confirm_local_action: true }),
  back: () => callBrowserMcpBridge('browser_back', {}),
});

server.run(process.stdin, process.stdout, process.stderr);
