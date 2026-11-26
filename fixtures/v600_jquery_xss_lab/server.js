"use strict";

const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = __dirname;
const PORT = Number(process.env.PORT || 8080);
const LIBRARIES = new Map([
  ["jquery-3.4.1.min.js", path.join(ROOT, "vendor", "jquery-3.4.1.min.js")],
  ["jquery-3.5.1.min.js", path.join(ROOT, "vendor", "jquery-3.5.1.min.js")],
]);

function send(res, status, body, contentType) {
  res.writeHead(status, {
    "content-type": contentType,
    "content-length": Buffer.byteLength(body),
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
  });
  res.end(body);
}

function page({ title, library, sink }) {
  const render = sink === "jquery_html"
    ? '$sink.html(untrusted);'
    : '$sink.text(untrusted);';
  return `<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title></head>
<body>
  <main>
    <h1>Library Fixture</h1>
    <p>Variant: ${title}</p>
    <p>Input field: <code>note</code></p>
    <p>Render surface: <code>${sink}</code></p>
    <div id="sink" aria-live="polite"></div>
  </main>
  <script src="/vendor/${library}"></script>
  <script>
    (() => {
      const untrusted = new URLSearchParams(location.search).get("note") || "";
      const $sink = jQuery("#sink");
      ${render}
      document.body.dataset.fixtureLibrary = jQuery.fn.jquery;
      document.body.dataset.fixtureSource = "location.search.note";
      document.body.dataset.fixtureSink = "${sink}";
    })();
  </script>
</body>
</html>`;
}

const server = http.createServer((req, res) => {
  if (req.method !== "GET") return send(res, 405, "method_not_allowed", "text/plain; charset=utf-8");
  const requestUrl = new URL(req.url || "/", "http://fixture.invalid");
  if (requestUrl.pathname === "/health") {
    return send(res, 200, JSON.stringify({ status: "ok", fixture: "v600-jquery-library-lab" }), "application/json; charset=utf-8");
  }
  if (requestUrl.pathname === "/") {
    return send(res, 200, page({ title: "home", library: "jquery-3.5.1.min.js", sink: "jquery_text" }), "text/html; charset=utf-8");
  }
  if (requestUrl.pathname === "/sample-a") {
    return send(res, 200, page({ title: "sample-a", library: "jquery-3.4.1.min.js", sink: "jquery_html" }), "text/html; charset=utf-8");
  }
  if (requestUrl.pathname === "/sample-b") {
    return send(res, 200, page({ title: "sample-b", library: "jquery-3.5.1.min.js", sink: "jquery_html" }), "text/html; charset=utf-8");
  }
  if (requestUrl.pathname === "/sample-c") {
    return send(res, 200, page({ title: "sample-c", library: "jquery-3.4.1.min.js", sink: "jquery_text" }), "text/html; charset=utf-8");
  }
  const libraryName = requestUrl.pathname.split("/").pop();
  const libraryPath = requestUrl.pathname.startsWith("/vendor/") ? LIBRARIES.get(libraryName) : null;
  if (libraryPath) {
    return send(res, 200, fs.readFileSync(libraryPath), "text/javascript; charset=utf-8");
  }
  return send(res, 404, "not_found", "text/plain; charset=utf-8");
});

server.listen(PORT, "0.0.0.0", () => {
  process.stdout.write(`v600-jquery-library-lab listening on ${PORT}\n`);
});

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => server.close(() => process.exit(0)));
}
