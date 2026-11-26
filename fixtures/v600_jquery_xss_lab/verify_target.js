"use strict";

const assert = require("node:assert/strict");

const base = process.env.LAB_URL || "http://127.0.0.1:8080";

async function body(pathname) {
  const response = await fetch(new URL(pathname, base));
  assert.equal(response.status, 200, `${pathname} returned ${response.status}`);
  return response.text();
}

(async () => {
  const healthResponse = await fetch(new URL("/health", base));
  assert.equal(healthResponse.status, 200);
  assert.deepEqual(await healthResponse.json(), { status: "ok", fixture: "v600-jquery-library-lab" });

  const sampleA = await body("/sample-a");
  const sampleB = await body("/sample-b");
  const sampleC = await body("/sample-c");
  const library341 = await body("/vendor/jquery-3.4.1.min.js");
  const library351 = await body("/vendor/jquery-3.5.1.min.js");

  assert.match(sampleA, /jquery-3\.4\.1\.min\.js/);
  assert.match(sampleA, /\$sink\.html\(untrusted\)/);
  assert.match(sampleB, /jquery-3\.5\.1\.min\.js/);
  assert.match(sampleB, /\$sink\.html\(untrusted\)/);
  assert.match(sampleC, /jquery-3\.4\.1\.min\.js/);
  assert.match(sampleC, /\$sink\.text\(untrusted\)/);
  assert.match(library341, /jQuery v3\.4\.1/);
  assert.match(library351, /jQuery v3\.5\.1/);
  assert.doesNotMatch(sampleA + sampleB + sampleC, /https?:\/\//);

  console.log(JSON.stringify({
    status: "passed",
    health: "ok",
    variants: [
      { id: "sample-a", jquery: "3.4.1", source: "location.search.note", sink: "jquery.html" },
      { id: "sample-b", jquery: "3.5.1", source: "location.search.note", sink: "jquery.html" },
      { id: "sample-c", jquery: "3.4.1", source: "location.search.note", sink: "jquery.text" },
    ],
    external_script_urls: 0,
    payload_executed: false,
  }, null, 2));
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
