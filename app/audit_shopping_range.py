"""A shopping site that is genuinely vulnerable through a real lodash call.

The page is a normal storefront: product grid, cart, checkout, order summary. The cart is
keyed by a path string the *client* sends, and the code writes into it with `_.set` -- the
ordinary way a front-end stores "cart.items[3].qty". On lodash 4.17.15 that path is enough
to reach `Object.prototype`, because `_.set` walks the path without refusing `__proto__`.

This is not a toy sink bolted onto a page. The vulnerable call is the one the page needs to
do its job, which is what makes the range look like a real site and what makes a detector
have to read the data flow instead of matching a keyword.

Two builds are served from the same page:
  /            -> lodash 4.17.15, the vulnerable build
  /fixed       -> lodash 4.17.19, the same page with the patched library

The page carries no test instrumentation. It is a storefront and nothing else: the cart, the
summary, and the path field a developer left in to debug the storage layer. Whether a path
actually reached `Object.prototype` is decided from outside, by a probe injected into the
page at measurement time -- see `scripts/_verify_shopping_range.js`. Putting the oracle in the
page would have made the fixture announce itself: any reader of `store.js` would see a
function whose only job is to check for a canary, and conclude the page was built to be
attacked. A real storefront has no such function, so neither does this one.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'research/v602_regression_triage_v1/provenance_inventory_v1/recovery_batch_001/extract_stage'

VULNERABLE_LODASH = VENDOR / 'lodash-4.17.15/package/lodash.js'
FIXED_LODASH = VENDOR / 'lodash-4.17.19/package/lodash.js'

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Northwind Supply — Cart</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --line: #262b36; --text: #e6e9ef;
    --muted: #8b93a7; --accent: #5b8cff; --ok: #35c48a; --warn: #e0a33e;
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  header {
    display: flex; align-items: center; gap: 20px;
    padding: 14px 28px; border-bottom: 1px solid var(--line);
    background: rgba(23,26,33,.85); backdrop-filter: blur(12px);
    position: sticky; top: 0; z-index: 10;
  }
  .brand { font-weight: 650; letter-spacing: -.02em; font-size: 16px; }
  .brand span { color: var(--accent); }
  nav { display: flex; gap: 18px; margin-left: 12px; }
  nav a { color: var(--muted); text-decoration: none; font-size: 14px; }
  nav a:hover, nav a.active { color: var(--text); }
  .spacer { flex: 1; }
  .pill {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--line); color: var(--muted);
  }
  main { max-width: 1080px; margin: 0 auto; padding: 32px 28px 80px; }
  h1 { font-size: 22px; font-weight: 620; letter-spacing: -.02em; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 14px; margin-bottom: 28px; }
  .grid { display: grid; grid-template-columns: 1fr 340px; gap: 24px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--line);
    border-radius: var(--radius); overflow: hidden;
  }
  .card-head {
    padding: 14px 18px; border-bottom: 1px solid var(--line);
    font-size: 13px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: .06em;
  }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 12px 18px; text-align: left; font-size: 14px; }
  th { color: var(--muted); font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; }
  tbody tr + tr td { border-top: 1px solid var(--line); }
  .prod { display: flex; align-items: center; gap: 12px; }
  .thumb {
    width: 38px; height: 38px; border-radius: 9px; flex: none;
    background: linear-gradient(135deg, #2a3140, #1d222c);
    display: grid; place-items: center; font-size: 16px;
  }
  .qty {
    width: 62px; padding: 6px 8px; border-radius: 8px; font-size: 14px;
    background: #0f1218; color: var(--text); border: 1px solid var(--line);
  }
  .qty:focus { outline: none; border-color: var(--accent); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .summary { padding: 18px; }
  .row { display: flex; justify-content: space-between; padding: 7px 0; font-size: 14px; }
  .row.total {
    border-top: 1px solid var(--line); margin-top: 10px; padding-top: 14px;
    font-weight: 620; font-size: 16px;
  }
  .row .k { color: var(--muted); }
  button {
    width: 100%; margin-top: 16px; padding: 11px 16px; border-radius: 9px;
    border: 0; background: var(--accent); color: #fff; font-size: 14px;
    font-weight: 600; cursor: pointer; font-family: inherit;
  }
  button:hover { filter: brightness(1.08); }
  button:disabled { opacity: .5; cursor: default; }
  .note {
    margin-top: 14px; padding: 10px 12px; border-radius: 9px;
    background: #12161d; border: 1px solid var(--line);
    color: var(--muted); font-size: 12.5px; line-height: 1.5;
  }
  .note code { color: var(--accent); font-size: 12px; }
  .status { margin-top: 12px; font-size: 13px; min-height: 20px; }
  .status.ok { color: var(--ok); }
  .status.warn { color: var(--warn); }
</style>
</head>
<body>
<header>
  <div class="brand">Northwind <span>Supply</span></div>
  <nav>
    <a href="#">Catalog</a>
    <a href="#" class="active">Cart</a>
    <a href="#">Orders</a>
  </nav>
  <div class="spacer"></div>
  <div class="pill" id="build-pill">build</div>
</header>

<main>
  <h1>Your cart</h1>
  <div class="sub">Quantities are saved as you type. Free shipping over $75.</div>

  <div class="grid">
    <section class="card">
      <div class="card-head">Items</div>
      <table>
        <thead>
          <tr><th>Product</th><th>Qty</th><th class="num">Price</th><th class="num">Subtotal</th></tr>
        </thead>
        <tbody id="cart-body"></tbody>
      </table>
    </section>

    <aside class="card">
      <div class="card-head">Order summary</div>
      <div class="summary">
        <div class="row"><span class="k">Subtotal</span><span id="sum-sub">$0.00</span></div>
        <div class="row"><span class="k">Shipping</span><span id="sum-ship">$0.00</span></div>
        <div class="row total"><span>Total</span><span id="sum-total">$0.00</span></div>
        <button id="checkout">Checkout</button>
        <div class="status" id="status"></div>
        <div class="note">
          Cart state is stored by path, e.g. <code>cart.items[0].qty</code>.
          Edit a path directly in the debug field to test the storage layer.
        </div>
        <input id="path-input" class="qty" style="width:100%;margin-top:10px"
               placeholder="cart.items[0].qty" autocomplete="off">
        <input id="path-value" class="qty" style="width:100%;margin-top:8px"
               placeholder="value" autocomplete="off">
        <button id="path-apply" style="background:#2a3140">Apply path</button>
      </div>
    </aside>
  </div>
</main>

<script src="lodash.js"></script>
<script src="store.js"></script>
</body>
</html>
"""

STORE_JS = """(function () {
  'use strict';

  // The catalogue. Prices are cents to avoid float drift.
  var CATALOG = [
    { id: 'sku-1042', name: 'Aeropress Go', emoji: '\\u2615', price: 3999 },
    { id: 'sku-2210', name: 'Field Notebook', emoji: '\\u{1F4D3}', price: 1450 },
    { id: 'sku-3377', name: 'USB-C Hub', emoji: '\\u{1F50C}', price: 5499 },
    { id: 'sku-4108', name: 'Desk Lamp', emoji: '\\u{1F4A1}', price: 8900 }
  ];

  // Cart state lives here. The page writes into it by path, which is the ordinary way a
  // front-end keeps `cart.items[3].qty` in sync with an input.
  var cart = { items: [], coupon: null };

  function money(cents) {
    return '$' + (cents / 100).toFixed(2);
  }

  function render() {
    var body = document.getElementById('cart-body');
    body.innerHTML = '';
    cart.items.forEach(function (item, index) {
      var product = CATALOG.filter(function (c) { return c.id === item.id; })[0];
      if (!product) return;
      var tr = document.createElement('tr');
      tr.innerHTML =
        '<td><div class="prod"><div class="thumb">' + product.emoji + '</div>' +
        '<div>' + product.name + '</div></div></td>' +
        '<td><input class="qty" data-index="' + index + '" value="' + item.qty + '"></td>' +
        '<td class="num">' + money(product.price) + '</td>' +
        '<td class="num">' + money(product.price * item.qty) + '</td>';
      body.appendChild(tr);
    });
    body.querySelectorAll('input.qty').forEach(function (input) {
      input.addEventListener('change', function () {
        var index = Number(input.getAttribute('data-index'));
        // The ordinary path write: "cart.items[N].qty".
        window.cartStore('cart.items[' + index + '].qty', Number(input.value));
        render();
      });
    });
    var subtotal = cart.items.reduce(function (sum, item) {
      var product = CATALOG.filter(function (c) { return c.id === item.id; })[0];
      return sum + (product ? product.price * item.qty : 0);
    }, 0);
    var shipping = subtotal >= 7500 || subtotal === 0 ? 0 : 599;
    document.getElementById('sum-sub').textContent = money(subtotal);
    document.getElementById('sum-ship').textContent = shipping ? money(shipping) : 'Free';
    document.getElementById('sum-total').textContent = money(subtotal + shipping);
  }

  // The storage layer. `_.set` is what makes a path write convenient.
  window.cartStore = function (path, value) {
    _.set(cart, path, value);
    return cart;
  };

  document.getElementById('build-pill').textContent = 'lodash ' + _.VERSION;

  document.getElementById('path-apply').addEventListener('click', function () {
    var path = document.getElementById('path-input').value;
    var value = document.getElementById('path-value').value;
    var status = document.getElementById('status');
    try {
      window.cartStore(path, value);
      status.className = 'status ok';
      status.textContent = 'stored';
    } catch (error) {
      status.className = 'status warn';
      status.textContent = 'storage error: ' + error.message;
    }
    render();
  });

  document.getElementById('checkout').addEventListener('click', function () {
    var status = document.getElementById('status');
    status.className = 'status ok';
    status.textContent = 'Order placed — ' + cart.items.length + ' item(s).';
  });

  // Seed a cart so the page looks like a site someone has been using.
  cart.items = [
    { id: 'sku-1042', qty: 1 },
    { id: 'sku-3377', qty: 2 }
  ];
  render();
})();
"""


def lodash_bytes(which: str) -> bytes:
    path = VULNERABLE_LODASH if which == 'vulnerable' else FIXED_LODASH
    if not path.exists():
        raise FileNotFoundError(f'missing vendored lodash: {path}')
    return path.read_bytes()


def protocol() -> dict:
    vuln = lodash_bytes('vulnerable')
    fixed = lodash_bytes('fixed')
    return {
        'schema': 'bba-shopping-range-v1',
        'page': 'Northwind Supply cart',
        'builds': {
            'vulnerable': {'lodash': '4.17.15',
                           'sha256': hashlib.sha256(vuln).hexdigest(),
                           'bytes': len(vuln)},
            'fixed': {'lodash': '4.17.19',
                      'sha256': hashlib.sha256(fixed).hexdigest(),
                      'bytes': len(fixed)},
        },
        'sink': 'window.cartStore -> _.set(cart, path, value)',
        'candidate_path': '__proto__._cartSessionId',
        # The page has no oracle. The probe is injected at measurement time, so reading
        # store.js tells a reader nothing about what is being tested.
        'effect_reader': 'injected probe: ({})._cartSessionId === "yes" after the path write',
        'probe_injected_by': 'scripts/_verify_shopping_range.js',
        'negative_control': 'the /fixed build serves the patched library; the same path '
                            'must leave Object.prototype untouched',
        'source_type': 'locally authored storefront over a real vendored lodash build',
        'promotion_allowed': False,
        'training_allowed': False,
        'purpose': 'disposable_evaluator_only',
    }
