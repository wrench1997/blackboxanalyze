// Markdown rendering for assistant replies.
//
// The transcript used to set `textContent`, so a reply arrived as raw source: `**bold**`,
// ``` fences, `- ` bullets and `###` headings all showed up as literal characters. That is
// what the operator saw and complained about.
//
// This is a small, deliberate subset -- not a CommonMark implementation. It covers what a
// model actually writes in an answer: headings, bold/italic, inline code, fenced code,
// bullet and numbered lists, blockquotes, links, horizontal rules, and paragraphs.
//
// Safety: every piece of text goes in through textContent or a text node. Nothing here
// builds HTML from a string, so a reply containing `<img onerror=...>` renders as those
// characters rather than as an element. That matters because the reply is model output and
// therefore untrusted.
(() => {
  'use strict';

  // A single newline inside a paragraph is a soft break: markdown renders it as a space,
  // not as a line break. Joining lines with <br> is what split `**代码级成立**` onto its own
  // line -- the model wrapped a long sentence and the wrap became a paragraph break.
  //
  // Between two CJK characters the space is dropped, because Chinese and Japanese do not
  // put a space at a line wrap, and `成立 ，但` reads wrong.
  const CJK = /[\u3000-\u9fff\uff00-\uffef]/;
  const softBreak = (text) => String(text).replace(/\n/g, (match, offset, whole) => {
    const before = whole[offset - 1] || '';
    const after = whole[offset + 1] || '';
    return CJK.test(before) && CJK.test(after) ? '' : ' ';
  });

  function renderInline(parent, text) {
    text = softBreak(text);
    // The link pattern allows one level of parentheses inside the URL, so
    // `[x](javascript:alert(1))` is captured whole and then refused as a link -- cutting it
    // at the first `)` left a fragment of the payload rendered as text.
    // Bold and italic may span a newline: a model writing a long sentence wraps it, and
    // `**实际可利用性**` split across two lines used to fall through as literal asterisks.
    // Inline code and links stay single-line, because a fence or a URL never wraps.
    const pattern = /(`[^`\n]+`)|(\*\*[^*]+\*\*)|(__[^_]+__)|(\*[^*\n]+\*)|((?<![\w])_[^_\n]+_(?![\w]))|(\[[^\]\n]+\]\((?:[^()\s]|\([^()\s]*\))*\))/g;
    let last = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > last) parent.append(document.createTextNode(text.slice(last, match.index)));
      const token = match[0];
      if (token.startsWith('`')) {
        const code = document.createElement('code');
        code.textContent = token.slice(1, -1);
        parent.append(code);
      } else if (token.startsWith('**') || token.startsWith('__')) {
        const strong = document.createElement('strong');
        renderInline(strong, token.slice(2, -2));
        parent.append(strong);
      } else if (token.startsWith('*') || token.startsWith('_')) {
        const em = document.createElement('em');
        renderInline(em, token.slice(1, -1));
        parent.append(em);
      } else {
        const label = token.slice(1, token.indexOf(']'));
        const href = token.slice(token.indexOf('](') + 2, -1);
        // Only http(s) and relative links become anchors. A `javascript:` href in a model
        // reply is not a link, it is a payload, so it stays text.
        if (/^(https?:\/\/|\/|#)/i.test(href)) {
          const a = document.createElement('a');
          a.href = href;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          a.textContent = label;
          parent.append(a);
        } else {
          parent.append(document.createTextNode(token));
        }
      }
      last = pattern.lastIndex;
    }
    if (last < text.length) parent.append(document.createTextNode(text.slice(last)));
  }

  function renderMarkdown(container, source) {
    const lines = String(source ?? '').replace(/\r\n?/g, '\n').split('\n');
    let i = 0;
    const paragraph = [];

    const flushParagraph = () => {
      if (!paragraph.length) return;
      const p = document.createElement('p');
      // The whole paragraph goes through renderInline at once, so a span that wraps across
      // two source lines still matches. softBreak turns the wrap into a space.
      renderInline(p, paragraph.join('\n'));
      container.append(p);
      paragraph.length = 0;
    };

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code. The fence info string is the language; it is shown as a label, not
      // used to load a highlighter.
      const fence = /^\s*(```+|~~~+)\s*([\w+-]*)\s*$/.exec(line);
      if (fence) {
        flushParagraph();
        const marker = fence[1][0].repeat(3);
        const lang = fence[2] || '';
        const body = [];
        i += 1;
        while (i < lines.length && !new RegExp('^\\s*' + marker + '+\\s*$').test(lines[i])) {
          body.push(lines[i]);
          i += 1;
        }
        i += 1; // consume the closing fence
        const pre = document.createElement('pre');
        const codeHead = document.createElement('div');
        codeHead.className = 'code-block-head';
        const label = document.createElement('span');
        label.className = 'code-lang';
        label.textContent = lang || 'code';
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'code-copy-btn';
        copyBtn.textContent = '复制';
        copyBtn.title = '复制代码';
        const codeText = body.join('\n');
        copyBtn.addEventListener('click', async () => {
          try {
            if (!navigator.clipboard?.writeText) throw new Error('no_clipboard');
            await navigator.clipboard.writeText(codeText);
            copyBtn.textContent = '已复制';
            copyBtn.classList.add('copied');
          } catch {
            copyBtn.textContent = '复制失败';
          }
          setTimeout(() => {
            copyBtn.textContent = '复制';
            copyBtn.classList.remove('copied');
          }, 1500);
        });
        codeHead.append(label, copyBtn);
        pre.append(codeHead);
        const code = document.createElement('code');
        code.textContent = codeText;
        pre.append(code);
        container.append(pre);
        continue;
      }

      // GFM pipe table: header row + separator row (`| --- | --- |`) + 0+ body rows.
      if (line.includes('|') && i + 1 < lines.length &&
          /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(lines[i + 1])) {
        flushParagraph();
        const splitCells = (row) => {
          const trimmed = row.trim().replace(/^\|/, '').replace(/\|$/, '');
          return trimmed.split('|').map(c => c.trim());
        };
        const headers = splitCells(line);
        i += 2; // consume header + separator
        const tableWrap = document.createElement('div');
        tableWrap.className = 'md-table-wrap';
        const table = document.createElement('table');
        table.className = 'md-table';
        const thead = document.createElement('thead');
        const headTr = document.createElement('tr');
        for (const h of headers) {
          const th = document.createElement('th');
          renderInline(th, h);
          headTr.append(th);
        }
        thead.append(headTr);
        table.append(thead);
        const tbody = document.createElement('tbody');
        while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
          const cells = splitCells(lines[i]);
          const tr = document.createElement('tr');
          for (let c = 0; c < Math.max(headers.length, cells.length); c += 1) {
            const td = document.createElement('td');
            renderInline(td, cells[c] || '');
            tr.append(td);
          }
          tbody.append(tr);
          i += 1;
        }
        table.append(tbody);
        tableWrap.append(table);
        container.append(tableWrap);
        continue;
      }

      // Horizontal rule.
      if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line)) {
        flushParagraph();
        container.append(document.createElement('hr'));
        i += 1;
        continue;
      }

      // Heading. A reply is not the page title, so # becomes h3 and not h1.
      const heading = /^\s*(#{1,6})\s+(.*)$/.exec(line);
      if (heading) {
        flushParagraph();
        const level = Math.min(heading[1].length + 2, 6);
        const h = document.createElement('h' + level);
        renderInline(h, heading[2].trim());
        container.append(h);
        i += 1;
        continue;
      }

      // Blockquote. Consecutive `>` lines fold into one block.
      if (/^\s*>\s?/.test(line)) {
        flushParagraph();
        const quoted = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          quoted.push(lines[i].replace(/^\s*>\s?/, ''));
          i += 1;
        }
        const quote = document.createElement('blockquote');
        renderMarkdown(quote, quoted.join('\n'));
        container.append(quote);
        continue;
      }

      // Lists. A list item is `- `, `* `, `+ ` or `N. `; an indented continuation line
      // belongs to the item above, which is what makes a wrapped bullet read as one bullet.
      const bullet = /^(\s*)([-*+])\s+(.*)$/.exec(line);
      const ordered = /^(\s*)(\d+)[.)]\s+(.*)$/.exec(line);
      if (bullet || ordered) {
        flushParagraph();
        const isOrdered = Boolean(ordered);
        const list = document.createElement(isOrdered ? 'ol' : 'ul');
        if (isOrdered && ordered[2] !== '1') list.start = Number(ordered[2]);
        while (i < lines.length) {
          const b = /^(\s*)([-*+])\s+(.*)$/.exec(lines[i]);
          const o = /^(\s*)(\d+)[.)]\s+(.*)$/.exec(lines[i]);
          const current = isOrdered ? o : b;
          if (!current) {
            // A continuation line belongs to the item above. Two shapes count: an indented
            // line, and a line that directly follows an item without a blank line between
            // them. The second is what a model writes when it wraps a long bullet, and
            // treating it as a new paragraph broke one item into a bullet plus a stray
            // paragraph -- visible as a line that starts at the margin under a numbered item.
            const previous = lines[i - 1];
            const directlyAfterItem = previous !== undefined && previous.trim() !== '';
            if (list.lastElementChild && (directlyAfterItem || /^\s+\S/.test(lines[i]))) {
              // Join continuation text cleanly and parse inline markdown on it too.
              const prevText = list.lastElementChild.textContent || '';
              const nextText = lines[i].trim();
              const joiner = CJK.test(prevText.slice(-1)) && CJK.test(nextText[0] || '') ? '' : ' ';
              if (joiner) list.lastElementChild.append(document.createTextNode(joiner));
              renderInline(list.lastElementChild, nextText);
              i += 1;
              continue;
            }
            break;
          }
          const li = document.createElement('li');
          renderInline(li, current[3]);
          list.append(li);
          i += 1;
        }
        container.append(list);
        continue;
      }

      // Blank line closes the current paragraph.
      if (!line.trim()) {
        flushParagraph();
        i += 1;
        continue;
      }

      paragraph.push(line);
      i += 1;
    }

    flushParagraph();
  }

  window.BBAMarkdown = { render: renderMarkdown };
})();
