// reader.js — the reading aids: figures, heading links, copy buttons, Save as PDF; on posts, the contents, a rail, progress, back-to-top.
(function () {
  "use strict";

  // ── the page ───────────────────────────────────────────────────────────────

  var content = document.querySelector(".page__content");   // the text column; none: nothing to do
  if (!content) return;
  // A post: a page with a date line that is not a list of posts.
  var isPost = !!document.querySelector(".page__meta-line, .page__date") && !document.querySelector(".archive__item");

  // ── figures ────────────────────────────────────────────────────────────────

  /// Gives the one EM among the nodes, or null when anything else is there beside it.
  ///
  ///   nodes   a paragraph's child nodes, without the image and the line breaks
  function onlyEm(nodes) {
    var ems = nodes.filter(function (n) { return n.nodeType === 1; });
    var text = nodes.filter(function (n) { return n.nodeType === 3 && n.textContent.trim() !== ""; });
    return ems.length === 1 && ems[0].tagName === "EM" && text.length === 0 ? ems[0] : null;
  }

  content.querySelectorAll("p > img").forEach(function (img) {
    // A figure is a paragraph that starts with an image. Its caption, an italic line, is either in the same
    // paragraph (no blank line between them in the markdown) or the next one; either way it ends up as its own
    // caption paragraph after the figure.
    // 1. the image first, then nothing or only the caption; anything else: not a figure
    var p = img.parentElement;
    if (p.firstElementChild !== img) return;
    var rest = Array.prototype.slice.call(p.childNodes).filter(function (n) { return n !== img && n.tagName !== "BR"; });
    var em = onlyEm(rest);
    if (rest.some(function (n) { return n.nodeType === 1 || n.textContent.trim() !== ""; }) && !em) return;
    p.classList.add("m-figure");

    // 2. the caption: moved out of the figure's paragraph into its own, or the next paragraph marked as one
    if (em) {
      var cap = document.createElement("p");
      cap.className = "m-caption";
      cap.appendChild(em);
      p.parentNode.insertBefore(cap, p.nextSibling);
      Array.prototype.slice.call(p.childNodes).forEach(function (n) { if (n !== img) n.remove(); });
    } else {
      var next = p.nextElementSibling;
      if (next && next.tagName === "P" && onlyEm(Array.prototype.slice.call(next.childNodes))) next.classList.add("m-caption");
    }

    // 3. a click opens the image full screen; a click on it or Escape closes it
    img.addEventListener("click", function () {
      var box = document.createElement("div");
      box.className = "m-lightbox";
      var big = document.createElement("img");
      big.src = img.currentSrc || img.src;
      big.alt = img.alt;
      box.appendChild(big);

      /// Takes the full-screen image away and stops listening for Escape.
      function close() { box.remove(); document.removeEventListener("keydown", onKey); }

      /// Closes the full-screen image on Escape.
      ///
      ///   e   the keydown event
      function onKey(e) { if (e.key === "Escape") close(); }

      box.addEventListener("click", close);
      document.addEventListener("keydown", onKey);
      document.body.appendChild(box);
    });
  });

  // ── heading links ──────────────────────────────────────────────────────────

  // A "#" after each heading with an id, shown on hover (_modern.scss): its link to share a section.
  content.querySelectorAll("h2[id], h3[id], h4[id]").forEach(function (h) {
    var a = document.createElement("a");
    a.className = "m-anchor";
    a.href = "#" + h.id;
    a.setAttribute("aria-label", "Link to this section");
    a.textContent = "#";
    h.appendChild(a);
  });

  // ── copy buttons ───────────────────────────────────────────────────────────

  // A Copy button on each code block; none where the browser gives no clipboard (a page not on https).
  content.querySelectorAll("div.highlighter-rouge, figure.highlight").forEach(function (block) {
    var code = block.querySelector("pre");
    if (!code || !navigator.clipboard) return;
    var b = document.createElement("button");
    b.type = "button";
    b.className = "m-copy";
    b.textContent = "Copy";
    b.addEventListener("click", function () {
      navigator.clipboard.writeText(code.innerText).then(function () {
        b.textContent = "Copied";
        setTimeout(function () { b.textContent = "Copy"; }, 1400);
      });
    });
    block.appendChild(b);
  });

  // A button with data-copy copies its value, on any page: the contact page's Copy address.
  document.querySelectorAll("[data-copy]").forEach(function (b) {
    b.addEventListener("click", function () {
      var label = b.textContent;
      navigator.clipboard.writeText(b.getAttribute("data-copy")).then(function () {
        b.textContent = "Copied";
        setTimeout(function () { b.textContent = label; }, 1400);
      });
    });
  });

  // ── links to definitions: citations and symbols ────────────────────────────

  // A citation, [2], [2, 3] or [5–8], links to its entry in the list under "## References". A symbol in the text,
  // \(\eta\), links to its row in the names table (a table whose first column is "symbol"). Hovering either shows
  // the definition; following one puts a ↩ after the definition, back to the place it was followed from.

  var backs = {};   // a definition's id → its ↩

  /// Gives a definition its id and a ↩, hidden until a link to it is followed.
  ///
  ///   el     the definition: a reference's li, or a symbol's tr
  ///   id     its id: ref-2, sym-6
  ///   into   where the ↩ goes: the li itself, or the row's last cell
  function makeTarget(el, id, into) {
    el.id = id;
    var back = document.createElement("a");
    back.className = "m-back";
    back.setAttribute("aria-label", "Back to the text");
    back.textContent = "↩";
    back.hidden = true;
    into.appendChild(back);
    backs[id] = back;
  }

  // 1. the references: the list right after "## References"; its entries ref-1, ref-2, ...
  var refHeading = content.querySelector("h2#references");
  var refList = refHeading && refHeading.nextElementSibling;
  if (!refList || refList.tagName !== "OL") refList = null;
  var refCount = 0;
  if (refList) {
    Array.prototype.slice.call(refList.children).forEach(function (li) {
      makeTarget(li, "ref-" + (++refCount), li);
    });
  }

  // 2. the names tables: each row an id, sym-1, sym-2, ... across the page's tables
  var nameTables = Array.prototype.slice.call(content.querySelectorAll("table")).filter(function (table) {
    var first = table.querySelector("thead th");
    return first && first.textContent.trim().toLowerCase() === "symbol";
  });
  var rowCount = 0;
  nameTables.forEach(function (table) {
    table.querySelectorAll("tbody tr").forEach(function (tr) {
      makeTarget(tr, "sym-" + (++rowCount), tr.lastElementChild);
    });
  });

  var linkCount = 0;   // the links made so far, both kinds: def-1, def-2, ... the ids the ↩ come back to

  /// Makes a link to a definition.
  ///
  ///   kind     "m-cite" or "m-sym"
  ///   target   the definition's id
  function defLink(kind, target) {
    var a = document.createElement("a");
    a.className = kind;
    a.id = "def-" + (++linkCount);
    a.href = "#" + target;
    return a;
  }

  /// Turns the citations in one text node into links; leaves the node as it is when it has none.
  ///
  ///   node   a text node with a "[" in it, outside code, math, links and the reference list
  function linkCitations(node) {
    // Math is still TeX text, \( \) and \[ \], when MathJax is not there: the pattern matches it first so that its
    // brackets stay as they are. A bracket with a number outside 1 to refCount ([0], [128], [1, 0, 0, 0]) is not
    // a citation.
    var text = node.textContent;
    var pattern = /\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]|\[(\d+(?:\s*[,–-]\s*\d+)*)\]/g;
    var frag = document.createDocumentFragment();
    var last = 0, found = false, m;
    while ((m = pattern.exec(text))) {
      if (!m[1]) continue;
      var parts = m[1].split(/(\s*[,–-]\s*)/);   // numbers at even places, the separators as written between
      var bad = parts.some(function (part, i) { return i % 2 === 0 && (+part < 1 || +part > refCount); });
      if (bad) continue;
      frag.appendChild(document.createTextNode(text.slice(last, m.index)));
      if (parts.length === 1) {
        var a = defLink("m-cite", "ref-" + parts[0]);
        a.textContent = m[0];
        frag.appendChild(a);
      } else {
        frag.appendChild(document.createTextNode("["));
        parts.forEach(function (part, i) {
          if (i % 2) { frag.appendChild(document.createTextNode(part)); return; }
          var one = defLink("m-cite", "ref-" + part);
          one.textContent = part;
          frag.appendChild(one);
        });
        frag.appendChild(document.createTextNode("]"));
      }
      last = pattern.lastIndex;
      found = true;
    }
    if (!found) return;
    frag.appendChild(document.createTextNode(text.slice(last)));
    node.parentNode.replaceChild(frag, node);
  }

  /// Links the citations in every text node of the text column, but not in code, math, links or the references.
  function linkAllCitations() {
    // The text nodes are collected first: linking changes the tree the walk is on.
    var walker = document.createTreeWalker(content, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        if (n.textContent.indexOf("[") < 0 || refList.contains(n)) return NodeFilter.FILTER_REJECT;
        var skip = n.parentElement.closest("pre, code, a, script, style, mjx-container, .MathJax, #markdown-toc");
        return skip ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      }
    });
    var nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(linkCitations);
  }

  /// Gives one key for the ways a symbol is written: no spaces, no \  \, \; \! \:, _{t} written _t, no outer { }.
  ///
  ///   tex   one formula's TeX, without its \( \), or one piece's (MathJax's data-latex)
  function texKey(tex) {
    // _{t} as _t, and _{\text{max}} as _\text{max}: MathJax's pieces carry the braces, a table often does not
    var key = tex.replace(/\\[ ,;!:]|\s+/g, "").replace(/([_^])\{(\\?[A-Za-z0-9*']+)\}/g, "$1$2")
      .replace(/([_^])\{(\\(?:text|mathrm)\{[^{}]*\})\}/g, "$1$2");
    return enclosed(key) ? key.slice(1, -1) : key;
  }

  /// Tells whether a key is one { } group, as {\text{out}}: its first { closes at its last character.
  ///
  ///   key   a key, through texKey's other rules
  function enclosed(key) {
    if (key.charAt(0) !== "{") return false;
    for (var depth = 0, i = 0; i < key.length; i++) {
      depth += key.charAt(i) === "{" ? 1 : key.charAt(i) === "}" ? -1 : 0;
      if (depth === 0) return i === key.length - 1;
    }
    return false;
  }

  /// Gives the symbols a names table's first cell defines, as keys.
  ///
  ///   key   the cell's formula, through texKey: "\mu,v_t" defines \mu and v_t; "\kappa=h_\max/h_\min" defines \kappa
  function symbolsOf(key) {
    // Only a comma or an = outside brackets counts: [j=t] is one symbol. A function, L(\theta), also defines its
    // name alone, L: inside a formula, its name and its argument are separate pieces.
    var out = [], cur = "", depth = 0, named = false;

    /// Adds the symbol read so far, and a function's name alone.
    function push() {
      if (!cur) return;
      out.push(cur);
      var call = /^(.+?)\(.*\)$/.exec(cur);
      if (call) out.push(call[1]);
      cur = "";
    }

    for (var i = 0; i < key.length; i++) {
      var ch = key[i];
      if ("{([".indexOf(ch) >= 0) depth++;
      else if ("})]".indexOf(ch) >= 0) depth--;
      if (depth === 0 && ch === ",") { push(); named = false; continue; }
      if (depth === 0 && ch === "=") { named = true; continue; }
      if (!named) cur += ch;
    }
    push();
    return out;
  }

  /// Tells whether a piece of a formula is followed at once by a name: a letter, maybe with a sub- or superscript.
  ///
  ///   piece   an element of MathJax's output
  function startsName(piece) {
    // skipped: a place a line may break, and the invisible times MathJax puts between d and y in dy (an
    // operator with no TeX of its own)
    var next = piece.nextElementSibling;
    while (next && (next.tagName === "MJX-BREAK" || (next.tagName === "MJX-MO" && !next.hasAttribute("data-latex")))) {
      next = next.nextElementSibling;
    }
    return !!next && /^MJX-(MI|MSUB|MSUP|MSUBSUP)$/.test(next.tagName);
  }

  /// Links every symbol of a names table, in every formula of the text, to its row.
  function linkSymbols() {
    // MathJax's own list of the formulas it typeset: each one's TeX and the element it became, whose pieces
    // (mjx-mi, mjx-msub, ...) each carry their own TeX in data-latex.
    if (!nameTables.length || !(window.MathJax && MathJax.startup && MathJax.startup.document)) return;
    var items = Array.from(MathJax.startup.document.math).filter(function (item) {
      return item.typesetRoot && content.contains(item.typesetRoot);
    });

    // 1. the definitions: the formulas in the tables' first column
    var rowOf = {};   // a symbol's key → its row's id
    var defining = [];
    items.forEach(function (item) {
      var td = item.typesetRoot.closest("td");
      if (!td || td.cellIndex !== 0 || nameTables.indexOf(td.closest("table")) < 0) return;
      defining.push(item);
      symbolsOf(texKey(item.math)).forEach(function (k) { if (!(k in rowOf)) rowOf[k] = td.parentElement.id; });
    });
    var gradientKey = Object.keys(rowOf).filter(function (k) { return /^d[A-Za-z]$/.test(k); })[0];
    var gradientRow = gradientKey ? rowOf[gradientKey] : null;   // the row of da (or dv): d before a name

    // 2. the uses, in every formula but the definitions and those in a heading, a link or the contents
    items.forEach(function (item) {
      var root = item.typesetRoot;
      if (defining.indexOf(item) >= 0 || root.closest("a, h1, h2, h3, h4, h5, h6, #markdown-toc")) return;

      // a. an inline formula that is one symbol alone, \(\eta\): a link around it, one stop for the keyboard
      var row = item.display ? null : rowOf[texKey(item.math)];
      if (!row && !item.display && texKey(item.math) === "d" && !rowOf.d) row = gradientRow;   // the d of dS, alone
      if (row) {
        var a = defLink("m-sym", row);
        root.parentNode.insertBefore(a, root);
        a.appendChild(root);
        return;
      }

      // b. any other formula: each piece that is a symbol, marked. A link inside MathJax's output would break
      // its layout, whose rules go from a piece to its children. The pieces come outermost first, so h_{\max}
      // is one symbol, not h with \max, and \mu^2 marks its \mu.
      root.querySelectorAll("[data-latex]").forEach(function (piece) {
        var pieceKey = texKey(piece.getAttribute("data-latex"));
        // MathJax sometimes labels a piece with a script by its script alone (W^\top as \top, N_\text{max} as
        // \text{max}): such a label is not the piece's name, so it must not find the row of \top
        var scripted = /^MJX-MSU(B|P|BSUP)$/.test(piece.tagName), base = scripted && piece.firstElementChild;
        var baseKey = base && base.hasAttribute("data-latex") ? texKey(base.getAttribute("data-latex")) : null;
        var labelled = !(scripted && baseKey && pieceKey.indexOf(baseKey) !== 0);
        var pieceRow = labelled ? rowOf[pieceKey] : null;
        // ⊤ is labelled top: a name of more than one letter, without its backslash
        if (!pieceRow && piece.tagName === "MJX-MI" && /^[a-z]{2,}$/.test(pieceKey)) pieceRow = rowOf["\\" + pieceKey];
        // A d right before a name is a gradient's prefix, dS = ∂L/∂S, where the table has that row ("da" or
        // "dv": d and one letter); a d alone keeps its own row (a head size, a step), and where there is no
        // such row, every d is the derivative's: the d of d/dx too
        if (pieceKey === "d" && gradientRow && (startsName(piece) || !rowOf.d)) pieceRow = gradientRow;
        // A subscripted name with a power, \beta_1^t or u_i^\top: the row of the name without its power
        if (!pieceRow && labelled && piece.tagName === "MJX-MSUBSUP") {
          pieceRow = rowOf[pieceKey.replace(/\^(\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z0-9*'])/, "")];
        }
        // A subscripted name labelled by its script: rebuilt from the base and the subscript. For N_\text{max} the
        // label is the subscript's TeX (its own part says only {max}); for u_i^\top, the script's last part is
        if (!pieceRow && baseKey && /^MJX-MSUB(SUP)?$/.test(piece.tagName)) {
          var scripts = piece.querySelectorAll(":scope > mjx-script > [data-latex]");
          var subscripts = [pieceKey];
          if (scripts.length) subscripts.push(texKey(scripts[scripts.length - 1].getAttribute("data-latex")));
          subscripts.forEach(function (subscript) {
            pieceRow = pieceRow || rowOf[texKey(baseKey + "_{" + subscript + "}")];
          });
        }
        // An operator inside a script is part of a name, \max in h_{\max}: not the function's row
        if (piece.tagName === "MJX-MO" && piece.closest("mjx-script")) pieceRow = null;
        if (!pieceRow || piece.parentElement.closest(".m-sym-part")) return;
        piece.classList.add("m-sym-part");
        piece.id = "def-" + (++linkCount);
        piece.setAttribute("data-href", "#" + pieceRow);
      });
    });
  }

  var LINKS = "a.m-cite, a.m-sym, .m-sym-part";   // the links to definitions, both kinds, and the marked pieces

  /// Gives where a link to a definition goes: its href, or a marked piece's data-href.
  ///
  ///   el   one of LINKS
  function hrefOf(el) { return el.getAttribute("href") || el.getAttribute("data-href"); }

  // ── links to definitions: the preview ──────────────────────────────────────

  var pop = document.createElement("div");   // the definition under the link hovered or focused; one for the page
  pop.className = "m-pop";
  pop.hidden = true;
  pop.setAttribute("role", "tooltip");
  document.body.appendChild(pop);
  var popFor = null;      // the link the preview is showing
  var popTimer = null;    // hides the preview, unless the pointer reaches it first

  /// Fills the preview with a definition: a reference as "[2] ...", a symbol's row as its symbol and meaning.
  ///
  ///   target   the reference's li or the symbol's tr
  function fillPreview(target) {
    pop.innerHTML = "";
    var parts = target.tagName === "LI"
      ? [document.createTextNode("[" + target.id.slice(4) + "] ")].concat(Array.prototype.slice.call(target.childNodes))
      : [target.cells[0], document.createTextNode(" — "), target.cells[1]];
    parts.forEach(function (part) {
      if (!part) return;
      if (part.nodeType === 1 && part.tagName === "TD") {
        var span = document.createElement("span");
        span.className = part.cellIndex === 0 ? "m-pop__symbol" : "";
        Array.prototype.slice.call(part.childNodes).forEach(function (n) { span.appendChild(n.cloneNode(true)); });
        pop.appendChild(span);
      } else {
        pop.appendChild(part.cloneNode(true));
      }
    });
    pop.querySelectorAll(".m-back, [id]").forEach(function (n) {
      if (n.classList.contains("m-back")) n.remove(); else n.removeAttribute("id");
    });
  }

  /// Shows the preview of a link's definition under the link, or above it where the window has no room below.
  ///
  ///   a   one of LINKS
  function showPreview(a) {
    clearTimeout(popTimer);
    var target = document.getElementById(hrefOf(a).slice(1));
    if (!target) return;
    if (popFor !== a) { fillPreview(target); popFor = a; }
    pop.hidden = false;
    var r = a.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
    var top = r.bottom + 8 + h > window.innerHeight && r.top - 8 - h > 0 ? r.top - 8 - h : r.bottom + 8;
    pop.style.left = Math.max(12, Math.min(r.left, window.innerWidth - w - 12)) + "px";
    pop.style.top = top + "px";
  }

  /// Hides the preview.
  function hidePreview() { clearTimeout(popTimer); pop.hidden = true; popFor = null; }

  /// Hides the preview in a moment, time enough for the pointer to move onto it.
  function hidePreviewSoon() { clearTimeout(popTimer); popTimer = setTimeout(hidePreview, 180); }

  // ── links to definitions: start ────────────────────────────────────────────

  /// Makes both kinds of link.
  function linkAll() {
    if (refList) linkAllCitations();
    linkSymbols();
  }

  if (refList || nameTables.length) {
    // 1. the links, once MathJax has typeset the page: it holds on to the text nodes it found math in, and
    // replacing one under it stops its typesetting with the math left as TeX; the symbols' links need its list
    // of formulas too. Without MathJax: the citations at once, no symbols.
    var mathDone = window.MathJax && MathJax.startup && MathJax.startup.promise;
    if (mathDone) mathDone.then(linkAll, linkAll); else linkAll();

    // 2. following a link or a marked piece: the jump, and its definition's ↩ pointed back to it. Taken here, in
    // the capture phase before anything else: MathJax takes a click on a formula for its own (it focuses the
    // formula's speech and stops the click), so a symbol's link would not go anywhere. A click with a modifier
    // is left to the browser.
    document.addEventListener("click", function (e) {
      var a = e.target.closest && e.target.closest(LINKS);
      if (!a || !content.contains(a) || e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      e.stopPropagation();
      hidePreview();
      var href = hrefOf(a);
      var back = backs[href.slice(1)];
      if (back) { back.href = "#" + a.id; back.hidden = false; }
      // The same hash again does not scroll: the definition is scrolled to by hand then.
      if (location.hash === href) document.getElementById(href.slice(1)).scrollIntoView();
      else location.hash = href;
    }, true);

    // 3. the preview: on hover or keyboard focus; kept while the pointer is on it; gone on scroll or Escape
    content.addEventListener("mouseover", function (e) {
      var a = e.target.closest(LINKS);
      if (a) showPreview(a);
    });
    content.addEventListener("mouseout", function (e) {
      if (e.target.closest(LINKS)) hidePreviewSoon();
    });
    content.addEventListener("focusin", function (e) {
      var a = e.target.closest(LINKS);
      if (a) showPreview(a);
    });
    content.addEventListener("focusout", hidePreviewSoon);
    pop.addEventListener("mouseenter", function () { clearTimeout(popTimer); });
    pop.addEventListener("mouseleave", hidePreviewSoon);
    window.addEventListener("scroll", function () { if (!pop.hidden) hidePreview(); }, { passive: true });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") hidePreview(); });
  }

  // ── the PDF: the page on paper, through the browser's print dialog ─────────

  // The paper's text column, in ems of the text: 180 mm (A4 less the margins of _modern.scss's @page) at 10.5 pt
  // is 48.6 em; a little less, to be safe. An equation's width in these ems is the same on screen and on paper.
  var PAPER_EM = 47;
  var unfolded = [];      // the folded boxes opened for the paper, folded again after it
  var shrunk = [];        // the display equations made smaller to fit the paper, their size given back after it
  var screenTitle = "";   // the tab's title, given back after printing

  /// Gives a file name from a title, safe on Windows: no ": / \ * ? \" < > |", which Windows refuses or (a colon)
  /// turns into a hidden stream, leaving a file without .pdf; no dots, which a browser may take for the extension;
  /// 90 characters at most, cut at a space.
  ///
  ///   title   the page's title, e.g. "mma.sync, part 1: what it is, ..."
  function fileName(title) {
    var name = title
      .replace(/\s*:\s*/g, " - ")             // "AdamW: a step" -> "AdamW - a step"
      .replace(/[\/\\*?"<>|.]+/g, " ")       // the rest of what Windows or the extension would trip on
      .replace(/\s+/g, " ").trim();
    if (name.length > 90) name = name.slice(0, 90).replace(/\s+\S*$/, "");
    return name.replace(/[\s,;-]+$/, "") || "document";
  }

  /// Puts the file name in the document's title, which the browser offers as the PDF's name; keeps the tab's own.
  function useFileName() {
    var h1 = document.querySelector(".page__title");
    if (!h1 || !h1.textContent.trim()) return;
    if (!screenTitle) screenTitle = document.title;
    document.title = fileName(h1.textContent);
  }

  // The Save as PDF button (posts and research reports, single.html): the title changed first, since the browser
  // reads it the moment printing is asked for, before "beforeprint"; then the print dialog.
  document.querySelectorAll("[data-print]").forEach(function (b) {
    b.addEventListener("click", function () { useFileName(); window.print(); });
  });

  // Before printing, from the button or the browser's own Print: every folded box open, every equation within
  // the paper's width, and the file name in the title (too late for some browsers' Print: then the button's).
  window.addEventListener("beforeprint", function () {
    unfolded = Array.prototype.slice.call(content.querySelectorAll("details:not([open])"));
    unfolded.forEach(function (d) { d.open = true; });
    var em = parseFloat(getComputedStyle(content).fontSize);
    content.querySelectorAll("mjx-container[display='true']").forEach(function (eq) {
      var math = eq.firstElementChild;   // mjx-math: the equation's own width, however much of it the box shows
      var width = math ? math.getBoundingClientRect().width / em : 0;
      if (width > PAPER_EM) { eq.style.zoom = (PAPER_EM / width).toFixed(3); shrunk.push(eq); }
    });
    useFileName();
  });

  // After printing: the boxes folded again, the equations their size, the tab's title back.
  window.addEventListener("afterprint", function () {
    unfolded.forEach(function (d) { d.open = false; });
    unfolded = [];
    shrunk.forEach(function (eq) { eq.style.zoom = ""; });
    shrunk = [];
    if (screenTitle) document.title = screenTitle;
    screenTitle = "";
  });

  if (!isPost) return;   // the rest is for posts only

  // ── progress bar and back-to-top ───────────────────────────────────────────

  var bar = document.createElement("div");   // the reading progress, along the top of the window
  bar.className = "m-progress";
  document.body.appendChild(bar);

  var top = document.createElement("button");   // shown once the page has scrolled 900 px
  top.type = "button";
  top.className = "m-top";
  top.setAttribute("aria-label", "Back to top");
  top.innerHTML = "&uarr;";
  top.addEventListener("click", function () { window.scrollTo({ top: 0, behavior: "smooth" }); });
  document.body.appendChild(top);

  // ── the contents: a folding box in the post, a rail beside it ──────────────

  var toc = document.getElementById("markdown-toc");   // kramdown's {:toc} list; none: no box, no rail
  var rail = null;
  var links = [];      // the rail's links
  var targets = [];    // {a: a rail link, el: the heading it goes to}, in the page's order
  if (toc) {
    // 1. the box: the list folded into one line, "Contents · N sections"
    var count = toc.querySelectorAll(":scope > li").length;
    var details = document.createElement("details");
    details.className = "m-toc";
    var summary = document.createElement("summary");
    summary.innerHTML = "Contents <span class=\"m-toc__count\">" + count + " sections</span>";
    toc.parentNode.insertBefore(details, toc);
    details.appendChild(summary);
    details.appendChild(toc);

    // 2. the rail: a copy of the list, two levels at most, fixed beside the text
    rail = document.createElement("nav");
    rail.className = "m-rail";
    rail.setAttribute("aria-label", "On this page");
    rail.innerHTML = "<p class=\"m-rail__title\">On this page</p>";
    var copy = toc.cloneNode(true);
    copy.removeAttribute("id");
    copy.querySelectorAll("ul ul").forEach(function (deep) { deep.remove(); });
    rail.appendChild(copy);
    document.body.appendChild(rail);

    // 3. each rail link with the heading it goes to, for the scroll to mark
    links = Array.prototype.slice.call(rail.querySelectorAll("a"));
    links.forEach(function (a) {
      var id = decodeURIComponent((a.getAttribute("href") || "").slice(1));
      var t = document.getElementById(id);
      if (t) targets.push({ a: a, el: t });
    });
  }

  /// Puts the rail 40 px right of the text column, up to 260 px wide; hides it where less than 180 px is left.
  function placeRail() {
    if (!rail) return;
    // From the text column, not article.page: the article's box runs wider than the text.
    var r = content.getBoundingClientRect();
    var left = r.right + 40;
    var width = Math.min(260, window.innerWidth - left - 24);
    if (width >= 180) {
      rail.style.left = left + "px";
      rail.style.width = width + "px";
      rail.classList.add("is-shown");
    } else {
      rail.classList.remove("is-shown");
    }
  }

  var ticking = false;   // a frame is already asked for: the scroll's work waits for it

  /// Moves the progress bar and back-to-top, and marks the rail's current section; once a frame at most.
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      // 1. progress: how far the text has scrolled, full when its end is 60% of the way up the window
      var r = content.getBoundingClientRect();
      var total = r.height - window.innerHeight * 0.6;
      var done = Math.min(1, Math.max(0, -r.top / Math.max(1, total)));
      bar.style.transform = "scaleX(" + done + ")";
      top.classList.toggle("is-shown", window.scrollY > 900);

      // 2. the current section: the last heading above the window's top quarter; kept in view inside the rail
      if (targets.length && rail.classList.contains("is-shown")) {
        var line = window.innerHeight * 0.25, current = targets[0];
        for (var i = 0; i < targets.length; i++) {
          if (targets[i].el.getBoundingClientRect().top <= line) current = targets[i]; else break;
        }
        links.forEach(function (a) { a.classList.toggle("is-active", a === current.a); });
        var ar = current.a.getBoundingClientRect(), rr = rail.getBoundingClientRect();
        if (ar.top < rr.top || ar.bottom > rr.bottom) current.a.scrollIntoView({ block: "nearest" });
      }
    });
  }

  // ── start ──────────────────────────────────────────────────────────────────

  // Placed now and again on load: images and MathJax can move the text column once they arrive.
  placeRail();
  onScroll();
  window.addEventListener("resize", function () { placeRail(); onScroll(); });
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("load", placeRail);
})();
