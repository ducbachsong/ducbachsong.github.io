// reader.js — the reading aids: figures, heading links, copy buttons; on posts, the contents, a rail, progress, back-to-top.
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
