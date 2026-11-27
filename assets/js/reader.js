// Reading aids for posts: the contents as a folding box and a rail beside the
// text that follows the scroll, a progress bar, back-to-top, heading links,
// figure captions and zoom, and copy buttons on code. Plain JS, no jQuery.
(function () {
  "use strict";

  var content = document.querySelector(".page__content");
  if (!content) return;
  var isPost = !!document.querySelector(".page__meta-line, .page__date") && !document.querySelector(".archive__item");

  // ---- figures: a paragraph that starts with an image. Its caption, an italic
  // line, is either in the same paragraph (no blank line between them in the
  // markdown) or the next one; either way it becomes its own caption paragraph.
  function onlyEm(nodes) {
    var ems = nodes.filter(function (n) { return n.nodeType === 1; });
    var text = nodes.filter(function (n) { return n.nodeType === 3 && n.textContent.trim() !== ""; });
    return ems.length === 1 && ems[0].tagName === "EM" && text.length === 0 ? ems[0] : null;
  }
  content.querySelectorAll("p > img").forEach(function (img) {
    var p = img.parentElement;
    if (p.firstElementChild !== img) return;
    var rest = Array.prototype.slice.call(p.childNodes).filter(function (n) { return n !== img && n.tagName !== "BR"; });
    var em = onlyEm(rest);
    if (rest.some(function (n) { return n.nodeType === 1 || n.textContent.trim() !== ""; }) && !em) return;
    p.classList.add("m-figure");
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
    img.addEventListener("click", function () {
      var box = document.createElement("div");
      box.className = "m-lightbox";
      var big = document.createElement("img");
      big.src = img.currentSrc || img.src;
      big.alt = img.alt;
      box.appendChild(big);
      function close() { box.remove(); document.removeEventListener("keydown", onKey); }
      function onKey(e) { if (e.key === "Escape") close(); }
      box.addEventListener("click", close);
      document.addEventListener("keydown", onKey);
      document.body.appendChild(box);
    });
  });

  // ---- heading links
  content.querySelectorAll("h2[id], h3[id], h4[id]").forEach(function (h) {
    var a = document.createElement("a");
    a.className = "m-anchor";
    a.href = "#" + h.id;
    a.setAttribute("aria-label", "Link to this section");
    a.textContent = "#";
    h.appendChild(a);
  });

  // ---- copy buttons on code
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

  // ---- buttons that copy a value (the contact page's email)
  document.querySelectorAll("[data-copy]").forEach(function (b) {
    b.addEventListener("click", function () {
      var label = b.textContent;
      navigator.clipboard.writeText(b.getAttribute("data-copy")).then(function () {
        b.textContent = "Copied";
        setTimeout(function () { b.textContent = label; }, 1400);
      });
    });
  });

  if (!isPost) return;

  // ---- progress bar and back-to-top
  var bar = document.createElement("div");
  bar.className = "m-progress";
  document.body.appendChild(bar);

  var top = document.createElement("button");
  top.type = "button";
  top.className = "m-top";
  top.setAttribute("aria-label", "Back to top");
  top.innerHTML = "&uarr;";
  top.addEventListener("click", function () { window.scrollTo({ top: 0, behavior: "smooth" }); });
  document.body.appendChild(top);

  // ---- the contents
  var toc = document.getElementById("markdown-toc");
  var rail = null, links = [], targets = [];
  if (toc) {
    var count = toc.querySelectorAll(":scope > li").length;
    var details = document.createElement("details");
    details.className = "m-toc";
    var summary = document.createElement("summary");
    summary.innerHTML = "Contents <span class=\"m-toc__count\">" + count + " sections</span>";
    toc.parentNode.insertBefore(details, toc);
    details.appendChild(summary);
    details.appendChild(toc);

    rail = document.createElement("nav");
    rail.className = "m-rail";
    rail.setAttribute("aria-label", "On this page");
    rail.innerHTML = "<p class=\"m-rail__title\">On this page</p>";
    var copy = toc.cloneNode(true);
    copy.removeAttribute("id");
    copy.querySelectorAll("ul ul").forEach(function (deep) { deep.remove(); });   // two levels at most
    rail.appendChild(copy);
    document.body.appendChild(rail);

    links = Array.prototype.slice.call(rail.querySelectorAll("a"));
    links.forEach(function (a) {
      var id = decodeURIComponent((a.getAttribute("href") || "").slice(1));
      var t = document.getElementById(id);
      if (t) targets.push({ a: a, el: t });
    });
  }

  function placeRail() {
    if (!rail) return;
    var r = content.getBoundingClientRect();   // the text column; the article box runs wider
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

  var ticking = false;
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      var r = content.getBoundingClientRect();
      var total = r.height - window.innerHeight * 0.6;
      var done = Math.min(1, Math.max(0, -r.top / Math.max(1, total)));
      bar.style.transform = "scaleX(" + done + ")";
      top.classList.toggle("is-shown", window.scrollY > 900);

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

  placeRail();
  onScroll();
  window.addEventListener("resize", function () { placeRail(); onScroll(); });
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("load", placeRail);
})();
