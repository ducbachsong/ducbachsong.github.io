// make-pdfs.mjs — a PDF of every post and research report, in files/pdf/, printed by Edge or Chrome from a build.
//
//   node scripts/make-pdfs.mjs <built site folder> [--all]
//
// The folder is a production build (jekyll build -d <folder>), so the PDFs' links point to the real site. Each page
// is opened at its real address with every request to the site answered from the folder, so the build's own CSS
// and scripts are used, not the live site's. A page is printed again only when it, the CSS or reader.js changed
// (files/pdf/.made.json keeps what each PDF was made from); --all prints them all.

import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// ── the setup ───────────────────────────────────────────────────────────────

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const site = process.argv[2] && resolve(process.argv[2]);
const all = process.argv.includes("--all");
if (!site || !existsSync(join(site, "index.html"))) {
  console.error("usage: node scripts/make-pdfs.mjs <built site folder> [--all]");
  process.exit(1);
}

const origin = readFileSync(join(repo, "_config.yml"), "utf8").match(/^url\s*:\s*(\S+)/m)[1].replace(/\/$/, "");
const out = join(repo, "files", "pdf");
const madePath = join(out, ".made.json");
const made = existsSync(madePath) ? JSON.parse(readFileSync(madePath, "utf8")) : {};

const BROWSERS = [
  process.env.BROWSER,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/microsoft-edge",
];
const browser = BROWSERS.find((b) => b && existsSync(b));
if (!browser) { console.error("no Chrome or Edge found; set BROWSER to one"); process.exit(1); }

const TYPES = { ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript",
  ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
  ".webp": "image/webp", ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf", ".json": "application/json",
  ".xml": "application/xml", ".ico": "image/x-icon", ".pdf": "application/pdf" };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const hash = (...parts) => createHash("sha256").update(parts.join("\0")).digest("hex").slice(0, 16);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/// Gives the file of the build that answers a URL of the site, or null: "/x/" is x/index.html; ?v= is dropped.
function fileFor(url) {
  const path = decodeURIComponent(new URL(url).pathname);
  let file = join(site, path);
  if (path.endsWith("/")) file = join(file, "index.html");
  else if (!extname(path) && existsSync(join(file, "index.html"))) file = join(file, "index.html");
  return file.startsWith(site) && existsSync(file) ? file : null;
}

// ── the pages ───────────────────────────────────────────────────────────────

// Every post and research report: posts/<name>/index.html and research/<name>/index.html of the build.
const pages = [];
for (const dir of ["posts", "research"]) {
  if (!existsSync(join(site, dir))) continue;
  for (const name of readdirSync(join(site, dir))) {
    if (existsSync(join(site, dir, name, "index.html"))) pages.push({ path: `/${dir}/${name}/`, pdf: join(out, dir, name + ".pdf") });
  }
}

// What a PDF depends on: its page, the CSS and reader.js. Not the build-time ?v=, nor the PDF button, which turns
// from Save into View once the PDF is there and is not on paper anyway.
const shared = ["assets/css/main.css", "assets/js/reader.js"].map((f) => readFileSync(join(site, f), "utf8")).join("\0");
for (const p of pages) {
  const html = readFileSync(fileFor(origin + p.path), "utf8").replace(/\?v=\d+/g, "").replace(/<div class="m-pdf">[\s\S]*?<\/div>/, "");
  p.key = hash(html, shared);
}
const todo = pages.filter((p) => all || made[p.path] !== p.key || !existsSync(p.pdf));
console.log(`${pages.length} pages, ${todo.length} to print`);
if (!todo.length) process.exit(0);

// ── the browser ─────────────────────────────────────────────────────────────

const port = 9300 + Math.floor(Math.random() * 400);
const profile = mkdtempSync(join(tmpdir(), "make-pdfs-"));
const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });

/// Closes the browser, its helper processes too, and removes its profile.
function quit(code) {
  if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"]);
  else proc.kill("SIGKILL");
  try { rmSync(profile, { recursive: true, force: true }); } catch {}
  process.exit(code);
}

let targets;
for (let i = 0; i < 60 && !targets; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(250); }
}
if (!targets) { console.error("the browser did not start"); quit(1); }
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));

let nextId = 0;
const waiting = new Map();
const listeners = {};
ws.addEventListener("message", (e) => {
  const m = JSON.parse(e.data);
  if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); }
  else if (m.method && listeners[m.method]) listeners[m.method](m.params);
});

/// Sends one DevTools command and gives its result; an error stops the script.
async function send(method, params = {}) {
  const m = await new Promise((r) => { const id = ++nextId; waiting.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
  if (m.error) { console.error(method, m.error.message); quit(1); }
  return m.result;
}

/// Runs an expression in the page, promises awaited, and gives its value.
async function run(expression) {
  const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}

// Every request to the site is answered from the build; the rest (MathJax, fonts) goes out as usual.
listeners["Fetch.requestPaused"] = ({ requestId, request }) => {
  const file = fileFor(request.url);
  const body = file ? readFileSync(file).toString("base64") : "";
  const type = file ? TYPES[extname(file).toLowerCase()] || "application/octet-stream" : "text/plain";
  send("Fetch.fulfillRequest", { requestId, responseCode: file ? 200 : 404, body,
    responseHeaders: [{ name: "Content-Type", value: type }] });
};
await send("Fetch.enable", { patterns: [{ urlPattern: origin + "/*", requestStage: "Request" }] });
await send("Page.enable");

// ── printing ────────────────────────────────────────────────────────────────

let failed = 0;
for (const p of todo) {
  // 1. the page, loaded, its math typeset and its fonts in
  const loaded = new Promise((r) => { listeners["Page.loadEventFired"] = r; });
  await send("Page.navigate", { url: origin + p.path });
  await loaded;
  let title;
  try {
    title = await run(`(async () => {
      if (window.MathJax && MathJax.startup && MathJax.startup.promise) await MathJax.startup.promise;
      await document.fonts.ready;
      await new Promise((r) => setTimeout(r, 800));
      // 2. what printing from the browser does: reader.js unfolds the boxes and fits the equations
      dispatchEvent(new Event("beforeprint"));
      // The PDF's own title is the page's, colons and all: put in <title>, and kept there when printing fires
      // beforeprint again and reader.js puts in the file-name-safe one (meant for the Save dialog, not used here).
      const h1 = document.querySelector(".page__title");
      document.title = h1 ? h1.textContent.trim() : document.title;
      const title = document.title;
      Object.defineProperty(document, "title", { get: () => title, set: () => {} });
      return title;
    })()`);
  } catch (e) {
    console.error(`  ${p.path}: ${e.message}`); failed++; continue;
  }

  // 3. A4, the margins of the CSS's @page, the title and page numbers in the bottom margin, the headings as bookmarks
  const footer = `<div style="width:100%;margin:0 15mm;font:7.5pt -apple-system,'Segoe UI',Arial,sans-serif;color:#8a929b;
    display:flex;justify-content:space-between"><span style="overflow:hidden;white-space:nowrap;text-overflow:ellipsis;
    max-width:80%">${esc(title)}</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`;
  const pdf = await send("Page.printToPDF", { paperWidth: 8.27, paperHeight: 11.69, preferCSSPageSize: true,
    printBackground: true, displayHeaderFooter: true, headerTemplate: "<div></div>", footerTemplate: footer,
    generateDocumentOutline: true, generateTaggedPDF: true });
  const bytes = Buffer.from(pdf.data, "base64");
  if (bytes.subarray(0, 5).toString() !== "%PDF-" || !bytes.subarray(-1024).toString("latin1").includes("%%EOF")) {
    console.error(`  ${p.path}: not a whole PDF`); failed++; continue;
  }
  mkdirSync(dirname(p.pdf), { recursive: true });
  writeFileSync(p.pdf, bytes);
  made[p.path] = p.key;
  console.log(`  ${p.path} -> files/pdf${p.path.replace(/\/$/, "")}.pdf (${(bytes.length / 1024 / 1024).toFixed(1)} MB)`);
}

writeFileSync(madePath, JSON.stringify(made, null, 2) + "\n");
quit(failed ? 1 : 0);
