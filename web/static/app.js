/* 西夏文 OCR —— 识别与校对页面
 * 西夏字在 Unicode 辅助平面，JS 字符串里是两个 UTF-16 单元：凡是按“字”处理的地方一律用 Array.from。
 * 界面文字都从 i18n.js 取（t、put）；换语言时收到 langchange，把脚本拼出来的部分重画一遍。
 */
"use strict";

const $ = (s) => document.querySelector(s);
const { t, put } = I18N;
const LOW = 0.6;                         // 低于这个概率的字标黄
const store = {
  get(k, d) { try { const v = localStorage.getItem("tocr." + k); return v === null ? d : v; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("tocr." + k, v); } catch { /* 隐私模式 */ } },
};

const S = {
  client: store.get("client", null),
  doc: null, kind: null, pages: 1, name: "", page: 1,
  results: {},          // 页码 → 识别结果
  marks: {},            // "页:行" → {action, text}
  sel: -1,              // 当前校对的行
  chip: -1,             // 选中的字（查字结果会替换它）
  caret: null,          // 输入框里最后的光标位置
  zoom: "fit",
  lookup: null,         // 查字表（数组，查字用）
  dict: null,           // 查字表（字 → 条目，释义和悬停提示用）
  lookupP: null,        // 正在加载查字表的 Promise
  info: null,
  pollTimer: null,
  pollGen: 0,           // 每次翻页加一；旧的长轮询回来时对不上就丢掉
  imgFor: null,         // 页面图已经在显示的是哪一页（"文档:页"）
  cells: null,          // 竖排列在行图里每个字的位置（行图按字重排成一行，见 drawColumn）
};
if (!S.client) {
  S.client = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));
  store.set("client", S.client);
}

/* ---------------------------------------------------------------- 工具 */
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch { /* 非 JSON */ }
  if (!r.ok) throw new Error((data && data.error) ? I18N.server(data.error) : t("err.server", { s: r.status }));
  return data;
}
let toastTimer;
function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (err ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = "toast" + (err ? " err" : "")), err ? 4200 : 2200);
}
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const chars = (s) => Array.from(s || "");
const isTangut = (ch) => { const c = ch.codePointAt(0); return c >= 0x17000 && c <= 0x18dff; };
const pct = (p) => (p >= 0.995 ? ">99" : p < 0.01 ? "<1" : Math.round(p * 100)) + "%";
async function copyText(s) {
  try { await navigator.clipboard.writeText(s); return true; } catch { /* 不是 https 时没有剪贴板接口，退回老办法 */ }
  const ta = Object.assign(document.createElement("textarea"), { value: s, readOnly: true });
  ta.style.cssText = "position:fixed;top:0;left:0;opacity:0";
  document.body.append(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { /* */ }
  ta.remove();
  return ok;
}

/* ---------------------------------------------------------------- 服务器设置（同意书里写的保留时长） */
async function loadInfo() {
  try {
    S.info = await api("/api/info");
    renderInfo();
  } catch { /* 不是必须的 */ }
}
function renderInfo() {
  if (!S.info) return;
  put($("#retention"), "consent.p", { h: S.info.limits.retention_hours });
  // 查字表（拟音、释义）不随仓库发布：服务器上没有时，查字、逐字释义和悬停释义都不显示
  const off = noLookup();
  $("#lookup").hidden = $("#gloss").hidden = $("#hoverBtn").hidden = off;
  if (off) hov.on = false;
}
const noLookup = () => !!(S.info && S.info.features && S.info.features.lookup === false);

/* ---------------------------------------------------------------- 上传 */
function upload(file) {
  if (!file) return;
  const bar = $("#upBar"), fill = bar.querySelector("i");
  bar.hidden = false;
  fill.style.width = "0";
  put($("#dropTitle"), "drop.uploading", { name: file.name || t("drop.image") });
  const fd = new FormData();
  fd.append("file", file, file.name || "paste.png");
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) fill.style.width = (e.loaded / e.total * 100) + "%"; };
  xhr.onload = () => {
    resetDrop();
    let data = null;
    try { data = JSON.parse(xhr.responseText); } catch { /* */ }
    if (xhr.status !== 200) return toast((data && data.error) ? I18N.server(data.error) : t("upload.failed", { s: xhr.status }), true);
    openDoc(data);
  };
  xhr.onerror = () => { resetDrop(); toast(t("upload.network"), true); };
  xhr.send(fd);
}
function resetDrop() {
  $("#upBar").hidden = true;
  put($("#dropTitle"), "drop.title");
}

$("#file").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
const drop = $("#drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files[0]); });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  if (!$("#home").hidden && e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  if ($("#home").hidden) return;
  const f = [...(e.clipboardData?.files || [])].find((f) => f.type.startsWith("image/"));
  if (f) upload(f);
});
$("#sampleBtn").addEventListener("click", async () => {
  try { openDoc(await api("/api/sample", { method: "POST" })); } catch (e) { toast(e.message, true); }
});

/* ---------------------------------------------------------------- 文档与翻页 */
function openDoc(d) {
  Object.assign(S, { doc: d.doc, kind: d.kind, pages: d.pages, name: d.name, results: {}, marks: {} });
  $("#home").hidden = true;
  $("#work").hidden = false;
  $("#docName").textContent = d.name;
  $("#docName").title = d.name;
  $("#pager").hidden = d.pages <= 1;
  $("#pageCount").textContent = d.pages;
  $("#pageInput").max = d.pages;
  history.pushState({ work: true }, "");
  // 趁识别的时候先下载：查字表（释义、悬停提示用）和西夏字体（结果一出来就能显示，不用再等 2 MB 的字体）
  S.infoP.then(() => { if (!noLookup()) loadLookup(); });
  if (document.fonts) document.fonts.load("20px Tangut", "\u{17000}").catch(() => {});
  goPage(1);
}
function goHome() {
  closeEditor();
  clearTimeout(S.pollTimer);
  S.pollGen++;
  $("#work").hidden = true;
  $("#home").hidden = false;
  S.doc = null;
}
$("#newBtn").addEventListener("click", () => history.back());
window.addEventListener("popstate", () => { if (!$("#work").hidden) goHome(); });

async function goPage(n) {
  n = Math.max(1, Math.min(S.pages, n | 0));
  S.page = n;
  $("#pageInput").value = n;
  $("#prevPage").disabled = n <= 1;
  $("#nextPage").disabled = n >= S.pages;
  closeEditor();
  clearTimeout(S.pollTimer);
  const gen = ++S.pollGen;
  $("#lines").innerHTML = "";
  $("#overlay").innerHTML = "";
  put($("#lineCount"), null);
  if (S.results[n]) return render();
  $("#pageImg").removeAttribute("src");
  S.imgFor = null;
  busy("busy.prep");
  try {
    const st = await api(`/api/docs/${S.doc}/pages/${n}/ocr`, { method: "POST" });
    poll(n, st, gen);
  } catch (e) { busy(null); showLinesNote(e.message); toast(e.message, true); }
}
/* 页面图一生成就先显示出来，识别结果到了再叠上行框 */
function showImage(n) {
  const key = `${S.doc}:${n}`;
  if (S.imgFor === key) return;
  S.imgFor = key;
  const img = $("#pageImg");
  img.onload = () => { applyZoom(); drawCrop(); };     // 图没加载完就点了某一行时，行图在这里补画
  img.onerror = () => toast(t("img.failed"), true);
  img.src = `/api/docs/${S.doc}/pages/${n}/image`;
}
/* 长轮询：服务器在状态变化时（开始识别、识别完、排队前移）才返回，最多等 15 秒；
 * 服务器忙、立刻原样返回时隔一秒再问 */
async function poll(n, st, gen) {
  if (gen !== S.pollGen) return;
  if (st.image) showImage(n);
  if (st.status === "done") return fetchResult(n, gen);
  if (st.status === "error") { busy(null); showLinesNote(st.error ? I18N.server(st.error) : t("ocr.failed"), true); return; }
  if (st.status === "queued") busy(st.ahead ? "busy.queue" : "busy.soon", { n: st.ahead });
  else busy("busy.running");
  const t0 = performance.now();
  try {
    const next = await api(`/api/docs/${S.doc}/pages/${n}/status?wait=1`);
    const same = next.status === st.status && next.ahead === st.ahead;
    if (same && performance.now() - t0 < 500) S.pollTimer = setTimeout(() => poll(n, next, gen), 1000);
    else poll(n, next, gen);
  } catch (e) { if (gen === S.pollGen) { busy(null); showLinesNote(e.message); } }
}
async function fetchResult(n, gen) {
  try {
    const r = await api(`/api/docs/${S.doc}/pages/${n}`);
    S.results[n] = r;
    if (gen === S.pollGen && n === S.page) render();
  } catch (e) { busy(null); showLinesNote(e.message); }
}
function busy(key, args) {
  $("#busy").hidden = !key;
  if (key) put($("#busyText"), key, args);
}
function showLinesNote(msg, retry = false) {
  $("#lines").innerHTML = `<li class="empty-note" style="display:block">${esc(msg)}${retry ? `<br><button class="ghost" id="retryBtn" style="margin-top:10px" data-i18n="ocr.retry">${esc(t("ocr.retry"))}</button>` : ""}</li>`;
  if (retry) $("#retryBtn").onclick = () => goPage(S.page);
}
$("#prevPage").addEventListener("click", () => goPage(S.page - 1));
$("#nextPage").addEventListener("click", () => goPage(S.page + 1));
$("#pageInput").addEventListener("change", (e) => goPage(+e.target.value));

/* ---------------------------------------------------------------- 显示结果 */
const res = () => S.results[S.page];
const mark = (i) => S.marks[`${S.page}:${i}`];
const lineText = (i) => { const m = mark(i); return m && m.action === "correct" ? m.text : res().lines[i].text; };

function render() {
  const r = res();
  busy(null);
  showImage(S.page);
  const svg = $("#overlay");
  svg.setAttribute("viewBox", `0 0 ${r.width} ${r.height}`);
  svg.innerHTML = r.lines.map((l, i) => {
    const [x0, y0, x1, y1] = l.box;
    return `<rect data-i="${i}" class="line${l.unread ? " unread" : ""}" x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="3"><title>${esc(t("line.n", { n: i + 1 }))}</title></rect>`;
  }).join("");
  const n = r.lines.filter((l) => !l.unread).length;
  if (r.lines.length) put($("#lineCount"), "lines.count", { n, s: r.seconds }); else put($("#lineCount"), null);
  if (!r.lines.length) return showLinesNote(t("lines.none"));
  $("#lines").innerHTML = r.lines.map((l, i) => `<li data-i="${i}"${l.vertical ? ' class="v"' : ""}>${lineRow(i)}</li>`).join("");
  refreshMarks();
}
function lineRow(i) {
  const l = res().lines[i];
  const m = mark(i);
  let body;
  if (l.unread) body = `<span class="t muted">${esc(t("line.vertical"))}</span>`;   // 没有竖排模型时识别的旧结果
  else if (m && m.action === "correct") body = `<span class="t">${esc(m.text)}</span>`;
  else body = `<span class="t">${l.chars.map((c) => c.p < LOW ? `<span class="low">${esc(c.c)}</span>` : esc(c.c)).join("") || "&nbsp;"}</span>`;
  const badge = m ? `<span class="badge ${m.action}">${esc(t("badge." + m.action))}</span>` : "<span></span>";
  return `<span class="no">${i + 1}</span>${body}${badge}`;
}
function refreshMarks() {
  document.querySelectorAll("#overlay rect").forEach((r) => {
    const i = +r.dataset.i;
    r.classList.toggle("done", !!mark(i));
    r.classList.toggle("sel", i === S.sel);
  });
  document.querySelectorAll("#lines li[data-i]").forEach((li) => li.classList.toggle("sel", +li.dataset.i === S.sel));
}
$("#overlay").addEventListener("click", (e) => { const r = e.target.closest("rect"); if (r) selectLine(+r.dataset.i, "list"); });
$("#lines").addEventListener("click", (e) => { const li = e.target.closest("li[data-i]"); if (li) selectLine(+li.dataset.i, "image"); });

/* 缩放 */
function applyZoom() {
  const viewer = $("#viewer"), img = $("#pageImg"), stage = $("#stage");
  if (!img.naturalWidth) return;
  const fit = Math.max(200, viewer.clientWidth - 32);
  const w = S.zoom === "fit" ? fit : Math.round(fit * S.zoom);
  stage.style.width = w + "px";
}
document.querySelectorAll(".zoom button").forEach((b) => b.addEventListener("click", () => {
  const z = b.dataset.z, cur = S.zoom === "fit" ? 1 : S.zoom;
  S.zoom = z === "fit" ? "fit" : Math.max(0.5, Math.min(5, cur * (z === "in" ? 1.3 : 1 / 1.3)));
  if (S.zoom !== "fit" && Math.abs(S.zoom - 1) < 0.01) S.zoom = "fit";
  applyZoom();
}));
window.addEventListener("resize", () => { applyZoom(); if (S.sel >= 0) drawCrop(); });

/* ---------------------------------------------------------------- 校对面板 */
function selectLine(i, scrollTarget) {
  const r = res();
  if (!r || i < 0 || i >= r.lines.length) return;
  if (r.lines[i].unread) return toast(t("toast.vertical"));
  S.sel = i;
  S.chip = -1;
  hidePop();
  refreshMarks();
  $("#editor").hidden = false;
  document.body.classList.add("editing");
  put($("#edTitle"), "ed.title", { n: i + 1, total: r.lines.length });
  const m = mark(i), badge = $("#edBadge");
  badge.hidden = !m;
  if (m) { badge.className = "badge " + m.action; put(badge, "edbadge." + m.action); }
  const input = $("#lineInput");
  input.value = lineText(i);
  S.caret = null;
  drawCrop();
  renderChips();
  if (matchMedia("(pointer: fine)").matches) input.focus({ preventScroll: true });
  // 两边都滚到这一行
  const li = document.querySelector(`#lines li[data-i="${i}"]`);
  if (li) li.scrollIntoView({ block: "nearest", behavior: scrollTarget === "list" ? "smooth" : "auto" });
  if (scrollTarget !== "none") {
    const viewer = $("#viewer"), stage = $("#stage"), l = r.lines[i];
    const s = stage.clientWidth / r.width, [x0, y0, x1] = l.box;
    const left = l.vertical ? stage.offsetLeft + (x0 + x1) / 2 * s - viewer.clientWidth / 2 : stage.offsetLeft + x0 * s - 40;
    const top = stage.offsetTop + y0 * s - (l.vertical ? 40 : viewer.clientHeight * 0.3);
    viewer.scrollTo({ top, left: Math.max(0, left), behavior: "smooth" });
  }
  requestAnimationFrame(syncEditorHeight);
}
function closeEditor() {
  S.sel = -1;
  hidePop();
  hideTip();
  $("#editor").hidden = true;
  document.body.classList.remove("editing");
  syncEditorHeight();
  if (res()) refreshMarks();
}
function syncEditorHeight() {
  const h = $("#editor").hidden ? 0 : $("#editor").offsetHeight;
  if (matchMedia("(max-width: 860px)").matches) { $("#work").style.paddingBottom = h + "px"; $("#work").style.height = ""; }
  else { $("#work").style.height = `calc(100vh - 56px - ${h}px)`; $("#work").style.paddingBottom = ""; }
}
new ResizeObserver(syncEditorHeight).observe($("#editor"));

/* 行图的裁法与服务器相同（engine.line_crop）：四周留短边的 1/8 */
function cropGeom() {
  const r = res(), l = r.lines[S.sel], [x0, y0, x1, y1] = l.box;
  const m = Math.max(2, Math.floor(Math.min(y1 - y0, x1 - x0) / 8));
  return { r, l, cx0: Math.max(0, x0 - m), cy0: Math.max(0, y0 - m), cx1: Math.min(r.width, x1 + m), cy1: Math.min(r.height, y1 + m) };
}
function sizeCanvas(cv, w, h) {
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  cv.style.width = Math.round(w) + "px";
  cv.style.height = Math.round(h) + "px";
  const ctx = cv.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}
function drawCrop() {
  if (S.sel < 0) return;
  const img = $("#pageImg"), cv = $("#cropCanvas");
  if (!img.naturalWidth) return;
  const g = cropGeom();
  const k = img.naturalWidth / g.r.width;                   // 显示图与原图的比例
  $("#crop").querySelectorAll(".mark").forEach((e) => e.remove());
  if (g.l.vertical) return drawColumn(g, k, img, cv);
  const { cx0, cy0, cx1, cy1 } = g, W = $("#crop").clientWidth;
  const natW = (cx1 - cx0) * k, natH = (cy1 - cy0) * k;
  const scale = Math.min(W / natW, Math.min(150, window.innerHeight * 0.16) / natH, 3);
  sizeCanvas(cv, natW * scale, natH * scale).drawImage(img, cx0 * k, cy0 * k, natW, natH, 0, 0, natW * scale, natH * scale);
}
/* 竖排列：按服务器给的每个字的上下分界把列切开，字仍是正的，从左到右排开（太长就折行），和下面的逐字按钮一一对应。
 * 检测框比字宽得多，每格只取列中线左右各约 0.6 个字距 */
function drawColumn({ l, cx0, cy0, cx1, cy1 }, k, img, cv) {
  const n = l.chars.length;
  const segs = n ? l.chars.map((c, i) => [i ? c.y0 : cy0, i < n - 1 ? c.y1 : cy1]) : [[cy0, cy1]];
  const hs = segs.map(([a, b]) => b - a).sort((a, b) => a - b), pitch = hs[hs.length >> 1];
  const mid = (cx0 + cx1) / 2, half = Math.min((cx1 - cx0) / 2, pitch * 0.6);
  const sx0 = mid - half, srcW = 2 * half, srcH = Math.min(Math.max(...hs), pitch * 1.6);
  const gap = 4, hc = 52, s = hc / srcH, wc = srcW * s;
  const per = Math.max(1, Math.floor(($("#crop").clientWidth + gap) / (wc + gap)));
  const rows = Math.ceil(segs.length / per);
  const ctx = sizeCanvas(cv, Math.min(segs.length, per) * (wc + gap) - gap, rows * (hc + gap) - gap);
  S.cells = segs.map(([a, b], i) => {
    const x = (i % per) * (wc + gap), y = Math.floor(i / per) * (hc + gap);
    const sh = Math.min(b - a, srcH), sy = (a + b) / 2 - sh / 2;          // 格子里上下居中
    ctx.drawImage(img, sx0 * k, sy * k, srcW * k, sh * k, x, y + (hc - sh * s) / 2, wc, sh * s);
    return { x, y, w: wc, h: hc };
  });
}
function markChar(i) {
  const box = $("#crop");
  box.querySelectorAll(".mark").forEach((e) => e.remove());
  const { l, cx0, cx1 } = cropGeom();
  if (i < 0 || !aligned() || !l.chars[i]) return;
  const d = document.createElement("div");
  d.className = "mark";
  if (l.vertical) {
    const c = S.cells && S.cells[i];
    if (!c) return;
    Object.assign(d.style, { left: c.x + "px", width: c.w + "px", top: c.y + "px", height: c.h + "px", bottom: "auto" });
  } else {
    const c = l.chars[i], w = $("#cropCanvas").clientWidth / (cx1 - cx0);
    d.style.left = (c.x0 - cx0) * w + "px";
    d.style.width = Math.max(4, (c.x1 - c.x0) * w) + "px";
  }
  box.appendChild(d);
}
/* 输入框的字数和模型输出一样时，第 i 个字仍对应模型的第 i 个字，可以用它的候选 */
function aligned() {
  const l = res().lines[S.sel];
  return chars($("#lineInput").value).length === l.chars.length;
}
function renderChips() {
  const l = res().lines[S.sel], cs = chars($("#lineInput").value), al = aligned();
  $("#chips").innerHTML = cs.map((ch, i) => {
    const low = al && l.chars[i] && l.chars[i].p < LOW && ch === l.chars[i].c;
    const cls = ["chip", ch === " " ? "space" : "", low ? "low" : "", i === S.chip ? "sel" : ""].join(" ");
    const p = al && l.chars[i] ? pct(l.chars[i].p) : "";
    // 悬停释义开着时，西夏字的把握写进那个提示里，不再用浏览器自带的提示，免得两个叠在一起
    const title = p && !(hov.on && isTangut(ch)) ? ` title="${esc(t("chip.conf", { p }))}"` : "";
    return `<button class="${cls}" data-i="${i}"${p ? ` data-p="${esc(p)}"` : ""}${title}>${ch === " " ? esc(t("chip.space")) : esc(ch)}</button>`;
  }).join("");
  renderGloss();
}
$("#chips").addEventListener("mouseover", (e) => { const b = e.target.closest(".chip"); if (b) markChar(+b.dataset.i); });
$("#chips").addEventListener("mouseleave", () => markChar(S.chip));
$("#chips").addEventListener("click", (e) => {
  const b = e.target.closest(".chip");
  if (!b) return;
  const i = +b.dataset.i;
  S.chip = S.chip === i ? -1 : i;
  hideTip();
  renderChips();                                     // 重画后原来的按钮已不在页面上，要重新取
  markChar(S.chip);
  if (S.chip >= 0) showPop(document.querySelector(`.chip[data-i="${i}"]`), i); else hidePop();
});
$("#lineInput").addEventListener("input", () => { S.chip = -1; hidePop(); renderChips(); });
["keyup", "click", "blur"].forEach((t) => $("#lineInput").addEventListener(t, (e) => { S.caret = e.target.selectionStart; }));

/* 候选字浮层 */
function showPop(anchor, i) {
  const l = res().lines[S.sel], pop = $("#pop");
  const cur = chars($("#lineInput").value)[i];
  let alts = [];
  if (aligned() && l.chars[i]) {
    const mc = l.chars[i];
    alts = [[mc.c, mc.p], ...mc.alt].filter(([c]) => c !== cur && c.trim());
  }
  pop.innerHTML = `<div class="ttl">${esc(t(alts.length ? "pop.title" : "pop.none"))}</div>
    <div class="alts">${alts.map(([c, p]) => `<button class="alt" data-c="${esc(c)}"><span class="g">${esc(c)}</span><span class="p">${pct(p)}</span></button>`).join("")}</div>
    <div class="ops"><button class="ghost" data-op="del">${esc(t("pop.del"))}</button><button class="ghost" data-op="look">${esc(t("pop.look"))}</button></div>`;
  pop.hidden = false;
  const a = anchor.getBoundingClientRect(), pw = pop.offsetWidth, ph = pop.offsetHeight;
  pop.style.left = Math.max(8, Math.min(window.innerWidth - pw - 8, a.left)) + "px";
  pop.style.top = (a.top - ph - 6 > 8 ? a.top - ph - 6 : a.bottom + 6) + "px";
}
function hidePop() { $("#pop").hidden = true; }
$("#pop").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || S.chip < 0) return;
  const cs = chars($("#lineInput").value);
  if (b.dataset.c) cs[S.chip] = b.dataset.c;
  else if (b.dataset.op === "del") { cs.splice(S.chip, 1); S.chip = -1; }
  else if (b.dataset.op === "look") {
    hidePop();
    $("#lookup").open = true;
    $("#lookupInput").focus();
    loadLookup();
    return;
  }
  $("#lineInput").value = cs.join("");
  hidePop();
  renderChips();
  markChar(S.chip);
});
document.addEventListener("mousedown", (e) => {
  if (!$("#pop").hidden && !e.target.closest("#pop") && !e.target.closest(".chip")) hidePop();
});

/* ---------------------------------------------------------------- 查西夏字 */
const fold = (s) => s.normalize("NFD").replace(/[̀-ͯ·ˑˑ]/g, "")
  .replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹0-9]/g, "").toLowerCase();
function loadLookup() {
  if (!S.lookupP) {
    S.lookupP = (async () => {
      const rows = await (await fetch(document.querySelector("meta[name=lookup]").content)).json();
      const toneless = (s) => s.normalize("NFC").replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹0-9]/g, "").toLowerCase();
      S.lookup = rows.map(([c, r, zh, en]) => {
        const rs = r.split(/[\s/]+/).filter(Boolean);
        return { c, r, zh, en, exact: rs.map(toneless), keys: rs.map(fold),
                 words: zh.split(/[\s、，,；;.。（）()【】0-9]+/).filter(Boolean) };
      });
      S.dict = new Map(S.lookup.map((e) => [e.c, e]));
      return S.lookup;
    })().catch(() => { S.lookupP = null; toast(t("lookup.loadFailed"), true); return null; });
  }
  return S.lookupP;
}
$("#lookup").addEventListener("toggle", () => { if ($("#lookup").open) loadLookup(); });
let lookTimer;
$("#lookupInput").addEventListener("input", () => { clearTimeout(lookTimer); lookTimer = setTimeout(doLookup, 120); });
async function doLookup() {
  const q = $("#lookupInput").value.trim(), out = $("#lookupResults");
  if (!q) { out.innerHTML = ""; return; }
  const L = await loadLookup();
  if (!L) return;
  let hits = [];
  const u = q.match(/^(?:u\+)?([0-9a-f]{5})$/i);
  if (u) hits = L.filter((e) => e.c.codePointAt(0) === parseInt(u[1], 16));
  else if (chars(q).some(isTangut)) hits = L.filter((e) => q.includes(e.c));
  else if (/[㐀-鿿]/.test(q)) {
    // 释义里单独成项的字排最前（如“1.身2.形”里的“身”），其次是以它开头的，再次是包含它的
    const rank = (e) => e.words.includes(q) ? 0 : e.words.some((w) => w.startsWith(q)) ? 1 : e.zh.includes(q) ? 2 : 9;
    hits = L.map((e) => [rank(e), e]).filter(([r]) => r < 9).sort((a, b) => a[0] - b[0]).map(([, e]) => e);
  } else {
    // 带附加符号完全一致 > 去掉附加符号一致 > 前缀 > 英文释义
    const f = fold(q), lq = q.normalize("NFC").replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹0-9]/g, "").toLowerCase();
    const enRe = new RegExp("\\b" + lq.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const rank = (e) => e.exact.includes(lq) ? 0 : e.keys.includes(f) ? 1 : e.keys.some((k) => k.startsWith(f)) ? 2
      : enRe.test(e.en.toLowerCase()) ? 3 : 9;
    hits = L.map((e) => [rank(e), e]).filter(([r]) => r < 9).sort((a, b) => a[0] - b[0]).map(([, e]) => e);
  }
  const zhFirst = /^(zh|ja)/.test(I18N.lang);
  out.innerHTML = hits.slice(0, 80).map((e) =>
    `<button class="lk" data-c="${e.c}"${hov.on ? "" : ` title="${esc(e.r)}\n${esc(e.zh)} ${esc(e.en)}"`}><span class="g">${e.c}</span>` +
    `<span class="m"><b>${esc(e.r.split(" / ")[0] || "")}</b><br>${esc((zhFirst ? e.zh || e.en : e.en || e.zh) || "")}</span></button>`).join("")
    || `<span style="color:var(--muted);font-size:13px">${esc(t("lookup.none"))}</span>`;
}
$("#lookupResults").addEventListener("click", (e) => {
  const b = e.target.closest(".lk");
  if (!b) return;
  const input = $("#lineInput"), cs = chars(input.value);
  hidePop();
  if (S.chip >= 0 && S.chip < cs.length) {           // 替换选中的字
    cs[S.chip] = b.dataset.c;
    input.value = cs.join("");
  } else {                                            // 插到光标处
    const at = S.caret ?? input.value.length;
    input.setRangeText(b.dataset.c, at, at, "end");
    S.caret = at + b.dataset.c.length;
  }
  renderChips();
  markChar(S.chip);
  toast(t("lookup.filled", { c: b.dataset.c }));
});

/* ---------------------------------------------------------------- 逐字释义（校对面板右边） */
/* 一个字的拟音和释义：第一个拟音加粗，其余拟音淡一些；中文、日文界面汉义在前，英文、法文界面英义在前 */
function glossBody(e) {
  const rs = e.r.split(" / ").filter(Boolean);
  const ms = (/^(zh|ja)/.test(I18N.lang) ? [e.zh, e.en] : [e.en, e.zh]).filter(Boolean);
  return `<div class="r"><b>${esc(rs[0] || "")}</b>${rs.length > 1 ? ` <span>${esc(rs.slice(1).join(" / "))}</span>` : ""}</div>` +
    ms.map((m, k) => `<div class="m${k ? " m2" : ""}">${esc(m)}</div>`).join("");
}
let glossFor = null;                                  // 上次画的是哪段文字（换语言后要重画）
function renderGloss() {
  if (S.sel < 0 || noLookup()) return;
  const text = $("#lineInput").value, key = I18N.lang + "\n" + text;
  if (key === glossFor) return;
  const list = $("#glossList");
  const tg = chars(text).map((c, i) => [c, i]).filter(([c]) => isTangut(c));
  put($("#glossCount"), tg.length ? "gloss.count" : null, { n: tg.length });
  $("#glossCopy").disabled = !tg.length || !S.dict;
  if (!tg.length) {
    glossFor = key;
    list.innerHTML = `<li class="gloss-empty">${esc(t("gloss.empty"))}</li>`;
    return;
  }
  if (!S.dict) {
    list.innerHTML = `<li class="gloss-empty">${esc(t("gloss.loading"))}</li>`;
    loadLookup().then((L) => {
      if (L) renderGloss();
      else if (!S.dict) list.innerHTML = `<li class="gloss-empty">${esc(t("lookup.loadFailed"))}</li>`;
    });
    return;
  }
  glossFor = key;
  list.innerHTML = tg.map(([c, i]) => {
    const e = S.dict.get(c);
    return `<li data-i="${i}"><span class="g">${c}</span><div>${e ? glossBody(e) : `<div class="miss">${esc(t("gloss.missing"))}</div>`}</div></li>`;
  }).join("");
}
/* 指着某个字的释义时，行图上框出这个字 */
$("#glossList").addEventListener("mouseover", (e) => { const li = e.target.closest("li[data-i]"); if (li) markChar(+li.dataset.i); });
$("#glossList").addEventListener("mouseleave", () => markChar(S.chip));
/* 复制成制表符分隔的几列，贴进表格或文档都能对齐：这一行原文、空行、表头、每个字一行 */
$("#glossCopy").addEventListener("click", async () => {
  if (!S.dict) return;
  const text = $("#lineInput").value.replace(/\s+/g, " ").trim();
  const rows = chars(text).filter(isTangut).map((c) => {
    const e = S.dict.get(c);
    return [c, e ? e.r : "", e ? e.zh : "", e ? e.en : ""].join("\t");
  });
  const ok = await copyText([text, "", t("gloss.header"), ...rows].join("\n"));
  toast(ok ? t("gloss.copied", { n: rows.length }) : t("copy.failedPlain"), !ok);
});

/* ---------------------------------------------------------------- 悬停释义：鼠标在西夏字上停一会儿，显示拟音和释义 */
const HOVER_DELAY = 450;                              // 停多久才出来（毫秒）
const hov = {
  on: store.get("hover", "1") === "1",
  x: 0, y: 0, raf: 0, timer: 0,
  hit: null,          // 鼠标下面的字：{ch, rect, node, at}
  shown: false,
  warm: 0,            // 提示刚收起的一小会儿里移到别的字上，不用再等
  cv: null,           // 量输入框里字宽用的 canvas
};
$("#hoverBtn").setAttribute("aria-pressed", String(hov.on));
$("#hoverBtn").addEventListener("click", () => {
  hov.on = !hov.on;
  store.set("hover", hov.on ? "1" : "0");
  $("#hoverBtn").setAttribute("aria-pressed", String(hov.on));
  if (!hov.on) { hideTip(); hov.hit = null; }
  if (S.sel >= 0) renderChips();                      // 西夏字按钮上的浏览器提示要跟着加上或去掉
  if ($("#lookupInput").value.trim()) doLookup();
});

function caretAt(x, y) {
  if (document.caretPositionFromPoint) {
    const p = document.caretPositionFromPoint(x, y);
    return p && { node: p.offsetNode, offset: p.offset };
  }
  if (document.caretRangeFromPoint) {
    const r = document.caretRangeFromPoint(x, y);
    return r && { node: r.startContainer, offset: r.startOffset };
  }
  return null;
}
const inside = (r, x, y) => x >= r.left - 1 && x <= r.right + 1 && y >= r.top - 1 && y <= r.bottom + 1;
/* 输入框里的字没有文字节点可取，按字体量出每个字的宽度来找 */
function tangutInInput(inp, x, y) {
  if (!/[\ud800-\udbff]/.test(inp.value)) return null;
  const cs = getComputedStyle(inp), box = inp.getBoundingClientRect();
  const ctx = hov.cv || (hov.cv = document.createElement("canvas").getContext("2d"));
  ctx.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  let left = box.left + parseFloat(cs.borderLeftWidth) + parseFloat(cs.paddingLeft) - inp.scrollLeft;
  const list = chars(inp.value);
  for (let i = 0; i < list.length && left <= x; i++) {
    const w = ctx.measureText(list[i]).width;
    if (x < left + w) {
      const r = new DOMRect(left, box.top, w, box.height);
      return isTangut(list[i]) && inside(r, x, y) ? { ch: list[i], rect: r, node: inp, at: i } : null;
    }
    left += w;
  }
  return null;
}
/* 找出鼠标正下方的西夏字；不在字上就返回 null */
function tangutAt(x, y) {
  const el = document.elementFromPoint(x, y);
  if (!el || el.closest("[data-nohover], .tip, dialog")) return null;
  if (el.tagName === "INPUT") return tangutInInput(el, x, y);
  // 只放着一个字的元素（校对面板的字、候选字、查字结果）直接用元素的框
  const own = el.textContent;
  if (own.length <= 4) {
    const ch = own.trim();
    if (ch.length === 2 && isTangut(ch)) return { ch, rect: el.getBoundingClientRect(), node: el, at: -1 };
  }
  const pos = caretAt(x, y);
  if (!pos || !pos.node || pos.node.nodeType !== 3 || !el.contains(pos.node)) return null;
  const s = pos.node.data, range = document.createRange();
  // 光标可能落在字的左边也可能落在右边，前后的字都试一下（西夏字占两个 UTF-16 单元）
  for (const at of [pos.offset, pos.offset - 2, pos.offset - 1]) {
    if (at < 0 || at + 2 > s.length) continue;
    const ch = s.slice(at, at + 2);
    if (chars(ch).length !== 1 || !isTangut(ch)) continue;
    range.setStart(pos.node, at);
    range.setEnd(pos.node, at + 2);
    for (const r of range.getClientRects()) if (inside(r, x, y)) return { ch, rect: r, node: pos.node, at };
  }
  return null;
}
const sameHit = (a, b) => !!a && !!b && a.node === b.node && a.at === b.at && a.ch === b.ch;

document.addEventListener("pointermove", (e) => {
  if (!hov.on || e.pointerType !== "mouse" || e.buttons) return;
  hov.x = e.clientX;
  hov.y = e.clientY;
  if (!hov.raf) hov.raf = requestAnimationFrame(hoverCheck);
}, { passive: true });
function hoverCheck() {
  hov.raf = 0;
  if (!hov.on) return;
  const hit = tangutAt(hov.x, hov.y);
  if (sameHit(hit, hov.hit)) return;
  clearTimeout(hov.timer);
  hov.hit = hit;
  if (!hit) return hideTip();
  if (hov.shown || performance.now() < hov.warm) showTip(hit);     // 提示已经出来了，换到别的字上马上跟过去
  else hov.timer = setTimeout(() => showTip(hit), HOVER_DELAY);
}
function showTip(hit) {
  if (!S.dict) {
    loadLookup().then((L) => { if (L && hov.on && sameHit(hov.hit, hit)) showTip(hit); });
    return;
  }
  const e = S.dict.get(hit.ch), tip = $("#tip");
  const chip = hit.node.nodeType === 1 && hit.node.closest(".chip[data-p]");
  tip.innerHTML = `<div class="tip-g"><span class="g">${hit.ch}</span><span class="u">U+${hit.ch.codePointAt(0).toString(16).toUpperCase()}</span></div>` +
    (e ? glossBody(e) : `<div class="miss">${esc(t("gloss.missing"))}</div>`) +
    (chip ? `<div class="c">${esc(t("chip.conf", { p: chip.dataset.p }))}</div>` : "");
  tip.hidden = false;
  hov.shown = true;
  // 放在字的上方，上面放不下就放下方
  const r = hit.rect, tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(window.innerWidth - tw - 8, r.left + r.width / 2 - tw / 2)) + "px";
  tip.style.top = (r.top - th - 8 >= 8 ? r.top - th - 8 : Math.min(window.innerHeight - th - 8, r.bottom + 8)) + "px";
}
function hideTip() {
  clearTimeout(hov.timer);
  if (hov.shown) hov.warm = performance.now() + 300;
  hov.shown = false;
  $("#tip").hidden = true;
}
/* 页面一滚动、一点击、一按键，或者鼠标离开窗口，提示就收起来（位置已经不对了） */
const dropTip = () => { hideTip(); hov.hit = null; };
window.addEventListener("scroll", dropTip, { capture: true, passive: true });
document.addEventListener("pointerdown", dropTip);
document.addEventListener("keydown", dropTip);
document.addEventListener("mouseout", (e) => { if (!e.relatedTarget) dropTip(); });

/* ---------------------------------------------------------------- 提交 */
function needConsent() {
  return new Promise((resolve) => {
    if (store.get("consent", "") === "1") return resolve(true);
    const dlg = $("#consentDlg");
    $("#nameInput").value = store.get("name", "");
    dlg.returnValue = "";                              // 按 Esc 关掉时不会改 returnValue，先清空
    dlg.onclose = () => {
      if (dlg.returnValue === "ok") {
        store.set("consent", "1");
        store.set("name", $("#nameInput").value.trim());
        resolve(true);
      } else resolve(false);
    };
    dlg.showModal();
  });
}

async function submit(action) {
  if (S.sel < 0) return;
  const i = S.sel, l = res().lines[i];
  let text = $("#lineInput").value.replace(/\s+/g, " ").trim();
  if (action === "correct" && text === l.text) action = "confirm";
  if (action === "correct" && !text) return toast(t("text.empty"), true);
  if (!(await needConsent())) return;
  const btns = ["#submitBtn", "#confirmBtn", "#badBtn"].map((s) => $(s));
  btns.forEach((b) => (b.disabled = true));
  try {
    const out = await api("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc: S.doc, page: S.page, line: i, action, text, client: S.client,
        contributor: store.get("name", ""), consent: true }),
    });
    S.marks[`${S.page}:${i}`] = { action, text: action === "confirm" ? l.text : text };
    const li = document.querySelector(`#lines li[data-i="${i}"]`);
    if (li) li.innerHTML = lineRow(i);
    toast(t("toast." + action));
    nextLine(1);
  } catch (e) { toast(e.message, true); }
  finally { btns.forEach((b) => (b.disabled = false)); }
}
function nextLine(d) {
  const r = res();
  for (let j = S.sel + d; j >= 0 && j < r.lines.length; j += d) {
    if (!r.lines[j].unread) return selectLine(j);
  }
  if (d > 0) {
    closeEditor();
    toast(t(S.page < S.pages ? "page.doneMore" : "page.done"));
  }
}
$("#submitBtn").addEventListener("click", () => submit("correct"));
$("#confirmBtn").addEventListener("click", () => submit("confirm"));
$("#badBtn").addEventListener("click", () => submit("bad"));
$("#edPrev").addEventListener("click", () => nextLine(-1));
$("#edNext").addEventListener("click", () => nextLine(1));
$("#edClose").addEventListener("click", closeEditor);
$("#lineInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); submit("correct"); }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!$("#pop").hidden) return hidePop();
    if (S.sel >= 0 && !document.querySelector("dialog[open]")) closeEditor();
  } else if (e.altKey && (e.key === "ArrowDown" || e.key === "ArrowUp") && S.sel >= 0) {
    e.preventDefault();
    nextLine(e.key === "ArrowDown" ? 1 : -1);
  }
});

/* ---------------------------------------------------------------- 导出文字 */
function allText() {
  const pages = Object.keys(S.results).map(Number).sort((a, b) => a - b);
  return pages.map((p) => {
    const r = S.results[p];
    const body = r.lines.map((l, i) => {
      const m = S.marks[`${p}:${i}`];
      if (l.unread || (m && m.action === "bad")) return null;
      return m && m.action === "correct" ? m.text : l.text;
    }).filter((t) => t !== null).join("\n");
    return pages.length > 1 ? `${t("export.page", { n: p })}\n${body}` : body;
  }).join("\n\n");
}
$("#copyBtn").addEventListener("click", async () => {
  if (await copyText(allText())) toast(t("copied"));
  else toast(t("copy.failed"), true);
});
$("#txtBtn").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + allText()], { type: "text/plain;charset=utf-8" }));
  a.download = (S.name || "ocr").replace(/\.[^.]+$/, "") + ".txt";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

/* ---------------------------------------------------------------- 关于、更新记录 */
$("#aboutBtn").addEventListener("click", () => $("#aboutDlg").showModal());

/* ---------------------------------------------------------------- 换语言：带 data-i18n 的地方 i18n.js 已经换好，这里重画脚本拼出来的 */
document.addEventListener("langchange", () => {
  hidePop();
  hideTip();
  renderInfo();
  if (!$("#work").hidden && res()) render();
  if (S.sel >= 0) { renderChips(); markChar(S.chip); }
  if ($("#lookupInput").value.trim()) doLookup();
});

S.infoP = loadInfo();
