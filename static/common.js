const $ = id => document.getElementById(id), calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const usd = (v, d = 0) => (v < 0 ? "−\u2060$" : "$") + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (v, d = 0) => (v > 0 ? "+" : "") + usd(v, d);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const stat = (v, t) => { const d = el("div"); d.append(el("b", v), t); return d; };
const reason = r => Math.abs(r.points) < 0.1 ? "makes no real difference" : `${r.points > 0 ? "raises" : "lowers"} risk by ${Math.abs(r.points)} points`;
const fill = f => f.style.setProperty("--p", 100 * (f.value - f.min) / (f.max - f.min) + "%");
const tone = decision => decision.split(" ")[0];

// numbers roll to their new value instead of jumping
const rolling = new Map();
function roll(node, goal, format) {
  const s = rolling.get(node) || { now: 0, on: false }; rolling.set(node, s); s.goal = goal; s.format = format;
  if (s.on) return; s.on = true;
  (function step() {
    s.now += (s.goal - s.now) * .16;
    if (calm || Math.abs(s.goal - s.now) < .004 * Math.max(1, Math.abs(s.goal))) s.now = s.goal;
    node.textContent = s.format(s.now);
    s.now === s.goal ? s.on = false : requestAnimationFrame(step);
  })();
}
function headline(text) { const h = $("title"); if (h.textContent === text) return; h.textContent = text; h.classList.remove("swap"); void h.offsetWidth; h.classList.add("swap"); }

// 100 little people; paint(i) returns the class for person i
function crowd(node) {
  node.innerHTML = '<svg viewBox="0 0 20 34"><path d="M10 0a5 5 0 1 1 0 10a5 5 0 1 1 0-10zM4 12h12a3 3 0 0 1 3 3v9h-3v10H4V24H1v-9a3 3 0 0 1 3-3z"/></svg>'.repeat(100);
  const people = [...node.children];
  return paint => { let moved = 0; people.forEach((p, i) => { const c = paint(i); if (p.getAttribute("class") !== c) { p.style.setProperty("--d", Math.min(moved++ * 12, 600) + "ms"); p.setAttribute("class", c); } }); };
}
const row = (name, width, value, on) => { const li = el("li"), t = el("div"), i = el("i", null, on ? "on" : ""); t.append(i, el("b", value)); li.append(el("span", name), t);
  requestAnimationFrame(() => requestAnimationFrame(() => i.style.width = `calc((100% - 70px) * ${Math.max(width, 0)})`)); return li; };

// profit per $100 requested, when `good` repaid and `bad` failed out of `total` applicants
const profit = (good, bad, total, earn, lose) => (good * earn - bad * lose) / total;
// best credit score cutoff, picked on 2014 loans only
function scoreRule(r, earn, lose) {
  let best = 0;
  r.scores.forEach((_, i) => { if (profit(r.valid_good[i], r.valid_bad[i], 1, earn, lose) > profit(r.valid_good[best], r.valid_bad[best], 1, earn, lose)) best = i; });
  return { score: r.scores[best], good: r.test_good[best], bad: r.test_bad[best] };
}
function modelAt(r, cutoff) {
  let good = 0, bad = 0;
  for (let i = 0; i < Math.floor(cutoff * 1200 + 1e-9); i++) { good += r.good[i]; bad += r.bad[i]; }
  return { good, bad };
}
