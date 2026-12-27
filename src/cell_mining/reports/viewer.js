// Draws every panel on the page, small in the grid and interactive when one
// is opened: hover a point for the cell line behind it, and read off what the
// low group is made of.
//
// Both come from the same inlined values, so a panel costs no file. The
// thumbnails are drawn when they first come into view, which inside a closed
// <details> means not until it is opened.
(function () {
  "use strict";

  const node = document.getElementById("cm-data");
  if (!node) return;
  const DATA = JSON.parse(node.textContent);
  const PAD = { l: 64, r: 22, t: 58, b: 56 };
  const SVGNS = "http://www.w3.org/2000/svg";

  const el = (name, attrs, text) => {
    const n = document.createElementNS(SVGNS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    return n;
  };

  // Four roundish ticks over [lo, hi].
  function ticks(lo, hi) {
    if (!(hi > lo)) return [lo];
    const raw = (hi - lo) / 4;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].find((m) => m * mag >= raw) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(v);
    return out;
  }

  const fmt = (v) => {
    const a = Math.abs(v);
    if (a !== 0 && (a < 0.01 || a >= 1e5)) return v.toExponential(1);
    return String(Math.round(v * 1000) / 1000);
  };

  // Returns the figure, or why there is none. Saying "flat" rather than "n/a"
  // matters: a group whose values are all identical is usually a floor or an
  // imputed value, which is the artifact the panel is there to expose.
  function pearson(xs, ys) {
    const n = xs.length;
    if (n < 3) return "too few";
    const mx = xs.reduce((a, b) => a + b, 0) / n;
    const my = ys.reduce((a, b) => a + b, 0) / n;
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx, dy = ys[i] - my;
      sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    if (sxx === 0 && syy === 0) return "both flat";
    if (sxx === 0) return "x flat";
    if (syy === 0) return "y flat";
    return (sxy / Math.sqrt(sxx * syy)).toFixed(3);
  }

  // "5 Brain_CNS, 2 Lung" -- the question a gap has to survive is whether the
  // group it singled out is simply one lineage.
  function makeup(indices) {
    const counts = new Map();
    for (const i of indices) {
      const t = DATA.tissues[i] || "Unknown";
      counts.set(t, (counts.get(t) || 0) + 1);
    }
    return [...counts.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([t, c]) => `${c} ${t}`)
      .join(", ");
  }

  // A point's colour slot. The order is the payload's, so it matches the
  // legend the page was built with; a line with no tissue gets the grey one.
  const SLOT = new Map((DATA.tissueNames || []).map((name, i) => [name, "t" + i]));
  const slot = (i) => SLOT.get(DATA.tissues[i]) || "tn";

  const threshold = (ds) =>
    ds.threshold === undefined || ds.threshold === "" ? null : Number(ds.threshold);

  // The plottable points of one pair, or null if either feature is absent or
  // nothing is measured in both.
  function points(xKey, yKey, thr) {
    const xv = DATA.series[xKey], yv = DATA.series[yKey];
    if (!xv || !yv) return null;
    const pts = [];
    for (let i = 0; i < xv.length; i++) {
      if (xv[i] === null || yv[i] === null) continue;
      pts.push({ i: i, x: xv[i], y: yv[i], low: thr !== null && xv[i] < thr });
    }
    return pts.length ? pts : null;
  }

  function extent(values) {
    let lo = Math.min(...values), hi = Math.max(...values);
    if (lo === hi) { lo -= 0.5; hi += 0.5; }
    const pad = (hi - lo) * 0.06;
    return [lo - pad, hi + pad];
  }

  // The grid panel: the shape of the pair and nothing else -- no axes, no
  // ticks, no labels. Whatever it suggests is checked by opening it.
  const THUMB = { w: 170, h: 146, pad: 7 };

  function sketch(host) {
    const thr = threshold(host.dataset);
    const pts = points(host.dataset.x, host.dataset.y, thr);
    if (!pts) return;
    const { w, h, pad } = THUMB;
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const [x0, x1] = extent(thr === null ? xs : xs.concat([thr]));
    const [y0, y1] = extent(ys);
    const sx = (v) => pad + ((v - x0) / (x1 - x0)) * (w - 2 * pad);
    const sy = (v) => h - pad - ((v - y0) / (y1 - y0)) * (h - 2 * pad);

    const svg = el("svg", {
      viewBox: `0 0 ${w} ${h}`, class: "cm-thumb", "aria-hidden": "true",
    });
    svg.appendChild(el("rect", { class: "cm-frame", x: 0.5, y: 0.5, width: w - 1, height: h - 1, rx: 3 }));
    if (thr !== null) {
      svg.appendChild(el("line", { class: "cm-threshold", x1: sx(thr), x2: sx(thr), y1: pad, y2: h - pad }));
    }
    for (const p of pts) {
      const cx = sx(p.x), cy = sy(p.y);
      const cls = "cm-mark " + slot(p.i);
      svg.appendChild(
        p.low
          ? el("polygon", {
              class: cls,
              points: `${cx},${cy - 3.4} ${cx + 3.1},${cy + 2.3} ${cx - 3.1},${cy + 2.3}`,
            })
          : el("circle", { class: cls, cx: cx, cy: cy, r: 3 })
      );
    }
    host.prepend(svg);
  }

  let overlay, svg, tip, caption, heading;

  function build() {
    overlay = document.createElement("div");
    overlay.className = "cm-viewer";
    overlay.hidden = true;
    overlay.innerHTML =
      '<figure><header></header><div class="cm-plot"></div>' +
      '<figcaption></figcaption><div class="cm-legend"></div>' +
      '<button type="button" class="cm-close" aria-label="Close">&times;</button></figure>' +
      '<div class="cm-tip" hidden></div>';
    document.body.appendChild(overlay);
    heading = overlay.querySelector("header");
    caption = overlay.querySelector("figcaption");
    const onPage = document.querySelector(".cm-key");
    if (onPage) overlay.querySelector(".cm-legend").appendChild(onPage.cloneNode(true));
    tip = overlay.querySelector(".cm-tip");

    overlay.addEventListener("click", (e) => {
      if (e.target === overlay || e.target.closest(".cm-close")) close();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !overlay.hidden) close();
    });
  }

  function close() {
    overlay.hidden = true;
    tip.hidden = true;
    document.body.classList.remove("cm-open");
  }

  function draw(xKey, yKey, thr) {
    const pts = points(xKey, yKey, thr);
    if (!pts) return false;

    const box = overlay.querySelector(".cm-plot");
    box.textContent = "";
    const w = Math.min(window.innerWidth * 0.92, 1000);
    const h = Math.min(window.innerHeight * 0.66, 620);
    svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img" });
    svg.appendChild(el("title", {}, `${yKey} against ${xKey}`));

    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const [x0, x1] = extent(thr === null ? xs : xs.concat([thr]));
    const [y0, y1] = extent(ys);
    const sx = (v) => PAD.l + ((v - x0) / (x1 - x0)) * (w - PAD.l - PAD.r);
    const sy = (v) => h - PAD.b - ((v - y0) / (y1 - y0)) * (h - PAD.t - PAD.b);

    for (const t of ticks(x0, x1)) {
      svg.appendChild(el("line", { class: "cm-grid", x1: sx(t), x2: sx(t), y1: PAD.t, y2: h - PAD.b }));
      svg.appendChild(el("text", { class: "cm-tick", x: sx(t), y: h - PAD.b + 18, "text-anchor": "middle" }, fmt(t)));
    }
    for (const t of ticks(y0, y1)) {
      svg.appendChild(el("line", { class: "cm-grid", x1: PAD.l, x2: w - PAD.r, y1: sy(t), y2: sy(t) }));
      svg.appendChild(el("text", { class: "cm-tick", x: PAD.l - 9, y: sy(t) + 4, "text-anchor": "end" }, fmt(t)));
    }
    if (thr !== null) {
      svg.appendChild(el("line", { class: "cm-threshold", x1: sx(thr), x2: sx(thr), y1: PAD.t, y2: h - PAD.b }));
    }
    svg.appendChild(el("text", { class: "cm-axis", x: (PAD.l + w - PAD.r) / 2, y: h - 12, "text-anchor": "middle" }, xKey));
    svg.appendChild(el("text", {
      class: "cm-axis", x: 16, y: (PAD.t + h - PAD.b) / 2, "text-anchor": "middle",
      transform: `rotate(-90 16 ${(PAD.t + h - PAD.b) / 2})`,
    }, yKey));

    for (const p of pts) {
      const g = el("g", { class: "cm-pt" });
      // Colour is the tissue; the shape is the side of the split. Two
      // channels, so neither reading depends on the other being legible.
      const cx = sx(p.x), cy = sy(p.y);
      const cls = "cm-mark " + slot(p.i);
      g.appendChild(
        p.low
          ? el("polygon", { class: cls, points: `${cx},${cy - 6} ${cx + 5.5},${cy + 4} ${cx - 5.5},${cy + 4}` })
          : el("circle", { class: cls, cx: cx, cy: cy, r: 5.5 })
      );
      g.appendChild(el("circle", { class: "cm-hit", cx: cx, cy: cy, r: 13 }));
      g.addEventListener("pointerenter", (ev) => show(ev, p, xKey, yKey));
      g.addEventListener("pointerleave", () => { tip.hidden = true; });
      svg.appendChild(g);
    }
    box.appendChild(svg);

    const low = pts.filter((p) => p.low), high = pts.filter((p) => !p.low);
    const parts = [`r = ${pearson(xs, ys)} over ${pts.length} lines`];
    for (const [name, group] of [["low", low], ["high", high]]) {
      const r = pearson(group.map((p) => p.x), group.map((p) => p.y));
      parts.push(`within ${name} (${group.length}) r = ${r}`);
    }
    // The smaller side is the one worth naming: it is what the gap singled
    // out, and a majority spanning every tissue says nothing.
    const minor = low.length <= high.length ? { name: "low", pts: low } : { name: "high", pts: high };
    heading.textContent = `${yKey}  vs  ${xKey}`;
    caption.innerHTML =
      `<span class="cm-stats">${parts.join(" &middot; ")}</span>` +
      (minor.pts.length
        ? `<span class="cm-makeup">${minor.name} group (${minor.pts.length}): ` +
          `${makeup(minor.pts.map((p) => p.i))}</span>`
        : "") +
      '<span class="cm-hint">hover a point for its cell line &middot; Esc to close</span>';
    return true;
  }

  function show(ev, p, xKey, yKey) {
    tip.innerHTML =
      `<b>${DATA.lines[p.i]}</b><span>${DATA.tissues[p.i] || "Unknown"}</span>` +
      `<span>${xKey} ${fmt(p.x)}</span><span>${yKey} ${fmt(p.y)}</span>`;
    tip.hidden = false;
    // Placed after unhiding, so the measured size is the real one and the tip
    // flips rather than running off the edge.
    const box = tip.getBoundingClientRect();
    const x = ev.clientX + 16 + box.width > window.innerWidth ? ev.clientX - box.width - 16 : ev.clientX + 16;
    const y = ev.clientY + 14 + box.height > window.innerHeight ? ev.clientY - box.height - 14 : ev.clientY + 14;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }

  build();

  const panels = document.querySelectorAll(".cm-panel");
  if (window.IntersectionObserver) {
    // A panel inside a closed <details> is display:none, so it never
    // intersects and nothing is drawn until the block is opened.
    const io = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        io.unobserve(entry.target);
        sketch(entry.target);
      }
    }, { rootMargin: "150px" });
    panels.forEach((node) => io.observe(node));
  } else {
    panels.forEach(sketch);
  }

  document.addEventListener("click", (e) => {
    const host = e.target.closest(".cm-panel");
    if (!host) return;
    if (!draw(host.dataset.x, host.dataset.y, threshold(host.dataset))) return;
    overlay.hidden = false;
    document.body.classList.add("cm-open");
  });
})();
