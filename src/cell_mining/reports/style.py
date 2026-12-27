"""CSS shared by the pages this package writes.

One stylesheet per page, inlined: ``docs/`` is served as static files and has
to stay self-contained, so nothing here is fetched.
"""

from __future__ import annotations

#: The two sides of a feature's split, wherever they are drawn. Paired with a
#: marker shape as well, so the groups never differ by colour alone.
LOW, HIGH = "#e8710a", "#1f6feb"

#: Colour tokens and the page frame. Light and dark are both declared; the
#: figures carry a white background of their own, so they read in either.
BASE = """
  :root {
    color-scheme: light dark;
    --bg: #fbfbfa; --panel: #ffffff; --ink: #1a1a18; --muted: #6b6b66;
    --line: #e4e4df; --accent: #1f6feb;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #16171a; --panel: #1e2024; --ink: #f0f0ee; --muted: #9a9a94;
      --line: #2d3036; --accent: #6aa3ff;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 3.5rem 1.5rem 6rem; background: var(--bg); color: var(--ink);
    font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  main { max-width: 60rem; margin: 0 auto; }
  h1 { margin: 0 0 .5rem; font-size: 1.9rem; letter-spacing: -.02em; }
  h2 { margin: 2.5rem 0 .8rem; font-size: 1.15rem; }
  header { border-bottom: 1px solid var(--line); padding-bottom: 1.5rem; margin-bottom: 1.5rem; }
  p { margin: 0 0 .9rem; }
  a { color: var(--accent); }
  .lead { color: var(--muted); }
  .meta { font-size: .85rem; color: var(--muted); font-variant-numeric: tabular-nums; }
  code { font-size: .9em; background: var(--panel); border: 1px solid var(--line);
         border-radius: 4px; padding: .08rem .3rem; }
  footer { margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid var(--line);
           color: var(--muted); font-size: .85rem; }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

#: A collapsed block per item, with its own id so it can be linked to.
DETAILS = """
  details {
    background: var(--panel); border: 1px solid var(--line); border-radius: 9px;
    margin: 0 0 .6rem; padding: .55rem .9rem;
  }
  details[open] { padding-bottom: 1rem; }
  summary { cursor: pointer; list-style-position: outside; font-size: .94rem; }
  summary::marker { color: var(--muted); }
  summary:hover { color: var(--accent); }
  summary .name { color: var(--muted); }
  summary .n { font-variant-numeric: tabular-nums; }
  summary .none { color: var(--muted); font-style: italic; }

  /* A feature with nothing to show: the same row without the disclosure. The
     padding matches details', not summary's -- a marker is drawn outside the
     text, so it takes no room to leave out. */
  .flat {
    background: var(--panel); border: 1px solid var(--line); border-radius: 9px;
    margin: 0 0 .6rem; padding: .55rem .9rem; font-size: .94rem;
  }
  .flat .name { color: var(--muted); }
  .flat .n { font-variant-numeric: tabular-nums; }
  .flat .none { color: var(--muted); font-style: italic; }
"""

TABLE = """
  table { border-collapse: collapse; width: 100%; margin: .9rem 0; font-size: .85rem; }
  th, td { text-align: left; padding: .28rem .6rem .28rem 0; border-bottom: 1px solid var(--line); }
  th { color: var(--muted); font-weight: 600; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; padding-right: 1.2rem; }
"""

#: The landing page: one card per report, over a narrower column than a report
#: itself reads in.
CARDS = """
  main { max-width: 46rem; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 1rem; }
  li.card {
    padding: 1.25rem 1.4rem; background: var(--panel); border: 1px solid var(--line);
    border-radius: 10px; transition: border-color .15s ease;
  }
  li.card:hover { border-color: var(--accent); }
  li.card h2 { margin: 0 0 .4rem; font-size: 1.1rem; }
  li.card h2 a { color: var(--accent); text-decoration: none; }
  li.card h2 a:hover { text-decoration: underline; }
  li.card p { margin: 0 0 .7rem; color: var(--muted); font-size: .94rem; }
  .empty p { color: var(--muted); }
  .data {
    margin: .9rem 0 0; padding-top: .8rem; border-top: 1px solid var(--line); font-size: .88rem;
  }
  .meta a { color: var(--muted); }
  a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
"""

#: Panels side by side, as many as fit. Each is a button a script draws a
#: scatter into, so a panel costs no file and no second copy of its values;
#: the caption is what shows before it is drawn, or if scripting is off.
PANELS = """
  .panels {
    display: grid; gap: .4rem; margin: .9rem 0 .2rem;
    grid-template-columns: repeat(auto-fill, minmax(176px, 1fr));
  }
  .cm-panel {
    display: grid; gap: .1rem; width: 100%; padding: .35rem .4rem .45rem;
    background: var(--panel); border: 1px solid var(--line); border-radius: 5px;
    font: inherit; color: var(--ink); text-align: center; cursor: zoom-in;
  }
  .cm-panel:hover, .cm-panel:focus-visible { border-color: var(--accent); }
  .cm-panel b { font-size: .72rem; font-weight: 600; overflow-wrap: anywhere; }
  .cm-panel span { font-size: .68rem; color: var(--muted); font-variant-numeric: tabular-nums; }
  .cm-thumb { display: block; width: 100%; height: auto; }
  .cm-thumb .cm-mark { fill: HIGH; }
  .cm-thumb .cm-mark.low { fill: LOW; }
  .cm-thumb .cm-threshold { stroke: #9a9a94; stroke-width: 1; stroke-dasharray: 3 3; }
  .cm-thumb .cm-frame { fill: none; stroke: var(--line); }
""".replace("HIGH", HIGH).replace("LOW", LOW)
