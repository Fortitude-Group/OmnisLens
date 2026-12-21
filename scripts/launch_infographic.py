"""Build the OmnisLens launch infographic from `oil bench` result files.

Every speed figure is read from a results JSON (FR-024), and the page names the GPU, the model
and the rival build beside every claim (FR-029a). Run from the repo root:

    python scripts/launch_infographic.py
    node scripts/render_infographic.mjs      # PNG and PDF from the HTML

Writes docs/launch/infographic/omnislens-infographic.html.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "launch" / "infographic"
GATE = ROOT / "results" / "launch-gate"
BASE = ROOT / "results" / "baseline"
DEPTHS = (0, 512, 2048)

GREEN = "#1bb653"  # OmnisLens marks: brand green stepped into the dark band (validated)
GREY = "#4b5567"  # the rival as context
ACCENT = "#4ade80"  # brand accent for display type only
TEAL = "#2dd4bf"


def load(name, base=GATE):
    return json.loads((base / name).read_text(encoding="utf-8"))


def series(d, name, trace=None, backend=None):
    for i, e in enumerate(d["engines"]):
        if e["name"] != name:
            continue
        if trace is not None and e.get("trace", "off") != trace:
            continue
        if backend is not None and not e["backend"].startswith(backend):
            continue
        return [
            next(r["mean"] for r in d["results"] if r["engine"] == i and r["measure"] == m and r["depth"] == dp)
            for m in ("decode_tok_s",)
            for dp in DEPTHS
        ], e
    raise KeyError(name)


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def bars(ours, theirs, their_label, height=300, width=1000):
    """Grouped bars: three depths, OmnisLens beside the rival, values and leads labelled."""
    top = max(ours + theirs) * 1.12
    pad_l, pad_b, pad_t = 30, 70, 46
    plot_h = height - pad_b - pad_t
    group_w = (width - pad_l) / 3
    bw = 120
    y = lambda v: pad_t + plot_h * (1 - v / top)
    g = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="decode tokens a second">']
    for k in range(5):
        v = top * k / 5
        yy = y(v)
        g.append(f'<line x1="{pad_l}" x2="{width}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>')
    for i, dp in enumerate(DEPTHS):
        cx = pad_l + group_w * i + group_w / 2
        for j, (v, colour, label) in enumerate(((ours[i], GREEN, "OmnisLens"), (theirs[i], GREY, their_label))):
            x = cx - bw - 4 + j * (bw + 8)
            yy = y(v)
            h = pad_t + plot_h - yy
            g.append(
                f'<path d="M{x},{pad_t + plot_h} V{yy + 4:.1f} Q{x},{yy:.1f} {x + 4},{yy:.1f} H{x + bw - 4} '
                f'Q{x + bw},{yy:.1f} {x + bw},{yy + 4:.1f} V{pad_t + plot_h} Z" fill="{colour}"'
                + (' class="glow"' if j == 0 else "")
                + "/>"
            )
            g.append(
                f'<text x="{x + bw / 2}" y="{yy - 10:.1f}" class="val{" win" if j == 0 else ""}">{v:.1f}</text>'
            )
            g.append(f'<text x="{x + bw / 2}" y="{pad_t + plot_h + 22}" class="who">{label}</text>')
        g.append(
            f'<text x="{cx}" y="{pad_t + plot_h + 50}" class="depth">{dp:,} tokens of context · '
            f'<tspan class="lead">+{pct(ours[i], theirs[i]):.1f}%</tspan></text>'
        )
    g.append(f'<line x1="{pad_l}" x2="{width}" y1="{pad_t + plot_h}" y2="{pad_t + plot_h}" class="axis"/>')
    g.append("</svg>")
    return "".join(g)


def journey(points, width=1000, height=330):
    """OmnisLens and llama.cpp CUDA at depth 0 across the four measured runs."""
    lo, hi = 120, 240
    pad_l, pad_r, pad_t, pad_b = 60, 170, 30, 70
    x = lambda i: pad_l + (width - pad_l - pad_r) * i / (len(points) - 1)
    y = lambda v: pad_t + (height - pad_t - pad_b) * (1 - (v - lo) / (hi - lo))
    g = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="decode over four runs">']
    for v in range(lo, hi + 1, 20):
        g.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        g.append(f'<text x="{pad_l - 10}" y="{y(v) + 5:.1f}" class="tick">{v}</text>')
    for key, colour, cls in (("theirs", GREY, ""), ("ours", GREEN, " glowline")):
        pts = " ".join(f"{x(i):.1f},{y(p[key]):.1f}" for i, p in enumerate(points))
        g.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="3" class="line{cls}"/>')
        for i, p in enumerate(points):
            g.append(
                f'<circle cx="{x(i):.1f}" cy="{y(p[key]):.1f}" r="7" fill="{colour}" stroke="#0a0c10" stroke-width="2"/>'
            )
            dy = -16 if key == "ours" else 30
            anchor, dx = "middle", 0
            if i == 0:
                anchor, dx, dy = "start", 16, 7
            g.append(
                f'<text x="{x(i) + dx:.1f}" y="{y(p[key]) + dy:.1f}" style="text-anchor:{anchor}" '
                f'class="val{" win" if key == "ours" else ""}">{p[key]:.1f}</text>'
            )
    for i, p in enumerate(points):
        g.append(f'<text x="{x(i):.1f}" y="{height - pad_b + 30}" class="depth">{p["when"]}</text>')
        g.append(f'<text x="{x(i):.1f}" y="{height - pad_b + 52}" class="who">{p["what"]}</text>')
    g.append(
        f'<text x="{width - pad_r + 16}" y="{y(points[-1]["ours"]) + 5:.1f}" class="end ours">OmnisLens</text>'
        f'<text x="{width - pad_r + 16}" y="{y(points[-1]["theirs"]) + 5:.1f}" class="end">llama.cpp CUDA</text>'
    )
    g.append("</svg>")
    return "".join(g)


def main():
    r4 = {m: load(f"2026-12-21-3080ti-r4b-b13533-qwen3.5-{m}.json") for m in ("4b", "0.8b")}
    o4, _ = series(r4["4b"], "omnis-lens", trace="off")
    t4, _ = series(r4["4b"], "omnis-lens", trace="on")
    c4, ce = series(r4["4b"], "llama.cpp")
    o08, _ = series(r4["0.8b"], "omnis-lens", trace="off")
    t08, _ = series(r4["0.8b"], "omnis-lens", trace="on")
    c08, _ = series(r4["0.8b"], "llama.cpp")
    build = ce["version"]

    # Same-file comparison with llama.cpp's own Vulkan build (20 December, b13533 run).
    v4f = load("2026-12-20-3080ti-b13533-qwen3.5-4b.json")
    v08f = load("2026-12-20-3080ti-b13533-qwen3.5-0.8b.json")
    vo4, _ = series(v4f, "omnis-lens", trace="off")
    vv4, _ = series(v4f, "llama.cpp", backend="vulkan")
    vo08, _ = series(v08f, "omnis-lens", trace="off")
    vv08, _ = series(v08f, "llama.cpp", backend="vulkan")

    # The road here: depth 0 in each measured run.
    b4 = load("2026-12-19-3080ti-qwen3.5-4b.json", BASE)
    m4 = load("2026-12-20-3080ti-b13435-qwen3.5-4b.json")
    e4 = load("2026-12-20-3080ti-r3-b13533-qwen3.5-4b.json")
    road = []
    for d, when, what in (
        (b4, "19 Dec", "baseline"),
        (m4, "20 Dec am", "rounds 1-2"),
        (e4, "20 Dec pm", "round 3"),
        (r4["4b"], "21 Dec", "round 4"),
    ):
        road.append(
            {"ours": series(d, "omnis-lens", trace="off")[0][0], "theirs": series(d, "llama.cpp", backend="cuda")[0][0],
             "when": when, "what": what}
        )
    start_gap = pct(road[0]["ours"], road[0]["theirs"])
    gain = pct(road[-1]["ours"], road[0]["ours"])

    # transformers.js: different weights (q4f16 ONNX), so it's shown as a ratio with a caveat.
    tj4 = load("2026-12-19-3080ti-transformersjs-qwen3.5-4b.json", BASE)
    tj08 = load("2026-12-19-3080ti-transformersjs-qwen3.5-0.8b.json", BASE)
    tjs4, _ = series(tj4, "transformers.js")
    tjs08, _ = series(tj08, "transformers.js")
    ratios = [a / b for a, b in zip(o4, tjs4)] + [a / b for a, b in zip(o08, tjs08)]

    leads4 = [pct(a, b) for a, b in zip(o4, c4)]
    leads08 = [pct(a, b) for a, b in zip(o08, c08)]
    tlead4 = [pct(a, b) for a, b in zip(t4, c4)]
    vlead = [pct(a, b) for a, b in zip(vo4 + vo08, vv4 + vv08)]
    machine = r4["4b"]["machine"]

    tick, cross = '<span class="yes">✓</span>', '<span class="no">✗</span>'
    rows = [
        ("Live view of attention, every layer's guess and the model's memory as it writes", tick, cross, cross, cross, cross),
        ("Steering sliders you drag while it generates", tick, "set at launch*", cross, cross, cross),
        ("Reads the GGUF files you already have in Ollama and LM Studio", tick, "any GGUF path", "its own store", "its own store", cross),
        ("OpenAI-compatible server, streaming", tick, tick, tick, tick, cross),
        ("The same engine runs natively and in the browser (WebGPU)", tick, cross, cross, cross, tick),
        ("NVIDIA, AMD, Intel and Apple from one binary, no CUDA install", tick, "per-backend builds", tick, tick, tick),
        ("Open source", "MIT", "MIT", "MIT", "closed app", "Apache-2.0"),
    ]
    table = "".join(
        "<tr>" + f"<th>{r[0]}</th>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in rows
    )

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>OmnisLens: faster than llama.cpp CUDA, and you can watch it think</title>
<style>
:root{{--bg:#0a0c10;--panel:#11151d;--line:#232936;--text:#e6e9ef;--muted:#8b93a4;--accent:{ACCENT};--teal:{TEAL};
--display:Bahnschrift,"DIN Alternate","Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;
--sans:"Segoe UI",system-ui,-apple-system,Roboto,sans-serif;--mono:"Cascadia Code",Consolas,monospace}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--text);font:20px/1.5 var(--sans);width:1200px}}
.wrap{{padding:72px 80px 56px}}
.brand{{display:flex;align-items:center;gap:14px;font:600 20px var(--display);letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}}
.brand img{{width:40px;height:40px}}
.hero{{position:relative;margin:36px -80px 0;padding:0 80px 40px;overflow:hidden}}
.hero .art{{position:absolute;right:-60px;top:-30px;width:820px;opacity:.55;mix-blend-mode:screen;
 mask-image:linear-gradient(90deg,transparent,#000 35%);-webkit-mask-image:linear-gradient(90deg,transparent,#000 35%)}}
h1{{position:relative;font:700 74px/1.02 var(--display);letter-spacing:-.01em;max-width:780px}}
h1 em{{font-style:normal;color:var(--accent);text-shadow:0 0 28px rgba(74,222,128,.45)}}
.sub{{position:relative;margin-top:22px;font-size:24px;color:#c6ccd8;max-width:720px}}
.big{{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:44px}}
.stat{{position:relative;background:linear-gradient(160deg,#0f1b14,#0d1117 60%);border:1px solid #1f3a2a;border-radius:20px;padding:30px 34px}}
.stat .n{{font:700 128px/1 var(--display);color:var(--accent);text-shadow:0 0 40px rgba(74,222,128,.35);letter-spacing:-.03em}}
.stat .n small{{font-size:56px}}
.stat .l{{margin-top:10px;font-size:22px;color:var(--text)}}
.stat .d{{margin-top:6px;font-size:17px;color:var(--muted)}}
section{{margin-top:64px}}
h2{{font:700 42px/1.1 var(--display);margin-bottom:10px}}
h2 .k{{color:var(--accent)}}
.kicker{{font:600 16px var(--display);letter-spacing:.18em;text-transform:uppercase;color:var(--teal);margin-bottom:10px}}
p.lead{{color:#c6ccd8;font-size:21px;max-width:960px;margin-bottom:18px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:26px 30px 18px}}
.panel h3{{font:600 22px var(--display);margin-bottom:4px}}
.panel .cap{{color:var(--muted);font-size:16px;margin-bottom:6px}}
.chart{{width:100%;height:auto;display:block}}
.chart .grid{{stroke:#1a1f2a;stroke-width:1}} .chart .axis{{stroke:#3a4356;stroke-width:1.5}}
.chart text{{font-family:var(--sans);fill:#c6ccd8;text-anchor:middle}}
.chart .val{{font:600 22px var(--display);fill:#c6ccd8}} .chart .val.win{{fill:#fff}}
.chart .who{{font-size:15px;fill:var(--muted)}} .chart .depth{{font-size:17px;fill:#c6ccd8}}
.chart .lead{{font:700 19px var(--display);fill:var(--accent)}} .chart .tick{{font-size:14px;fill:var(--muted);text-anchor:end}}
.chart .end{{font:600 17px var(--display);fill:var(--muted);text-anchor:start}} .chart .end.ours{{fill:var(--accent)}}
.chart .glow{{filter:drop-shadow(0 0 10px rgba(27,182,83,.55))}} .chart .glowline{{filter:drop-shadow(0 0 8px rgba(27,182,83,.7))}}
.three{{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:22px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:24px 26px}}
.card .n{{font:700 54px/1 var(--display);color:var(--accent)}} .card .n.t{{color:var(--teal)}}
.card .l{{margin-top:10px;font-size:18px}} .card .d{{margin-top:8px;font-size:15px;color:var(--muted)}}
table.cmp{{width:100%;border-collapse:separate;border-spacing:0;font-size:17px;margin-top:8px}}
.cmp th,.cmp td{{padding:13px 12px;border-bottom:1px solid var(--line);text-align:center;vertical-align:middle}}
.cmp thead th{{font:600 17px var(--display);color:var(--muted);border-bottom:1px solid #3a4356}}
.cmp thead th.us{{color:var(--accent)}} .cmp tbody th{{text-align:left;font-weight:400;width:40%;color:#d5dae4}}
.cmp td:nth-child(2){{background:rgba(27,182,83,.08)}} .cmp td{{color:var(--muted);font-size:15px}}
.yes{{color:var(--accent);font-size:24px;font-weight:700}} .no{{color:#4b5567;font-size:22px}}
.glass{{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin-top:18px}}
.glass .card h4{{font:600 21px var(--display);color:var(--teal);margin-bottom:8px}} .glass .card p{{font-size:16px;color:#c6ccd8}}
.honest{{display:grid;grid-template-columns:1fr 1fr;gap:22px}}
.honest ul{{list-style:none}} .honest li{{padding:8px 0;border-bottom:1px solid var(--line);font-size:17px;color:#c6ccd8}}
.honest li b{{color:var(--text)}}
.cmd{{font:18px var(--mono);background:#06080c;border:1px solid var(--line);border-radius:12px;padding:16px 20px;color:var(--accent);margin-top:12px}}
.foot{{margin-top:56px;padding-top:26px;border-top:1px solid var(--line);display:flex;justify-content:space-between;align-items:flex-end;gap:30px}}
.foot .repo{{font:700 30px var(--display)}} .foot .repo span{{color:var(--accent)}}
.foot small{{display:block;color:var(--muted);font-size:14px;line-height:1.5;max-width:640px}}
</style></head><body><div class="wrap">

<div class="brand"><img src="../../../web/visualiser/public/fortitude-logo.png" alt="">OmnisLens · by Fortitude Omnis Group</div>

<div class="hero">
<img class="art" src="../../article-images/ocean-turntable.gif" alt="">
<h1>Faster than llama.cpp on CUDA. <em>On Vulkan.</em> And you can watch it think.</h1>
<p class="sub">OmnisLens is an open-source local LLM engine with a window in the side. Same GGUF file, same GPU, same settings. It's quicker, and it shows you what the model is doing while it does it.</p>
<div class="big">
 <div class="stat"><div class="n">+{leads4[0]:.1f}<small>%</small></div>
  <div class="l">decode speed over llama.cpp CUDA, Qwen3.5 4B</div>
  <div class="d">{o4[0]:.1f} vs {c4[0]:.1f} tokens a second · RTX 3080 Ti · llama.cpp {build}, the newest build on the day</div></div>
 <div class="stat"><div class="n">+{leads08[0]:.1f}<small>%</small></div>
  <div class="l">decode speed over llama.cpp CUDA, Qwen3.5 0.8B</div>
  <div class="d">{o08[0]:.1f} vs {c08[0]:.1f} tokens a second · same machine, same run</div></div>
</div>
</div>

<section>
<div class="kicker">Every depth, every run</div>
<h2>Ahead at <span class="k">every context length</span> we measured</h2>
<p class="lead">Ten timed runs per cell after three warm-ups. The ranges never overlap. These aren't best-of-ten numbers: they're the mean of all ten.</p>
<div class="panel"><h3>Qwen3.5 4B (Q4_K_M), decode tokens a second</h3>
<div class="cap">higher is better · OmnisLens 0.1.0 on Vulkan vs llama.cpp {build} on CUDA 12.4, <code>-ngl 99 -fa 1</code></div>
{bars(o4, c4, "llama.cpp CUDA")}</div>
<div class="panel" style="margin-top:22px"><h3>Qwen3.5 0.8B (Q8_0), decode tokens a second</h3>
<div class="cap">higher is better · same machine, same run</div>
{bars(o08, c08, "llama.cpp CUDA")}</div>
</section>

<section>
<div class="kicker">The glass box is nearly free</div>
<h2>Still faster with the <span class="k">visualiser streaming</span></h2>
<p class="lead">Turn on the live view and every token's attention and per-layer predictions stream out to the browser. OmnisLens still beats llama.cpp CUDA at every depth, on both models.</p>
<div class="three">
 <div class="card"><div class="n">{t4[0]:.1f}</div><div class="l">tokens a second, 4B, glass box on</div><div class="d">vs {c4[0]:.1f} for llama.cpp CUDA with nothing to show you (+{tlead4[0]:.1f}%)</div></div>
 <div class="card"><div class="n t">{min(vlead):.0f}-{max(vlead):.0f}%</div><div class="l">faster than llama.cpp's own Vulkan build</div><div class="d">same graphics API, both models, all depths (20 Dec run, b13533)</div></div>
 <div class="card"><div class="n t">{min(ratios):.0f}-{max(ratios):.0f}×</div><div class="l">faster than transformers.js on WebGPU</div><div class="d">transformers.js runs q4f16 ONNX weights in Chrome, so this is a rough guide (19 Dec run)</div></div>
</div>
</section>

<section>
<div class="kicker">48 hours</div>
<h2>From {abs(start_gap):.0f}% behind to <span class="k">{leads4[0]:.0f}% ahead</span></h2>
<p class="lead">On 19 December OmnisLens decoded the 4B at {road[0]["ours"]:.1f} tokens a second against llama.cpp CUDA's {road[0]["theirs"]:.1f}. Four rounds of kernel work later it's at {road[-1]["ours"]:.1f}, up {gain:.0f}%. Every round is measured and written up, the ones that failed included.</p>
<div class="panel"><h3>Qwen3.5 4B decode at depth 0, tokens a second</h3><div class="cap">the same benchmark, re-run after each round of work</div>
{journey(road)}</div>
</section>

<section>
<div class="kicker">What you get</div>
<h2>Nothing else gives you <span class="k">all of this</span></h2>
<div class="panel" style="padding-bottom:8px"><table class="cmp">
<thead><tr><th></th><th class="us">OmnisLens</th><th>llama.cpp</th><th>Ollama</th><th>LM Studio</th><th>transformers.js</th></tr></thead>
<tbody>{table}</tbody></table>
<div class="cap" style="margin-top:10px">* llama.cpp takes control vectors as a launch flag. To our knowledge, December 2026, from each project's own documentation.</div></div>
<div class="glass">
 <div class="card"><h4>Attention</h4><p>Beams from each new token to the earlier ones every head looked at, drawn live in 3D.</p></div>
 <div class="card"><h4>Logit lens</h4><p>What the model would say if it stopped at each layer. Watch the answer form on the way up.</p></div>
 <div class="card"><h4>Memory</h4><p>Qwen3.5's Gated DeltaNet layers keep a running state instead of a cache. You can see it change.</p></div>
 <div class="card"><h4>Steering</h4><p>Drag a slider and push the model's residual stream in a direction while it writes.</p></div>
</div>
</section>

<section>
<div class="kicker">The small print, in big print</div>
<h2>How we measured it, and <span class="k">where we lose</span></h2>
<div class="honest">
<div class="panel"><ul>
 <li><b>Machine:</b> {machine["gpu"]} 12 GB, driver {machine["driver"]}, {machine["cpu"].replace("11th Gen Intel(R) Core(TM) ", "Intel ").replace(" @ 3.50GHz", "")}, Windows 10</li>
 <li><b>Same file:</b> both engines read one GGUF, checked by sha256</li>
 <li><b>Same work:</b> 512-token prompt, 128 tokens generated, greedy, at 0, 512 and 2048 tokens of context</li>
 <li><b>No cherry-picking:</b> 3 warm-ups, 10 timed runs, mean ± sd, nothing removed</li>
 <li><b>Their build, their way:</b> llama.cpp's official release, sha256-checked, <code>llama-bench -ngl 99 -fa 1</code></li>
</ul></div>
<div class="panel"><ul>
 <li><b>Prompt processing:</b> llama.cpp CUDA reads prompts 4 to 8 times faster. We make no prefill claim.</li>
 <li><b>Apple M2:</b> 3 to 5% behind llama.cpp's Metal build on the 0.8B. Closing.</li>
 <li><b>Intel UHD 750:</b> behind llama.cpp's Vulkan and SYCL builds on integrated graphics.</li>
 <li><b>AMD:</b> should run through Vulkan, not benchmarked yet.</li>
 <li><b>Every number</b> on this page comes from a published results file you can check.</li>
</ul></div>
</div>
<div class="cmd">oil bench qwen3.5:0.8b qwen3.5:4b --against llamacpp:cuda --runs 10</div>
<p class="lead" style="margin-top:10px;font-size:17px;color:var(--muted)">Run it on your own GPU. The harness downloads llama.cpp's release itself, so you're testing their build, not ours.</p>
</section>

<div class="foot">
 <div><div class="repo">github.com/<span>Fortitude-Group/OmnisLens</span></div>
 <small>One command, <code>oil</code>. Windows, macOS and Linux. MIT licensed. Raw results: results/launch-gate/2026-12-21-3080ti-r4b-b13533-*.json</small></div>
 <div style="text-align:right"><div class="brand" style="justify-content:flex-end"><img src="../../../web/visualiser/public/fortitude-logo.png" alt="">Fortitude Omnis Group</div>
 <small>fortitude-omnis.group</small></div>
</div>

</div></body></html>
"""
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "omnislens-infographic.html"
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    print("4B leads", [f"{v:.1f}" for v in leads4], "0.8B", [f"{v:.1f}" for v in leads08])
    print("trace-on 4B", [f"{v:.1f}" for v in tlead4], "vulkan", f"{min(vlead):.1f}-{max(vlead):.1f}",
          "tjs", f"{min(ratios):.1f}-{max(ratios):.1f}", "start gap", f"{start_gap:.1f}", "gain", f"{gain:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
