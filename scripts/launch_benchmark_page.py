"""Build docs/launch/benchmark/ from `oil bench` result files (T094, FR-024).

Every figure on the page is read from a results JSON, links to that JSON, and sits under the
command that produced it. Run from the repo root:

    python scripts/launch_benchmark_page.py

It copies each JSON and the HTML report `oil bench` wrote beside it into
docs/launch/benchmark/data/, then writes docs/launch/benchmark/index.html.
"""

import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "launch" / "benchmark"
DATA = OUT / "data"
GATE = ROOT / "results" / "launch-gate"
BASE = ROOT / "results" / "baseline"

# The clean runs quoted in specs/002-glass-box-engine/measurements/launch-gate.md.
HEAD_B13533 = {m: GATE / f"2026-12-21-3080ti-r4b-b13533-qwen3.5-{m}.json" for m in ("4b", "0.8b")}
HEAD_B13435 = {m: GATE / f"2026-12-21-3080ti-r4-b13435-qwen3.5-{m}.json" for m in ("4b", "0.8b")}
BASELINE = {m: BASE / f"2026-12-19-3080ti-qwen3.5-{m}.json" for m in ("4b", "0.8b")}
TRANSFORMERS = {m: BASE / f"2026-12-19-3080ti-transformersjs-qwen3.5-{m}.json" for m in ("4b", "0.8b")}
M2 = GATE / "2026-12-20-m2-b13533.json"
UHD = GATE / "2026-12-21-uhd750-b13533.json"

MODEL_NAME = {"4b": "Qwen3.5 4B Q4_K_M", "0.8b": "Qwen3.5 0.8B Q8_0"}


def load(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    d["_path"] = path
    return d


def publish(d):
    """Copy the JSON and its HTML report into data/ and return the JSON's page-relative href."""
    DATA.mkdir(parents=True, exist_ok=True)
    src = d["_path"]
    shutil.copyfile(src, DATA / src.name)
    rep = src.with_suffix(".html")
    if rep.exists():
        shutil.copyfile(rep, DATA / rep.name)
    return f"data/{src.name}"


def command(d):
    """The command as anyone would type it: drop the local path to the binary."""
    return re.sub(r"^.*?oil(\.exe)?\s", "oil ", d["command_line"])


def engine_label(e):
    if e["name"] == "omnis-lens":
        trace = ", trace on" if e.get("trace") == "on" else ""
        return f"OmnisLens ({e['backend'].capitalize()}){trace}"
    backend = e["backend"].split("-")[0]
    backend = {"cuda": "CUDA", "sycl": "SYCL"}.get(backend, backend.capitalize())
    return f"{e['name']} {e['version']} {backend}"


def cell(d, engine, measure, depth):
    for r in d["results"]:
        if r["engine"] == engine and r["measure"] == measure and r["depth"] == depth:
            return r
    return None


def find_engine(d, name, trace=None, backend=None):
    for i, e in enumerate(d["engines"]):
        if e["name"] != name:
            continue
        if trace is not None and e.get("trace", "off") != trace:
            continue
        if backend is not None and not e["backend"].startswith(backend):
            continue
        return i
    return None


def table(rows, depths, href, measure, best_high=True):
    """rows: list of (label, d, engine index). Bold the best mean in each column."""
    out = ["<table><tr><th>Engine</th>"]
    out += [f"<th>depth {dp}</th>" for dp in depths]
    out.append("</tr>")
    best = {}
    for dp in depths:
        vals = [cell(d, i, measure, dp) for _, d, i in rows]
        means = [v["mean"] for v in vals if v]
        if means:
            best[dp] = max(means) if best_high else min(means)
    for label, d, i in rows:
        out.append(f"<tr><td>{html.escape(label)}</td>")
        for dp in depths:
            c = cell(d, i, measure, dp)
            if not c:
                out.append("<td class=missing>not measured</td>")
                continue
            cls = " class=best" if c["mean"] == best.get(dp) else ""
            out.append(
                f'<td{cls}><a href="{href(d)}">{c["mean"]:.1f} ± {c["sd"]:.1f}</a>'
                f' <small>n={len(c["samples"])}</small></td>'
            )
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def lead(ours, theirs):
    return 100.0 * (ours / theirs - 1.0)


def cmd_block(ds):
    seen = []
    for d in ds:
        c = command(d)
        if c not in seen:
            seen.append(c)
    return "".join(f"<pre><code>{html.escape(c)}</code></pre>" for c in seen)


def machine_line(d):
    m = d["machine"]
    return html.escape(
        f"{m['gpu']} ({m['vram_mb'] // 1024} GB, driver {m['driver']}, {m['backend_api']}), "
        f"{m['cpu']}, {m['ram_gb']} GB, {m['os']}"
    )


def main():
    head = {m: load(p) for m, p in HEAD_B13533.items()}
    old = {m: load(p) for m, p in HEAD_B13435.items()}
    base = {m: load(p) for m, p in BASELINE.items()}
    tjs = {m: load(p) for m, p in TRANSFORMERS.items() if p.exists()}
    extra = {k: load(p) for k, p in (("m2", M2), ("uhd", UHD)) if p.exists()}
    hrefs = {}

    def href(d):
        key = d["_path"]
        if key not in hrefs:
            hrefs[key] = publish(d)
        return hrefs[key]

    depths = head["4b"]["protocol"]["depths"]
    proto = head["4b"]["protocol"]
    parts = []

    # Headline: the lead over llama.cpp CUDA, worked out from the files themselves.
    h4 = head["4b"]
    ours4 = find_engine(h4, "omnis-lens", trace="off")
    cuda4 = find_engine(h4, "llama.cpp")
    leads = [
        lead(cell(h4, ours4, "decode_tok_s", dp)["mean"], cell(h4, cuda4, "decode_tok_s", dp)["mean"])
        for dp in depths
    ]
    parts.append(
        "<p class=lede>On an RTX 3080 Ti, OmnisLens on Vulkan decodes Qwen3.5 4B "
        f"<strong>{min(leads):.1f}% to {max(leads):.1f}% faster than llama.cpp on CUDA</strong> "
        f"(build {h4['engines'][cuda4]['version']}, the newest on the day), at every context depth "
        "we measured. Same GGUF file, same prompt, same settings. Every number below links to the "
        "results file it came from, and the command that made it sits under each table.</p>"
    )

    for m in ("4b", "0.8b"):
        d = head[m]
        ours = find_engine(d, "omnis-lens", trace="off")
        traced = find_engine(d, "omnis-lens", trace="on")
        cuda = find_engine(d, "llama.cpp")
        ls = [
            f"{lead(cell(d, ours, 'decode_tok_s', dp)['mean'], cell(d, cuda, 'decode_tok_s', dp)['mean']):+.1f}%"
            for dp in depths
        ]
        parts.append(f"<h2>{MODEL_NAME[m]}: decode, tokens a second (higher is better)</h2>")
        parts.append(
            table(
                [
                    (engine_label(d["engines"][ours]), d, ours),
                    (engine_label(d["engines"][traced]) + " (visualiser streaming)", d, traced),
                    (engine_label(d["engines"][cuda]), d, cuda),
                ],
                depths,
                href,
                "decode_tok_s",
            )
        )
        parts.append(
            f"<p>Lead over llama.cpp CUDA at depth {', '.join(map(str, depths))}: "
            f"<strong>{', '.join(ls)}</strong>.</p>"
        )
        parts.append(cmd_block([d]))

    parts.append("<h2>Against the pinned llama.cpp build</h2>")
    parts.append(
        "<p>The launch was gated on beating the build we pinned when the work started as well as "
        "the newest one. Decode, tokens a second:</p>"
    )
    for m in ("4b", "0.8b"):
        d = old[m]
        ours = find_engine(d, "omnis-lens", trace="off")
        cuda = find_engine(d, "llama.cpp")
        parts.append(f"<h3>{MODEL_NAME[m]}</h3>")
        parts.append(
            table(
                [(engine_label(d["engines"][ours]), d, ours), (engine_label(d["engines"][cuda]), d, cuda)],
                depths,
                href,
                "decode_tok_s",
            )
        )
    parts.append(cmd_block(old.values()))

    # Where we lose. Published on purpose.
    parts.append("<h2>Where OmnisLens loses</h2>")
    ratios = []
    for d in head.values():
        o = find_engine(d, "omnis-lens", trace="off")
        c = find_engine(d, "llama.cpp")
        ratios += [
            cell(d, c, "prefill_tok_s", dp)["mean"] / cell(d, o, "prefill_tok_s", dp)["mean"] for dp in depths
        ]
    parts.append(
        "<p><strong>Prompt processing.</strong> llama.cpp's CUDA prefill reads a 512-token prompt "
        f"{min(ratios):.1f} to {max(ratios):.1f} times faster than OmnisLens on this card. We make no "
        "prefill claim. Prefill, tokens a second:</p>"
    )
    for m in ("4b", "0.8b"):
        d = head[m]
        ours = find_engine(d, "omnis-lens", trace="off")
        cuda = find_engine(d, "llama.cpp")
        parts.append(f"<h3>{MODEL_NAME[m]}</h3>")
        parts.append(
            table(
                [(engine_label(d["engines"][ours]), d, ours), (engine_label(d["engines"][cuda]), d, cuda)],
                depths,
                href,
                "prefill_tok_s",
            )
        )
    for key, title in (("m2", "Apple M2 (Mac mini, 8 GB)"), ("uhd", "Intel UHD Graphics 750 (integrated)")):
        if key not in extra:
            continue
        d = extra[key]
        rows = [(engine_label(e), d, i) for i, e in enumerate(d["engines"])]
        parts.append(f"<h3>{title}: Qwen3.5 0.8B decode, tokens a second</h3>")
        parts.append(table(rows, d["protocol"]["depths"], href, "decode_tok_s"))
        parts.append(f"<p class=machine>{machine_line(d)}</p>")
        parts.append(cmd_block([d]))

    # How we got here.
    parts.append("<h2>Two days earlier</h2>")
    parts.append(
        "<p>The baseline run on 19 December, before any of the decode work, on the same machine "
        "against llama.cpp b13435. OmnisLens was behind on both models:</p>"
    )
    for m in ("4b", "0.8b"):
        d = base[m]
        rows = [
            (engine_label(e), d, i)
            for i, e in enumerate(d["engines"])
            if e.get("trace", "off") == "off" and e["backend"] in ("vulkan", "cuda-12.4")
        ]
        parts.append(f"<h3>{MODEL_NAME[m]}</h3>")
        parts.append(table(rows, depths, href, "decode_tok_s"))
    parts.append(cmd_block(base.values()))

    if tjs:
        parts.append("<h2>transformers.js</h2>")
        parts.append(
            "<p>transformers.js can't read GGUF, so it runs onnx-community's q4f16 ONNX builds of the "
            "same models in Chrome on WebGPU. Different weights, so treat this as a rough guide. "
            "Decode, tokens a second:</p>"
        )
        for m, d in tjs.items():
            rows = [(engine_label(e) if e["name"] != "transformers.js" else "transformers.js (WebGPU, q4f16)", d, i)
                    for i, e in enumerate(d["engines"])]
            parts.append(f"<h3>{MODEL_NAME[m]}</h3>")
            parts.append(table(rows, d["protocol"]["depths"], href, "decode_tok_s"))
        parts.append(cmd_block(tjs.values()))

    parts.append("<h2>How it was measured</h2>")
    parts.append(
        "<ul>"
        f"<li>Machine: {machine_line(h4)}.</li>"
        f"<li>{proto['warmup']} warm-up runs, then {proto['runs']} timed runs per engine and depth. "
        f"Prompt {proto['prompt_tokens']} tokens, generate {proto['gen_tokens']}, greedy sampling. "
        "Cells are mean ± standard deviation. No outliers removed: "
        f"{html.escape(proto['outlier_policy'])}.</li>"
        "<li>Every engine reads the same GGUF file, checked by sha256. llama.cpp is the official "
        "release archive, downloaded by the harness and checked against its published sha256, run as "
        "<code>llama-bench -ngl 99 -fa 1</code> pinned to the same GPU.</li>"
        "<li>\"Depth\" is how many tokens are already in the context when decoding starts.</li>"
        "<li>The OmnisLens rows run with the internals stream compiled in. \"Trace on\" means the "
        "visualiser is connected and receiving every token's attention and logit lens.</li>"
        "<li>The benchmark harness is in this repository (<code>crates/omnis-lens-bench</code>). "
        "Install OmnisLens, run the command under any table, and you get the same JSON format.</li>"
        "</ul>"
    )

    body = "\n".join(parts)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmnisLens benchmarks: faster than llama.cpp CUDA on an RTX 3080 Ti</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:62rem;margin:2rem auto;padding:0 1rem;color:#1b1b1b}}
h1{{margin-bottom:.2rem}}h2{{margin-top:2.2rem}}table{{border-collapse:collapse;width:100%;margin:.5rem 0 1rem}}
th,td{{border:1px solid #ccc;padding:.35rem .6rem;text-align:left}}th{{background:#f3f3f3}}
td.best{{font-weight:700;background:#eef7ee}}td.missing{{color:#8a1f11}}td a{{color:inherit}}
pre{{background:#f3f3f3;padding:.5rem .7rem;overflow-x:auto}}.lede{{font-size:1.15rem}}
.machine{{color:#555;font-size:.9rem}}footer{{margin:3rem 0 1rem;color:#555;font-size:.9rem}}</style></head><body>
<h1>OmnisLens benchmarks</h1>
<p>Decode speed against llama.cpp, measured with <code>oil bench</code>. Results from {html.escape(h4['run_id'])} and the runs listed below.</p>
{body}
<footer>OmnisLens is MIT licensed, by <a href="https://fortitude-omnis.group/?utm_source=github&amp;utm_medium=repo&amp;utm_campaign=omnislens-launch&amp;utm_content=docs-benchmark">Fortitude Omnis Group</a>.</footer>
</body></html>
"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {OUT / 'index.html'} with {len(hrefs)} results files in {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
