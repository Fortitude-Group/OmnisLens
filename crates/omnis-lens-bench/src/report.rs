//! Report renderer (T081): Markdown and a self-contained HTML page from one result file.
//!
//! The rules it enforces are in `contracts/benchmark-result.md`: every engine x measure cell is
//! shown, losses included (3); a failed engine reads "not measured: reason", never a blank or a
//! zero (4); every measure has a one-line what and why (5); the words "faster" and "slower" are
//! generated here from the same file and nowhere else (6); the machine record, the model, the
//! protocol, the exact command line and the sd and sample count are always on the page (7).
//! Both renderers walk the same [`Report`], so they cannot disagree.

use crate::harness::{BenchResult, EngineInfo, Measure, ResultRow};

/// The name that marks the engine being claimed about.
pub const OURS: &str = "omnis-lens";

pub fn explainer(m: Measure) -> &'static str {
    match m {
        Measure::LoadMs => {
            "load time (ms): how long the model takes to load before the first prompt; lower is better"
        }
        Measure::TtftMs => {
            "time to first token (ms): how long you wait after sending a prompt before text starts; lower is better"
        }
        Measure::PrefillTokS => "prefill (tok/s): how fast the prompt is read in; higher is better",
        Measure::DecodeTokS => "decode (tok/s): how fast text appears once it starts; higher is better",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    pub text: String,
    /// Best in its column among the engines that have a number.
    pub best: bool,
    /// "not measured" or "not reported": there is no number.
    pub missing: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub measure: Measure,
    pub what: &'static str,
    pub headers: Vec<String>,
    pub rows: Vec<(String, Vec<Cell>)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub title: String,
    pub claims: Vec<String>,
    pub facts: Vec<(String, String)>,
    pub tables: Vec<Table>,
    pub failures: Vec<String>,
    pub not_measured: Vec<String>,
    pub notes: Vec<String>,
}

/// Mean and sd to the same precision, chosen from the mean.
fn fmt_pair(measure: Measure, mean: f64, sd: f64) -> String {
    let dp = if matches!(measure, Measure::LoadMs | Measure::TtftMs) || mean >= 100.0 {
        1
    } else {
        2
    };
    format!("{mean:.dp$} \u{b1} {sd:.dp$}")
}

fn row(r: &BenchResult, engine: usize, m: Measure, depth: u32) -> Option<&ResultRow> {
    r.results
        .iter()
        .find(|x| x.engine == engine && x.measure == m && x.depth == depth)
}

fn engine_line(e: &EngineInfo) -> String {
    let mut s = e.label();
    if let Some(f) = &e.flags {
        s.push_str(&format!(" [{f}]"));
    }
    if let Some(m) = &e.model {
        s.push_str(&format!(" model {m}"));
    }
    if let Some(n) = &e.note {
        s.push_str(&format!(" ({n})"));
    }
    s
}

fn reasons<'a>(r: &'a BenchResult, e: &EngineInfo) -> Vec<&'a str> {
    let label = e.label();
    r.not_measured
        .iter()
        .filter(|n| n.engine == label)
        .map(|n| n.reason.as_str())
        .collect()
}

fn missing_text(r: &BenchResult, i: usize, m: Measure, depth: u32) -> String {
    let e = &r.engines[i];
    let key = format!("{} depth {depth}:", m.key());
    let rs = reasons(r, e);
    if let Some(x) = rs.iter().find(|x| x.starts_with(&key)) {
        return format!("not measured: {x}");
    }
    if !r.results.iter().any(|x| x.engine == i) && !rs.is_empty() {
        return format!("not measured: {}", rs.join("; "));
    }
    if r.results.iter().any(|x| x.engine == i && x.measure == m) {
        return "not measured: no result at this depth".into();
    }
    "not reported by this engine".into()
}

fn tables(r: &BenchResult) -> Vec<Table> {
    Measure::ALL
        .iter()
        .map(|&m| {
            let rows = (0..r.engines.len())
                .map(|i| {
                    let cells = r
                        .protocol
                        .depths
                        .iter()
                        .map(|&d| match row(r, i, m, d) {
                            Some(x) => {
                                let best =
                                    r.results
                                        .iter()
                                        .filter(|y| y.measure == m && y.depth == d)
                                        .all(|y| {
                                            if m.higher_is_better() {
                                                x.mean >= y.mean
                                            } else {
                                                x.mean <= y.mean
                                            }
                                        });
                                Cell {
                                    text: format!("{} (n={})", fmt_pair(m, x.mean, x.sd), x.samples.len()),
                                    best,
                                    missing: false,
                                }
                            }
                            None => Cell {
                                text: missing_text(r, i, m, d),
                                best: false,
                                missing: true,
                            },
                        })
                        .collect();
                    (engine_line(&r.engines[i]), cells)
                })
                .collect();
            Table {
                measure: m,
                what: explainer(m),
                headers: r.protocol.depths.iter().map(|d| format!("depth {d}")).collect(),
                rows,
            }
        })
        .collect()
}

/// Sentences like "On `<gpu>`, running `<model>`, omnis-lens ... decoded 12.3% faster than ...". Each
/// is made only from rows of this one file. A direction is stated only when the mean +- sd bands
/// of the two engines do not overlap; otherwise the sentence says there is no clear difference.
pub fn claims(r: &BenchResult) -> Vec<String> {
    let mut out = Vec::new();
    let ours: Vec<usize> = (0..r.engines.len())
        .filter(|&i| r.engines[i].name == OURS)
        .collect();
    for &o in &ours {
        for (j, rival) in r
            .engines
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != o && r.engines[*j].name != OURS)
        {
            for (m, verb) in [
                (Measure::DecodeTokS, "decoded"),
                (Measure::PrefillTokS, "prefilled"),
            ] {
                for &d in &r.protocol.depths {
                    let (Some(a), Some(b)) = (row(r, o, m, d), row(r, j, m, d)) else {
                        continue;
                    };
                    let who = format!("{} ({})", engine_line(&r.engines[o]), r.model.file);
                    let vs = engine_line(rival);
                    let nums = format!(
                        "{} vs {} tok/s, n={} and n={}",
                        fmt_pair(m, a.mean, a.sd),
                        fmt_pair(m, b.mean, b.sd),
                        a.samples.len(),
                        b.samples.len()
                    );
                    let head = format!("On {}, at depth {d}, {who} {verb}", r.machine.gpu);
                    let pct = (a.mean / b.mean - 1.0) * 100.0;
                    out.push(if a.mean - a.sd > b.mean + b.sd {
                        format!("{head} {pct:.1}% faster than {vs} ({nums}).")
                    } else if b.mean - b.sd > a.mean + a.sd {
                        format!("{head} {:.1}% slower than {vs} ({nums}).", -pct)
                    } else {
                        format!("{head} no clearly different speed from {vs}: the bands overlap ({nums}).")
                    });
                }
            }
        }
    }
    out
}

pub fn build(r: &BenchResult, json_href: &str) -> Report {
    let m = &r.machine;
    let p = &r.protocol;
    let facts = vec![
        ("Run".into(), r.run_id.clone()),
        ("Command line".into(), r.command_line.clone()),
        ("Raw data".into(), json_href.to_string()),
        ("GPU".into(), format!("{} ({} MB VRAM)", m.gpu, m.vram_mb)),
        ("Driver / API".into(), format!("{} / {}", m.driver, m.backend_api)),
        ("OS".into(), m.os.clone()),
        ("CPU / RAM".into(), format!("{} / {} GB", m.cpu, m.ram_gb)),
        ("Power / clocks".into(), format!("{} / {}", m.power, m.clocks)),
        (
            "Model".into(),
            format!(
                "{} ({} bytes, sha256 {}, arch {})",
                r.model.file, r.model.bytes, r.model.sha256, r.model.arch
            ),
        ),
        (
            "Protocol".into(),
            format!(
                "{} warm-up and {} measured runs per cell, prompt {} tokens, generate {}, depths {:?}, {}, interleaved {}, speculative {}, tokenisation {}, timeout {} s",
                p.warmup,
                p.runs,
                p.prompt_tokens,
                p.gen_tokens,
                p.depths,
                p.sampling,
                p.interleaved,
                p.speculative,
                p.tokenisation,
                p.timeout_s
            ),
        ),
        ("Outlier policy".into(), p.outlier_policy.clone()),
    ];
    let failures = r
        .failures
        .iter()
        .map(|f| {
            format!(
                "{} at depth {}, run {}: {} ({})",
                r.engines.get(f.engine).map(EngineInfo::label).unwrap_or_default(),
                f.depth,
                f.run + 1,
                f.kind,
                f.detail
            )
        })
        .collect();
    let not_measured = r
        .not_measured
        .iter()
        .map(|n| format!("{}: {}", n.engine, n.reason))
        .collect();
    let mut notes = vec!["Each cell is mean \u{b1} sd (n = number of runs kept). A bold cell is the best in its column; the other engines' cells are shown whether or not they win.".to_string()];
    if let Some(pa) = &r.parity {
        notes.push(format!(
            "Parity against {}: {} prompts, {:.1}% token agreement, median first divergence at token {:.1}.",
            pa.against, pa.prompts, pa.token_agreement_pct, pa.first_divergence_median
        ));
    }
    Report {
        title: format!("OmnisLens benchmark: {} on {}", r.model.file, m.gpu),
        claims: claims(r),
        facts,
        tables: tables(r),
        failures,
        not_measured,
        notes,
    }
}

pub fn markdown(r: &BenchResult, json_href: &str) -> String {
    let rep = build(r, json_href);
    let mut s = format!("# {}\n\n", rep.title);
    for c in &rep.claims {
        s.push_str(&format!("- {c}\n"));
    }
    s.push_str("\n## Machine, model and protocol\n\n");
    for (k, v) in &rep.facts {
        s.push_str(&format!("- **{k}**: {v}\n"));
    }
    for t in &rep.tables {
        s.push_str(&format!(
            "\n## {}\n\n_{}_\n\n| Engine | {} |\n|---|{}\n",
            t.measure.key(),
            t.what,
            t.headers.join(" | "),
            "---|".repeat(t.headers.len())
        ));
        for (name, cells) in &t.rows {
            let cs: Vec<String> = cells
                .iter()
                .map(|c| {
                    if c.best {
                        format!("**{}**", c.text)
                    } else {
                        c.text.clone()
                    }
                })
                .collect();
            s.push_str(&format!(
                "| {} | {} |\n",
                name.replace('|', "\\|"),
                cs.join(" | ")
            ));
        }
    }
    for (title, items) in [
        ("Failed or timed-out runs", &rep.failures),
        ("Not measured", &rep.not_measured),
        ("Notes", &rep.notes),
    ] {
        if !items.is_empty() {
            s.push_str(&format!("\n## {title}\n\n"));
            for i in items {
                s.push_str(&format!("- {i}\n"));
            }
        }
    }
    s
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// One self-contained HTML document: inline CSS, no scripts, no external requests.
pub fn html(r: &BenchResult, json_href: &str) -> String {
    let rep = build(r, json_href);
    let mut s = format!(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{t}</title><style>body{{font:15px/1.5 system-ui,sans-serif;max-width:70rem;margin:2rem auto;padding:0 1rem;color:#1b1b1b}}table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}th,td{{border:1px solid #ccc;padding:.35rem .6rem;text-align:left;vertical-align:top}}th{{background:#f3f3f3}}td.best{{font-weight:700;background:#eef7ee}}td.missing{{color:#8a1f11;background:#fdf1ef}}dt{{font-weight:700}}dd{{margin:0 0 .4rem 0;word-break:break-word}}code{{background:#f3f3f3;padding:0 .2rem}}</style></head><body>\n<h1>{t}</h1>\n",
        t = esc(&rep.title)
    );
    if !rep.claims.is_empty() {
        s.push_str("<ul class=\"claims\">");
        for c in &rep.claims {
            s.push_str(&format!("<li>{}</li>", esc(c)));
        }
        s.push_str("</ul>\n");
    }
    s.push_str("<h2>Machine, model and protocol</h2>\n<dl>");
    for (k, v) in &rep.facts {
        let v = if k == "Raw data" {
            format!("<a href=\"{h}\">{h}</a>", h = esc(v))
        } else if k == "Command line" {
            format!("<code>{}</code>", esc(v))
        } else {
            esc(v)
        };
        s.push_str(&format!("<dt>{}</dt><dd>{v}</dd>", esc(k)));
    }
    s.push_str("</dl>\n");
    for t in &rep.tables {
        s.push_str(&format!(
            "<h2>{}</h2>\n<p><em>{}</em></p>\n<table><thead><tr><th>Engine</th>",
            t.measure.key(),
            esc(t.what)
        ));
        for h in &t.headers {
            s.push_str(&format!("<th>{}</th>", esc(h)));
        }
        s.push_str("</tr></thead><tbody>\n");
        for (name, cells) in &t.rows {
            s.push_str(&format!("<tr><th>{}</th>", esc(name)));
            for c in cells {
                let class = if c.best {
                    " class=\"best\""
                } else if c.missing {
                    " class=\"missing\""
                } else {
                    ""
                };
                s.push_str(&format!("<td{class}>{}</td>", esc(&c.text)));
            }
            s.push_str("</tr>\n");
        }
        s.push_str("</tbody></table>\n");
    }
    for (title, items) in [
        ("Failed or timed-out runs", &rep.failures),
        ("Not measured", &rep.not_measured),
        ("Notes", &rep.notes),
    ] {
        if !items.is_empty() {
            s.push_str(&format!("<h2>{title}</h2>\n<ul>"));
            for i in items {
                s.push_str(&format!("<li>{}</li>", esc(i)));
            }
            s.push_str("</ul>\n");
        }
    }
    s.push_str("</body></html>\n");
    s
}
