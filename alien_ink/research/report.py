"""Build presentation data, then render offline Markdown and SVG."""

import json
import re
from dataclasses import dataclass
from html import escape
from textwrap import dedent

from .archive import ROOT, available_xperiments, boards, folder, load_xperiment, local
from .cases import load_cases
from .leaderboard import PROTOCOLS, exclusion, frontier, rank_results
from .results import Result, curve, load_results
from .xperiment import Xperiment


@dataclass(frozen=True)
class Report:
    experiment: Xperiment
    runs: tuple[Result, ...]
    baselines: tuple[Result, ...]
    analysis: str
    curves: tuple
    controls: tuple
    cases: tuple
    crossings: tuple


def report_data(x, results, root):
    runs = tuple(r for r in results if r.slug == x.slug)
    baselines = tuple(r for r in results if r.slug in x.references or r.run_name in x.run_refs)
    lines = []
    controls = []
    crossings = []
    for r in runs + baselines:
        base = folder(root, r.slug) / "runs" / r.run_name
        if (base / "validation.csv").exists():
            rows = curve((base / "validation.csv").read_bytes())
            points = [(int(row["step"]), float(row["eval_perplexity"])) for row in rows]
            if r in runs and x.perplexity_target is not None and "elapsed_sec" in rows[0]:
                hit = next(
                    (row for row in rows if float(row["eval_perplexity"]) < x.perplexity_target),
                    None,
                )
                crossings.append((
                    link(r, "../"),
                    int(hit["step"]) if hit else "Not reached",
                    float(hit["elapsed_sec"]) if hit else None,
                ))
            lines.append(
                (
                    r.run_name
                    if sum(other.case == r.case for other in runs + baselines) > 1
                    else r.case,
                    points,
                )
            )
        if r in runs and (base / "run_config.json").exists():
            cfg = json.loads((base / "run_config.json").read_text())
            trainer = cfg.get("trainer", {})
            controls.append(
                (
                    r.case,
                    cfg.get("data", {}).get("max_train_samples"),
                    *(
                        trainer.get(k)
                        for k in (
                            "seed",
                            "num_train_epochs",
                            "optim",
                            "learning_rate",
                            "lr_scheduler_type",
                        )
                    ),
                    r.evaluation.get("block_size"),
                    r.provenance.get("precision"),
                )
            )
    notes = local(folder(root, x.slug), "analysis.md")
    return Report(
        x,
        runs,
        baselines,
        notes.read_text() if notes.exists() else "",
        tuple(lines),
        tuple(controls),
        tuple(load_cases(x, root).values()) if x.executor else (),
        tuple(crossings),
    )


def chart(lines):
    xmax = max(1, max(x for _, points in lines for x, y in points))
    ys = [y for _, points in lines for x, y in points]
    low, high = min(ys), max(ys)
    span = high - low or 1
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {338 + 22 * len(lines)}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14" fill="#24344a"><text x="16" y="23">Validation perplexity</text>'
    ]
    for i in range(6):
        y = 40 + 48 * i
        svg.append(
            f'<path d="M65 {y}H765" stroke="#ddd"/><text x="8" y="{y + 5}">{high - span * i / 5:.2f}</text><text x="{65 + 140 * i}" y="303" text-anchor="middle">{xmax * i / 5:.0f}</text>'
        )
    svg.append('<text x="390" y="324">Step</text>')
    for i, (label, points) in enumerate(lines):
        color = f"hsl({i * 137 % 360},70%,36%)"
        coords = " ".join(
            f"{65 + 700 * x / xmax:.2f},{40 + 240 * (high - y) / span:.2f}" for x, y in points
        )
        svg.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/><text x="65" y="{345 + i * 22}" fill="{color}">{escape(label)}</text>'
        )
    return "\n".join(svg + ["</g></svg>"]) + "\n"


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value).replace("|", "\\|")


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(display, row)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def link(r, prefix):
    return f"[{r.case}]({prefix}{r.slug}/report.md) · [{r.run_name}]({prefix}{r.slug}/runs/{r.run_name}/result.json)"


def measurements(r, keys):
    return [r.metrics.get(k) for k in keys]


def wrap_prose(block):
    """Wrap generated paragraphs without splitting inline code or Markdown links."""
    lines = []
    fence = None
    for line in block.split("\n"):
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~"):
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            lines.append(line)
            continue
        if fence or len(line) <= 83 or line.startswith((" ", "\t", "|", "#")):
            lines.append(line)
            continue
        bullet = line.startswith("- ")
        indent = "  " if bullet else ""
        row = "-" if bullet else ""
        tokens = re.findall(r"!?\[[^\]]*\]\([^)]+\)\S*|`[^`]+`\S*|\S+", line[2:] if bullet else line)
        for token in tokens:
            if len(token) + len(indent) > 83 and "](" in token:
                label, path = token.split("](", 1)
                token = label + "](\n" + indent + path
            if row and row != "-" and len(row) + 1 + len(token.split("\n")[0]) > 83:
                lines.append(row)
                row = indent + token
            else:
                row = f"{row} {token}" if row else token
            if "\n" in row:
                first, row = row.split("\n")
                lines.append(first)
        lines.append(row)
    return "\n".join(lines)


def render_board(board, results):
    ranked = rank_results(board, results)
    best = frontier(board, ranked) if board.pareto else set()
    extra = ["Pareto optimal"] if board.pareto else []
    columns = board.columns if board.metric in board.columns else (board.metric, *board.columns)
    rows = [
        [
            i,
            link(r, "../xperiments/"),
            *measurements(r, columns),
            *(["yes" if r.run_name in best else "no"] if extra else []),
        ]
        for i, r in enumerate(ranked, 1)
    ]
    parts = [
        "# " + board.title,
        f"- Protocol `{board.protocol}`\n- {board.direction} `{board.metric}`\n- [Definition](../../alien_ink/xdeck/leaderboards/{board.slug}.py)",
    ]
    if extra:
        parts.append(
            "Minimize "
            + ", ".join(board.pareto)
            + ". A run is Pareto optimal when no other run matches or improves every measure and improves at least one."
        )
    parts.append(table(["Rank", "Case and evidence", *columns, *extra], rows))
    excluded = [
        (link(r, "../xperiments/"), reason) for r in results if (reason := exclusion(board, r))
    ]
    if excluded:
        parts.extend(["## Exclusions", table(["Run", "Reason"], excluded)])
    return "\n\n".join(map(wrap_prose, parts)) + "\n"


def markdown(report):
    x = report.experiment
    recipe_dir = f"../../../alien_ink/xdeck/xperiments/{x.slug}"
    parts = [
        "# " + x.title,
        x.date + f" · [Research index](../../README.md)\n\n[Definition]({recipe_dir}/xperiment.py)",
    ]
    for title, value in [
        ("Research question", x.description),
        ("Hypothesis", x.hypothesis),
        ("Method", x.method),
        ("Success criteria", x.success_criteria),
        ("Architecture", f"`{x.architecture}`" if x.architecture else ""),
    ]:
        if value:
            parts.extend(["## " + title, dedent(value).strip()])
    if report.controls:
        parts.extend(
            [
                "## Experimental controls",
                table(
                    [
                        "Case",
                        "Train examples",
                        "Seed",
                        "Epochs",
                        "Optimizer",
                        "Learning rate",
                        "Schedule",
                        "Block size",
                        "Precision",
                    ],
                    report.controls,
                ),
            ]
        )
    quality = (
        "trainable_params",
        "tokens_trained",
        "final_eval_loss",
        "final_perplexity",
        "best_perplexity",
    )
    cost = (
        "tokens_per_sec",
        "train_runtime_sec",
        "gpu_mean_power_w",
        "gpu_peak_memory_mib",
        "gpu_energy_kwh",
    )
    if any("peak_cuda_reserved_mib" in r.metrics for r in report.runs):
        cost += ("peak_cuda_reserved_mib",)
    for title, runs, keys in [
        ("Results", report.runs, quality),
        ("Referenced runs", report.baselines, quality),
        ("Training efficiency and whole-GPU estimates", report.runs, cost),
    ]:
        if runs:
            parts.extend(
                [
                    "## " + title,
                    table(
                        ["Case and evidence", "Status", *keys],
                        [[link(r, "../"), r.status, *measurements(r, keys)] for r in runs],
                    ),
                ]
            )
    if report.crossings:
        parts.extend([
            f"## First validation below {x.perplexity_target} perplexity",
            table(["Case and evidence", "Step", "Elapsed seconds"], report.crossings),
        ])
    verified = [r for r in report.runs if "final_reloaded_loss" in r.metrics]
    if verified:
        keys = (
            "final_checkpoint_step",
            "final_reloaded_loss",
            "best_checkpoint_step",
            "best_reloaded_loss",
        )
        parts.extend([
            "## Checkpoint verification",
            table(
                ["Case and evidence", *keys],
                [[link(r, "../"), *measurements(r, keys)] for r in verified],
            ),
        ])
    if report.curves:
        parts.append("![Validation perplexity by step](figures/validation-comparison.svg)")
    if report.analysis:
        parts.append(report.analysis.strip())
    if x.runner or x.executor:
        command = f"python bin/xdeck.py run {x.slug}"
        previews = [f"{command} --dry-run"]
        previews.extend(
            f"{command} --case {c.name} --dry-run" for c in report.cases if not c.default
        )
        recipe = (
            f"[Cases]({recipe_dir}/cases.py)" if x.executor else f"[Runner](../../../{x.runner})"
        )
        parts.extend(
            [
                "## Reproduction",
                "\n".join([f"- {recipe}", *[
                    f"- [{m}](../../../alien_ink/zdeck/{m}.py)" for m in x.manifests
                ]]),
                "```sh\n" + "\n".join(previews) + "\n```",
            ]
        )
    if x.references:
        parts.append(
            "## Related work\n\n" + "\n".join(f"- [{s}](../{s}/report.md)" for s in x.references)
        )
    if report.runs:
        parts.append("## Artifacts")
    for r in report.runs:
        parts.append(
            f"### {r.case}\n\n"
            + "\n".join(
                f"- [{k}](runs/{r.run_name}/{k})" if a["retained"] else f"- {k} (local only)"
                for k, a in r.artifacts.items()
            )
        )
    return "\n\n".join(map(wrap_prose, parts)) + "\n"


def render_report(slug, root=ROOT):
    return markdown(report_data(load_xperiment(slug, root), load_results(root=root), root))


MARKER = "<!-- generated listing -->"


def products(root=ROOT, only=None):
    xs = available_xperiments(root)
    results = load_results(root=root)
    names = {r.run_name for r in results}
    slugs = {x.slug for x in xs}
    records = {p.name for p in local(root, "xperiments").glob("*") if p.is_dir()}
    if records - slugs:
        raise ValueError(f"Research records without definitions: {sorted(records - slugs)}")
    index = []
    for x in xs:
        if set(x.references) - slugs or set(x.run_refs) - names:
            raise ValueError(f"Broken reference in {x.slug}")
        if x.runner and not local(root.parent, x.runner).is_file():
            raise ValueError(x.runner)
        for manifest in x.manifests:
            if (
                not manifest.isidentifier()
                or not local(root.parent, f"alien_ink/zdeck/{manifest}.py").is_file()
            ):
                raise ValueError(manifest)
        data = report_data(x, results, root)
        base = folder(root, x.slug)
        if not only or only == x.slug:
            yield base / "report.md", markdown(data)
            if data.curves:
                yield base / "figures/validation-comparison.svg", chart(data.curves)
        status = ", ".join(sorted({r.status for r in data.runs})) or "planned"
        index.append(
            [
                x.date,
                f"[{x.title}](xperiments/{x.slug}/report.md)",
                f"[{x.series}](series/{x.series}.md)" if x.series else "",
                ", ".join(x.tags),
                status,
            ]
        )
    if only:
        if only not in slugs:
            raise ValueError(only)
        return
    for series in sorted({x.series for x in xs if x.series}):
        path = local(root, "series/" + series + ".md")
        intro = path.read_text().split(MARKER)[0] if path.exists() else f"# {series}\n\n"
        if not intro.endswith("\n"):
            intro += "\n"
        listing = "".join(
            wrap_prose(f"- {x.date} · [{x.title}](../xperiments/{x.slug}/report.md)")
            + "\n"
            for x in xs
            if x.series == series
        )
        yield path, intro + MARKER + "\n\n## Xperiments\n\n" + listing
    links = []
    for b in boards(root):
        if b.protocol not in PROTOCOLS or set(b.run_refs) - names:
            raise ValueError(b.slug)
        yield root / "leaderboards" / (b.slug + ".md"), render_board(b, results)
        links.append(wrap_prose(f"- [{b.title}](leaderboards/{b.slug}.md)"))
    yield (
        root / "README.md",
        "# Research index\n\n"
        + table(["Date", "Title", "Series", "Tags", "Status"], index)
        + "\n\n## Leaderboards\n\n"
        + "\n".join(links)
        + "\n",
    )


def build(root=ROOT, *, check=False, only=None):
    for path, content in list(products(root, only)):
        local(root, path.relative_to(root))
        if check:
            if not path.exists() or path.read_text() != content:
                raise ValueError(f"Missing or stale {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
