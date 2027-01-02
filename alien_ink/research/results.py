"""Normalize retained evidence without importing the training stack."""

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from .archive import ROOT, available_xperiments, folder, load_xperiment, local

LIMIT = 1 << 20
FILES = {"run_config.json", "run_summary.json", "validation.csv", "gpu.csv", "samples.txt"}
SECRET = re.compile(
    r"(?i)(?:password|passwd|secret|api[_-]?key|authorization|credential|(?:access|auth|hf|bearer|wandb)[_-]?token|--token\b|bearer\s+|(?:^|_)env(?:ironment)?_|private_key|\benv(?:iron(?:ment)?)?\b|\btoken\b\s*[=:]|hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{16,}|://[^/ ]+@)"
)


@dataclass(frozen=True)
class Result:
    slug: str
    run_name: str
    case: str
    status: str
    metrics: dict
    evaluation: dict
    provenance: dict
    artifacts: dict
    sources: dict
    schema_version: int = 1


def safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"Unsafe name {name}")
    return name


def screen(value):
    if (
        isinstance(value, str)
        and SECRET.search(value)
        or isinstance(value, dict)
        and any(
            k.lower()
            in {
                "token",
                "key",
                "cookie",
                "env_vars",
                "environment_variables",
                "environ",
                "env",
                "environment",
            }
            for k in value
        )
    ):
        raise ValueError("Sensitive evidence refused")
    if isinstance(value, dict):
        for k, v in value.items():
            screen(k)
            screen(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            screen(v)
    return value


def encode(value):
    return (json.dumps(screen(value), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git_state(root):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()

    try:
        return dict(revision=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        return dict(revision=None, dirty=None)


def evaluation(config, sha):
    data = config.get("data", {})
    return {
        **{
            k: data.get(k)
            for k in (
                "eval_source",
                "mode",
                "max_eval_samples",
                "seed",
                "stream_shuffle_buffer",
                "block_size",
                "respect_document_boundaries",
                "completion_eval_path",
            )
        },
        "tokenizer": config.get("arch", {}).get("tokenizer_name"),
        "tokenizer_sha256": sha,
        "metric": "exp(eval_loss)" if config.get("trainer", {}).get("eval_perplexity") else None,
    }


def curve(data):
    rows = list(csv.DictReader(data.decode().splitlines()))
    if not rows:
        raise ValueError("Empty validation")
    previous = -1
    elapsed = 0.0
    for row in rows:
        for key in row:
            if key == "reloaded_eval_loss" and row[key] == "":
                continue
            if key not in {
                "step",
                "epoch",
                "estimated_tokens",
                "eval_loss",
                "eval_perplexity",
                "elapsed_sec",
                "reloaded_eval_loss",
            } or not math.isfinite(float(row[key])):
                raise ValueError("Invalid validation CSV")
        if "elapsed_sec" in row:
            current = float(row["elapsed_sec"])
            if current < elapsed:
                raise ValueError("Decreasing validation elapsed time")
            elapsed = current
        step = int(row["step"])
        if step < previous:
            raise ValueError("Unordered validation steps")
        previous = step
    return rows


def telemetry(data, start, runtime, timezone, tokens):
    zone = ZoneInfo(timezone)
    lines = []
    watts = []
    memory = []
    for line in data.decode().splitlines():
        stamp, mem, power, util, temp = line.split(",")
        when = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone).timestamp()
        if start <= when <= start + runtime:
            lines.append(line)
            if power.strip() not in ("N/A", "[N/A]"):
                watts.append(float(power))
            if mem.strip() not in ("N/A", "[N/A]"):
                memory.append(float(mem))
    if not lines:
        raise ValueError("GPU trace outside training interval")
    metrics = {}
    if memory:
        metrics["gpu_peak_memory_mib"] = max(memory)
    if watts:
        metrics.update(gpu_mean_power_w=mean(watts), gpu_energy_kwh=mean(watts) * runtime / 3600000)
    if metrics.get("gpu_energy_kwh") and tokens:
        metrics["gpu_kwh_per_billion_tokens"] = metrics["gpu_energy_kwh"] * 1e9 / tokens
    return ("\n".join(lines) + "\n").encode(), metrics


def summary_metrics(config, summary):
    metrics = {
        k: summary[k]
        for k in ("tokens_trained", "tokens_per_sec", "train_runtime_sec", "train_loss")
        if summary.get(k) is not None
    }
    peak = summary.get("trainer_metrics", {}).get("peak_cuda_reserved_mib")
    if peak is not None:
        if not math.isfinite(peak) or peak < 0:
            raise ValueError("Invalid CUDA memory peak")
        metrics["peak_cuda_reserved_mib"] = peak
    params = summary.get("model", {}).get(
        "trainable_params", config.get("model_size", {}).get("trainable_params")
    )
    if params is not None:
        metrics["trainable_params"] = params
    sources = dict.fromkeys(metrics, "run_summary.json")
    if "trainable_params" not in summary.get("model", {}) and params is not None:
        sources["trainable_params"] = "run_config.json"
    return metrics, sources


def validation_metrics(data, status, summary):
    rows = curve(data)
    last = rows[-1]
    if status == "completed" and int(last["step"]) != summary.get("global_step", int(last["step"])):
        raise ValueError("Final step mismatch")
    best = min(rows, key=lambda r: float(r["eval_loss"]))
    metrics = dict(
        final_eval_loss=float(last["eval_loss"]),
        final_perplexity=float(last["eval_perplexity"]),
        best_perplexity=min(float(r["eval_perplexity"]) for r in rows),
    )
    if "reloaded_eval_loss" in last:
        for label, row in (("final", last), ("best", best)):
            loss = row["reloaded_eval_loss"]
            if not loss or not math.isclose(
                float(loss), float(row["eval_loss"]), abs_tol=1e-5, rel_tol=0
            ):
                raise ValueError(f"Failed {label} checkpoint verification at step {row['step']}")
            metrics[f"{label}_checkpoint_step"] = int(row["step"])
            metrics[f"{label}_reloaded_loss"] = float(loss)
    return metrics


def provenance_fields(config):
    return dict(
        software=config.get("software"),
        created_at_unix=config.get("created_at_unix"),
        dataset_revision=config.get("data", {}).get("source", {}).get("revision"),
        hardware=config.get("hardware", {}).get("label"),
        **{k: config.get("accelerator", {}).get(k) for k in ("gpu_name", "precision", "gpu_count")},
    )


def capture_run(
    slug,
    case,
    run_dir,
    validation=None,
    gpu=None,
    *,
    root=ROOT,
    status=None,
    runner_args=None,
    timezone="America/Chicago",
    samples=None,
    git=None,
):
    load_xperiment(slug, root)
    repo = Path(root).resolve().parent

    def source(path):
        path = Path(path)
        if (
            not path.resolve().is_relative_to(repo)
            or ".." in path.parts
            or path.absolute() != path.resolve()
        ):
            raise ValueError(f"Unsafe source {path}")
        return path

    run_dir = source(run_dir)
    files = {}
    artifacts = {}

    def retain(name, path, data):
        if name != "samples.txt" and not name.endswith(".json") and Path(path).suffix != ".csv":
            raise ValueError("Expected CSV evidence")
        screen(data.decode())
        artifacts[name] = dict(
            path=os.path.relpath(path, repo),
            sha256=digest(data),
            size=len(data),
            retained=len(data) <= LIMIT,
        )
        if len(data) <= LIMIT:
            files[name] = data

    def read(name):
        path = source(run_dir / name)
        obj = screen(json.loads(path.read_text()))
        if "trainer" in obj:
            obj["trainer"].pop("output_dir", None)
        retain(name, path, encode(obj))
        return obj

    config = read("run_config.json")
    summary = read("run_summary.json") if (run_dir / "run_summary.json").exists() else {}
    name = safe_name(config.get("run_name", run_dir.name))
    if summary.get("run_name", name) != name:
        raise ValueError("Conflicting run names")
    status = status or summary.get("status")
    if (
        status not in ("completed", "interrupted", "failed")
        or status != summary.get("status", status)
        or (status == "completed" and not summary)
    ):
        raise ValueError("Invalid or missing run status")
    metrics, sources = summary_metrics(config, summary)
    if validation:
        data = source(validation).read_bytes()
        values = validation_metrics(data, status, summary)
        metrics.update(values)
        sources.update(dict.fromkeys(values, "validation.csv"))
        retain("validation.csv", validation, data.replace(b"\r\n", b"\n"))
    start = config.get("created_at_unix")
    runtime = metrics.get("train_runtime_sec")
    if gpu:
        if start is None or not runtime:
            raise ValueError("Missing training interval")
        trace, values = telemetry(
            source(gpu).read_bytes(), start, runtime, timezone, metrics.get("tokens_trained")
        )
        retain("gpu.csv", gpu, trace)
        metrics.update(values)
        sources.update(
            dict.fromkeys(
                values, "gpu.csv (whole GPU, mean sampled watts over estimated training interval)"
            )
        )
    if samples:
        if Path(samples).suffix != ".txt":
            raise ValueError("Expected selected text samples")
        retain("samples.txt", samples, source(samples).read_bytes())
    tokenizer = config.get("arch", {}).get("tokenizer_name")
    tok = (
        local(repo, tokenizer + "/tokenizer.json")
        if tokenizer and not Path(tokenizer).is_absolute()
        else None
    )
    sha = digest(tok.read_bytes()) if tok and tok.is_file() else None
    provenance = dict(
        git=git,
        runner_args=runner_args,
        **provenance_fields(config),
        estimated_end_unix=start + runtime if start and runtime else None,
        gpu_timezone=timezone if gpu else None,
        tokenizer_digest_source="local tokenizer.json at capture" if sha else None,
    )
    result = Result(
        slug,
        name,
        safe_name(case),
        status,
        metrics,
        evaluation(config, sha),
        provenance,
        artifacts,
        sources,
    )
    files["result.json"] = encode(vars(result))
    if len(files["result.json"]) > LIMIT:
        raise ValueError("Excessive metadata")
    parent = folder(root, slug)
    target = local(parent, "runs/" + name)
    if target.exists():
        if {p.name: local(target, p.name).read_bytes() for p in target.iterdir()} != files:
            raise ValueError(f"Conflicting capture {name}")
        return result
    if any(r.run_name == name for r in load_results(root=root)):
        raise ValueError(f"Duplicate run {name}")
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        for key, data in files.items():
            (Path(tmp) / key).write_bytes(data)
        Path(tmp).rename(target)
    if sum(p.stat().st_size for p in parent.rglob("*") if p.is_file()) > 5 * LIMIT:
        warnings.warn(f"{slug} exceeds 5 MiB")
    return result


def load_results(slug=None, root=ROOT):
    results = []
    seen = set()
    for x in [load_xperiment(slug, root)] if slug else available_xperiments(root):
        for p in sorted(local(folder(root, x.slug), "runs").glob("*")):
            path = local(folder(root, x.slug), "runs/" + safe_name(p.name))
            if local(path, "result.json").stat().st_size > LIMIT:
                raise ValueError("Excessive metadata")
            r = Result(**screen(json.loads(local(path, "result.json").read_text())))
            if (
                r.schema_version != 1
                or r.slug != x.slug
                or r.run_name != p.name
                or p.name in seen
                or r.status not in ("completed", "interrupted", "failed")
            ):
                raise ValueError(f"Invalid or duplicate run {p}")
            seen.add(p.name)
            safe_name(r.case)
            if "run_config.json" not in r.artifacts or (
                r.status == "completed" and "run_summary.json" not in r.artifacts
            ):
                raise ValueError("Missing evidence")
            expected = {"result.json"}
            for key, a in r.artifacts.items():
                if Path(a["path"]).is_absolute() or ".." in Path(a["path"]).parts:
                    raise ValueError("Unsafe artifact path")
                if a["retained"] != (0 <= a["size"] <= LIMIT) or not re.fullmatch(
                    "[0-9a-f]{64}", a["sha256"]
                ):
                    raise ValueError("Invalid artifact metadata")
                if key not in FILES:
                    raise ValueError(key)
                if a["retained"]:
                    expected.add(key)
                    data = local(path, key).read_bytes()
                    if len(data) > LIMIT or len(data) != a["size"] or digest(data) != a["sha256"]:
                        raise ValueError(f"Invalid artifact {path / key}")
            if expected != {f.name for f in path.iterdir()}:
                raise ValueError(f"Unexpected artifacts {path}")
            verify_evidence(r, path, expected)
            results.append(r)
    return tuple(results)


def verify_evidence(r, path, expected):
    def verify(fields, recorded):
        if any(recorded.get(k) != v for k, v in fields.items()):
            raise ValueError(f"Inconsistent evidence {path}")

    if "run_config.json" not in expected:
        return
    config = screen(json.loads((path / "run_config.json").read_text()))
    if evaluation(config, r.evaluation["tokenizer_sha256"]) != r.evaluation:
        raise ValueError("Evaluation identity mismatch")
    verify(provenance_fields(config), r.provenance)
    summary = (
        screen(json.loads((path / "run_summary.json").read_text()))
        if "run_summary.json" in expected
        else {}
    )
    if (
        any(doc.get("run_name", r.run_name) != r.run_name for doc in (config, summary))
        or summary.get("status", r.status) != r.status
    ):
        raise ValueError("Run identity mismatch")
    measured = summary_metrics(config, summary)[0]
    if "validation.csv" in expected:
        measured.update(
            validation_metrics((path / "validation.csv").read_bytes(), r.status, summary)
        )
    if "gpu.csv" in expected:
        _, gpu = telemetry(
            (path / "gpu.csv").read_bytes(),
            config["created_at_unix"],
            r.metrics["train_runtime_sec"],
            r.provenance["gpu_timezone"],
            r.metrics.get("tokens_trained"),
        )
        measured.update(gpu)
    verify(measured, r.metrics)
    if all(a["retained"] for a in r.artifacts.values()) and measured != r.metrics:
        raise ValueError(f"Unverified metrics {path}")
