"""Extended TinyStories recipes. Training imports stay inside composition."""

from dataclasses import dataclass
from importlib import import_module
from runpy import run_path

from .archive import ROOT, local, recipe_folder
from .xperiment import identifier


@dataclass(frozen=True, kw_only=True)
class Case:
    name: str
    family: str
    n_layer: int
    n_loops: int
    loop_edge_layers: int = 0
    default: bool = True
    title: str = ""
    run_prefix: str = ""
    log_prefix: str = ""
    epochs: int = 5
    gradient_accumulation_steps: int | None = None
    verify_checkpoints: bool = False

    def __post_init__(self):
        identifier(self.name)
        identifier(self.family)
        if self.epochs < 1 or (
            self.gradient_accumulation_steps is not None and self.gradient_accumulation_steps < 1
        ):
            raise ValueError(f"Invalid training schedule for {self.name}")
        for prefix in (self.run_prefix, self.log_prefix):
            if prefix:
                identifier(prefix)
        if (
            self.n_layer < 1
            or self.n_loops < 1
            or not 0 <= 2 * self.loop_edge_layers < self.n_layer
        ):
            raise ValueError(f"Invalid depth for {self.name}")
        if self.family not in ("gpt-neo", "looped-gpt-neo", "looped-llama") or (
            self.family == "gpt-neo" and (self.n_loops != 1 or self.loop_edge_layers)
        ):
            raise ValueError(f"Invalid architecture for {self.name}")

    @property
    def stem(self):
        return self.run_prefix or f"tinystories-{self.family}-{self.name}-extended-mist"

    @property
    def log_stem(self):
        return self.log_prefix or self.stem


def load_cases(x, root=ROOT):
    if x.executor != "tinystories" or len(x.manifests) != 1 or not x.manifests[0].isidentifier():
        raise ValueError(f"Expected one TinyStories base manifest for {x.slug}")
    cases = run_path(str(local(recipe_folder(root, x.slug), "cases.py"))).get("CASES")
    if (
        not isinstance(cases, tuple)
        or not all(isinstance(c, Case) for c in cases)
        or not any(c.default for c in cases)
    ):
        raise ValueError(f"Expected CASES tuple with a default for {x.slug}")
    for attr in ("name", "stem", "log_stem"):
        if len({getattr(c, attr) for c in cases}) != len(cases):
            raise ValueError(f"Duplicate case {attr} in {x.slug}")
    return {c.name: c for c in cases}


def compose(x, case, stamp, samples=1_900_000, wandb=True):
    base = import_module(f"alien_ink.zdeck.{x.manifests[0]}").MANIFEST
    name = f"pre-{case.stem}-{stamp}"
    title = case.title or f"{case.family} {case.name}"
    run = (
        base.variant(run_name=name, title=f"TinyStories {title} ({case.epochs} epochs)")
        .with_model(
            family=case.family,
            n_layer=case.n_layer,
            n_loops=case.n_loops,
            loop_edge_layers=case.loop_edge_layers,
        )
        .with_data(mode="subset", max_train_samples=samples)
        .with_schedule(num_train_epochs=float(case.epochs))
        .with_trainer_knobs(eval_perplexity=True)
        .with_wandb(name=name, enabled=wandb)
    )
    if case.gradient_accumulation_steps is not None:
        run = run.with_hardware(gradient_accumulation_steps=case.gradient_accumulation_steps)
    run.validate()
    return run
