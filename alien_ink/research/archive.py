from datetime import date
from pathlib import Path
from runpy import run_path

from .leaderboard import Leaderboard
from .xperiment import Xperiment, identifier

ROOT = Path(__file__).resolve().parents[2] / "research"


def local(root, name):
    path = Path(root) / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or path.resolve() != Path(root).resolve() / name
    ):
        raise ValueError(f"Unsafe path {name}")
    return path


def folder(root, slug):
    return local(root, f"xperiments/{identifier(slug)}")


def deck(root):
    return local(root.parent, "alien_ink/xdeck")


def recipe_folder(root, slug):
    return folder(deck(root), slug)


def definition(path, kind, key, slug):
    obj = run_path(str(path)).get(key)
    if not isinstance(obj, kind) or obj.slug != slug:
        raise ValueError(f"Expected {key} matching {slug} in {path}")
    return obj


def load_xperiment(slug, root=ROOT):
    return definition(
        local(recipe_folder(root, slug), "xperiment.py"), Xperiment, "XPERIMENT", slug
    )


def available_xperiments(root=ROOT, *, tag=None, series=None):
    base = local(deck(root), "xperiments")
    return tuple(
        x
        for p in sorted(base.glob("*"))
        if p.is_dir() and p.name != "__pycache__"
        for x in [load_xperiment(p.name, root)]
        if (not tag or tag in x.tags) and (not series or series == x.series)
    )


def boards(root=ROOT):
    return [
        definition(local(deck(root), f"leaderboards/{p.name}"), Leaderboard, "LEADERBOARD", p.stem)
        for p in sorted(local(deck(root), "leaderboards").glob("*.py"))
    ]


def new(name, root=ROOT):
    today = date.today()
    slug = f"{today:%Y%m%d}-{identifier(name)}"
    path = folder(root, slug)
    recipe = recipe_folder(root, slug)
    if path.exists() or recipe.exists():
        raise FileExistsError(slug)
    recipe.mkdir(parents=True)
    path.mkdir(parents=True)
    (recipe / "xperiment.py").write_text(f'''from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="{slug}",
    title="{name.replace("-", " ").capitalize()}",
    date="{today}",
    description="",
    hypothesis="",
    method="",
    success_criteria="",
    runner="",
)
''')
    headings = (
        "Findings",
        "Interpretation",
        "Unexpected observations",
        "Limitations",
        "Conclusions",
        "Next experiments",
    )
    (path / "analysis.md").write_text("# Analysis\n" + "".join(f"\n## {h}\n" for h in headings))
    return slug
