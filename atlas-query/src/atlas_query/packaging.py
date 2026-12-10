"""Build the two packages handed to agents for one snapshot: the skill and the raw data files.

    <out>/skill/   SKILL.md, playbook/ (one page per entry of commands.PLAYBOOK), reference/fields.md, scripts/atlas,
                   scripts/atlas-mcp (the same commands as a local MCP server), scripts/atlas_query/, data/
    <out>/raw/     README.md, data/
    <out>/PACKAGES.json   sha256 of every file of both packages

The two data/ directories are byte-identical. The documents come from the templates in
atlas-skill/ (next to atlas-query/ in the repository), with {{placeholders}} filled from the
data manifest and from commands.py.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .build import OUTSIDE_NAME, sha256_file
from .commands import PLAYBOOK, command_table, playbook_table
from .core import SCOPE
from .datafiles import export_data

SKILL_SOURCE = Path(__file__).resolve().parents[3] / "atlas-skill"
# the skill's entry points: one command at a time (SKILL.md), and the same commands as a local MCP server (mcp.py)
SCRIPTS = ("scripts/atlas", "scripts/atlas-mcp")
PACKAGES_NAME = "PACKAGES.json"
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


class PackageError(RuntimeError):
    """The skill sources are incomplete, or the output directory already holds packages."""


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def template_values(manifest: dict) -> dict[str, str]:
    """Values for the {{placeholders}} of the skill documents, all taken from the data manifest."""
    n = lambda x: f"{x:,}"
    model = manifest.get("embedding_model") or {}
    files = manifest["files"]
    by_status = manifest.get("outside_by_status", {})
    return {
        "release": manifest["release"],
        "cutoff": manifest["cutoff"],
        "scope": SCOPE,
        "works": n(manifest["works"]),
        "citations": n(files["citations.csv"]["records"]),
        "threads": n(files["threads.json"]["records"]),
        "outside": n(files[OUTSIDE_NAME]["records"]),
        "teams": n(files["teams.jsonl"]["records"]),
        "teams_by_type": ", ".join(f"{n(v)} `{k}`" for k, v in sorted(
            manifest["teams_by_type"].items(), key=lambda kv: (-kv[1], kv[0]))) or "none",
        "resources": n(files["resources.jsonl"]["records"]),
        "resources_by_kind": ", ".join(f"{n(v)} `{k}`" for k, v in sorted(
            manifest["resources_by_kind"].items(), key=lambda kv: (-kv[1], kv[0]))) or "none",
        "works_with_code": n(manifest["works_with_code"]),
        "works_without_team": n(manifest["works_without_team"]),
        "outside_by_status": ", ".join(f"{n(v)} `{k}`" for k, v in sorted(by_status.items())) or "none",
        "citations_observed": str(manifest.get("citations_observed")),
        "citations_source": str(manifest.get("citations_source")),
        "citations_licence": _citations_licence_text(manifest.get("citations_licence")),
        "vector_dim": str(manifest["vectors"]["dim"]),
        "embedding_model": " with ".join(str(model[k]) for k in ("base", "adapter") if model.get(k)) or "unknown model",
        "text_model": _text_model_text(manifest.get("text_model")),
        "text_section": _text_section(manifest.get("text_model")),
        **_facts_values(manifest),
        "date_precision": manifest["date_precision_text"],
        "topics_table": _table(["Theme (`themes` filter value)", "Topics"],
                               [[f"{t['label']} (`{t['theme']}`)", "; ".join(t["topics"])] for t in manifest["themes"]]),
        "forms_table": _table(["Form", "Meaning"], [[f"`{f['form']}`", f["label"]] for f in manifest["forms"]]),
        "command_table": command_table(),
        "playbook_table": playbook_table(),
    }


def _citations_licence_text(licence: dict | None) -> str:
    """The licence of the citation data as the manifest states it (build with a citations file), for the documents."""
    if not licence:
        return "not stated in the data"
    return f"{licence['name']} ({licence['url']})" if licence.get("url") else str(licence["name"])


def _text_model_text(info: dict | None) -> str:
    if not info:
        return "none: the text files are not in this package, so `search` and `match_text` are not available"
    revision = f", revision {info['revision'][:12]}" if info.get("revision") else ""
    return f"{info['name']}{revision} ({info['dim']} dimensions)"


def _text_section(info: dict | None) -> str:
    """The section of the field reference about the text files; empty when the data has none."""
    if not info:
        return ""
    licence = f" ({info['licence'].upper()} licence)" if info.get("licence") else ""
    return (
        "## text_vectors.npy and the text model\n\n"
        f"`text_vectors.npy` is a float32 array of {info['rows']:,} rows and {info['dim']} columns: one vector per "
        f"work from a small general-purpose text model, {_text_model_text(info)}, computed from "
        f"{info['work_text']}, L2-normalised. Row `i` belongs to the work `vector_ids.json[i]`. This is a different "
        "space from `vectors.npy`: it is made for comparing a question with the works. A question is encoded with "
        f"the same model after the prefix \"{info['query_instruction']}\" and compared by dot product; that is "
        "what `match_text` and `search` do. `text_model.safetensors`, `text_vocab.txt` and `text_config.json` are "
        f"the model's weights, WordPiece vocabulary and configuration{licence}.\n\n")


def _facts_values(manifest: dict) -> dict[str, str]:
    """The parts of the documents about research teams and model use; empty when the data has no fact files."""
    info = manifest.get("facts")
    if not info:
        return {"facts_size": "", "facts_problems": "", "facts_section": "", "facts_absent": (
            "\nThis package has no research team and model-use files: the rows about research groups and model "
            "use, their filters and `model_quotes` do not apply here.\n")}
    n = lambda x: f"{x:,}"
    t, u, works = info["research_teams"], info["model_use"], manifest["works"]
    years = u.get("years") or ["?"]
    files = manifest["files"]
    coverage = (f"{n(u['works_with_models'])} of the {n(works)} works have a model record. The reader "
                f"({u['reader']}, {u['extracted']}) read {n(u['works_read_in_full'])} works in full and "
                f"{n(u['works_read_from_abstract_only'])} from the abstract only; which is not recorded per work")
    size = (f" {n(t['teams'])} research teams (a lead and the works the lead signs) cover {n(t['works_with_team'])} "
            f"of the works; model-use records (which models the authors use, and what for) exist for "
            f"{n(u['works_with_models'])} of the works.")
    problems = (
        "\n- **Model use and research teams cover part of the library.** " + coverage + ". A work without a model "
        "record is not a work that uses no model, and a work with no research team is not a work without a "
        "group. The model records were listed by a language model from the papers and are not checked by hand.")
    section = (
        "## research_teams.jsonl\n\n"
        f"One research team per line, {n(files['research_teams.jsonl']['records'])} lines, ordered by id. "
        f"{t['lead_rule']} This is the site's team analysis (built {t['built']}), restated per team; the site's "
        "ranking scores, member lists and editorial notes are not included.\n\n"
        "| Field | Meaning |\n|---|---|\n"
        "| `id` | Team id: the lead's author id at OpenAlex (`A...`), or `N:` and a name when there is none. |\n"
        "| `lead` | The lead's name. |\n"
        "| `lead_aliases` | Other spellings of the lead's name found on the works. |\n"
        "| `institution` | The lead's main institution: the one most often on the team's works. One spelling per "
        "institution, unlike `teams.jsonl`. |\n"
        "| `country` | Two-letter country code of the institution; `null` when not recorded. |\n"
        "| `institutions` | Every institution recorded for the lead on these works, with the number of works "
        "(`name`, `works`), the main one first. |\n"
        "| `works` | Ids of the team's works: the works of the library the lead signs, in any position. |\n"
        "| `works_as_last_author` | The works among them that the lead signs last. |\n"
        "| `works_by_year` | Number of the team's works per year of first recorded date (the `date` of "
        "`works.jsonl`). The site's team pages date a few works by another year. |\n"
        "| `directions` | The site's research directions the team's works fall in, the largest first: `direction` "
        "(its name) and `works` (the team's works in it). A few works are in no direction. |\n\n"
        f"{n(t['works_with_team'])} works belong to at least one research team and {n(t['works_without_team'])} to "
        "none. A work can belong to several (their leads are co-authors). No research team means the lead rule "
        "found none: a lead with fewer works, a new group, or a group whose head does not sign last is not here.\n\n"
        "## work_models.jsonl\n\n"
        f"One line per work that has a model record, {n(files['work_models.jsonl']['records'])} lines, ordered by "
        "id: the models the work's authors use, as a language model listed them from the paper's text. This is the "
        f"data of the site's model-use board, works first public {years[0]} to {years[-1]}, statistics through "
        f"{u['through']}.\n\n"
        "| Field | Meaning |\n|---|---|\n"
        "| `id` | Work id. |\n"
        "| `models` | One entry per model and name: `model` (id in `models.jsonl`), `name` (the model as the paper "
        "writes it, e.g. `GPT-4o-mini` under the model `gpt4o`), `roles` (what the model does in the work). |\n\n"
        "Roles: `subject` (the model is studied), `agent` (drives the agent), `judge`, `attacker`, `guard` (guard "
        "or monitor), `trained` (trained or fine-tuned), `data` (generates data), `embed` (retrieval vectors), "
        "`baseline`, `other`. A model can have several roles in one work.\n\n"
        f"Coverage: {coverage}. A work with no line here has no record: it is not known to use no model. Count "
        "shares over the works that have a line, and say so. A record means the authors use the model, as read "
        "by a language model; it is not checked by hand, and it is not a mere mention. The site's board counts "
        "only the works read in full, so its numbers can be slightly lower than counts over this file.\n\n"
        "## models.jsonl\n\n"
        f"One model per line, {n(files['models.jsonl']['records'])} lines, ordered by id: every model named in "
        "`work_models.jsonl`.\n\n"
        "| Field | Meaning |\n|---|---|\n"
        "| `id` | Model id. |\n"
        "| `label` | Display name. A generation covers its variants (`GPT-4o` includes GPT-4o-mini; `Claude 4.5` "
        "the Sonnet, Opus and Haiku of that version). |\n"
        "| `family` | Model family (`GPT`, `Claude`, `Qwen`, `Llama`, ...). For a name outside the registry it is "
        "often the name itself. |\n"
        "| `kind` | `llm`, `vlm`, `vla` (robot policy), `guard`, `embed`, `encoder`, `vision`. |\n"
        "| `open_weights` | `true` when the vendor publishes the weights, `false` when the model is served only "
        "through an API, `null` when not known. |\n"
        "| `release` | Month (`YYYY-MM`) of the first public listing or announcement; `null` when not known. |\n"
        "| `listing` | `generation`: a generation of the site's registry, with family, openness and release "
        f"month ({n(u['models_by_listing']['generation'])} models); `family_only`: a known family whose version "
        f"the paper does not state ({n(u['models_by_listing']['family_only'])}); `other`: any other name the "
        f"reader found, with partial information ({n(u['models_by_listing']['other'])}). |\n"
        "| `works` | Number of works whose record names the model. |\n\n"
        "## model_quotes.jsonl\n\n"
        f"One line per work that has a model record, same works and order as `work_models.jsonl`: for each use, "
        f"the sentence of the paper it was read from ({n(u['quotes'])} sentences). This file may be absent: a "
        "package can be shipped without it, and everything else works the same.\n\n"
        "| Field | Meaning |\n|---|---|\n"
        "| `id` | Work id. |\n"
        "| `quotes` | One entry per sentence: `model`, `name`, `roles` (as in `work_models.jsonl`; a model and name "
        "with several sentences has several entries, each with the roles that sentence supports), `quote` (the "
        "sentence the reader gave), `verbatim` (`true` when the sentence was found word for word in the text "
        "read). |\n\n"
        f"{n(u['quotes_verbatim'])} of the {n(u['quotes'])} sentences are verbatim. A sentence is a fragment noted "
        "when the record was made: to cite a paper, read it at its `url`.\n\n")
    return {"facts_size": size, "facts_problems": problems, "facts_section": section, "facts_absent": ""}


def render(text: str, values: dict[str, str]) -> str:
    def fill(m: re.Match) -> str:
        if m.group(1) not in values:
            raise PackageError(f"template uses unknown placeholder {m.group(0)}")
        return values[m.group(1)]
    return PLACEHOLDER.sub(fill, text)


def _date_precision_text(data_dir: Path) -> str:
    counts = {10: 0, 7: 0, 4: 0}
    with open(data_dir / "works.jsonl", encoding="utf-8") as f:
        for line in f:
            date = json.loads(line)["date"]
            if date and len(date) in counts:
                counts[len(date)] += 1
    return f"{counts[10]:,} works to the day, {counts[7]:,} to the month, {counts[4]:,} to the year"


def _file_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def build_packages(snapshot_dir: str | Path, out_dir: str | Path, skill_source: str | Path | None = None,
                   text_dir: str | Path | None = None, facts_dir: str | Path | None = None) -> dict:
    """Write <out_dir>/skill and <out_dir>/raw for a snapshot; returns the content of PACKAGES.json.

    text_dir: a text index of the snapshot (build_text_index); with it both data/ directories carry the
    text model and the works' text vectors, and search and match_text work in the skill package.
    facts_dir: the fact files of the snapshot (build_facts); with it both data/ directories carry the
    research teams and the model use, and the filters over them work in the skill package."""
    src = Path(skill_source) if skill_source is not None else SKILL_SOURCE
    out_dir = Path(out_dir)
    pages = [f"playbook/{p['page']}.md" for p in PLAYBOOK]
    needed = ["SKILL.md", "README.raw.md", "reference/fields.md", *SCRIPTS, *pages]
    missing = [f for f in needed if not (src / f).is_file()]
    if missing:
        raise PackageError(f"skill sources at {src} lack {missing}")
    extra = sorted(p.name for p in (src / "playbook").glob("*.md") if f"playbook/{p.name}" not in pages)
    if extra:
        raise PackageError(f"playbook pages not in the index of commands.py: {extra}")
    existing = [n for n in ("skill", "raw") if (out_dir / n).exists()]
    if existing:
        raise PackageError(f"{out_dir} already has {existing}; packages are never overwritten. "
                           "Remove them or choose another directory.")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Everything is written under a temporary name inside out_dir, then renamed into place.
    stage = Path(tempfile.mkdtemp(prefix=".staging.", dir=out_dir))
    try:
        skill, raw = stage / "skill", stage / "raw"
        manifest = export_data(snapshot_dir, skill / "data", text_dir, facts_dir)
        shutil.copytree(skill / "data", raw / "data")
        manifest = {**manifest, "date_precision_text": _date_precision_text(skill / "data")}
        values = template_values(manifest)

        fields = render((src / "reference/fields.md").read_text(encoding="utf-8"), values)
        documents = {skill / "SKILL.md": render((src / "SKILL.md").read_text(encoding="utf-8"), values),
                     skill / "reference/fields.md": fields,
                     raw / "README.md": render((src / "README.raw.md").read_text(encoding="utf-8"),
                                               {**values, "fields": fields.rstrip("\n")})}
        for page in pages:   # playbook pages are release-independent, but must not carry placeholders
            documents[skill / page] = render((src / page).read_text(encoding="utf-8"), values)
        for path, text in documents.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

        (skill / "scripts/atlas_query").mkdir(parents=True)
        for script in SCRIPTS:
            shutil.copyfile(src / script, skill / script)
            os.chmod(skill / script, 0o755)
        for module in sorted(Path(__file__).parent.glob("*.py")):   # the query core, as it is here
            shutil.copyfile(module, skill / "scripts/atlas_query" / module.name)

        listing = {"release": manifest["release"], "cutoff": manifest["cutoff"], "works": manifest["works"],
                   "text_model": manifest.get("text_model"),
                   "skill": _file_hashes(skill), "raw": _file_hashes(raw)}
        os.rename(skill, out_dir / "skill")
        os.rename(raw, out_dir / "raw")
        tmp = out_dir / f".{PACKAGES_NAME}.tmp"
        tmp.write_text(json.dumps(listing, ensure_ascii=False, indent=1) + "\n")
        os.replace(tmp, out_dir / PACKAGES_NAME)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return listing
