#!/usr/bin/env python3
"""Assemble the GRiD cover, /docs reference, and old documentation redirects.

No GPU is used. Requires a Sphinx HTML build and a fresh output directory.
"""
import argparse
import html
import json
import re
import shutil
from pathlib import Path
from urllib.parse import quote

# Pages on the old public site whose source paths changed before this redesign.
LEGACY_ROUTES = {
    "user_guide/landing_page.html": "index.html",
    "user_guide/concepts/grid_methedology.html": "contributing/codegen_architecture.html",
    "user_guide/concepts/algorithms/rnea.html": "user_guide/algorithms/dynamics.html#dynamics-inverse-dynamics",
    "faq.html": "how_do_i.html",
    "todo_list.html": "contributing/contribution_guidelines.html",
    # 2026-10-13 website consolidation (pages merged or retired off the site).
    # Destinations are final: a page that moves again is updated here, never chained.
    "sphinx_edit_guide.html": "contributing/contribution_guidelines.html#documentation",
    "user_guide/getting_started/docker_setup.html": "user_guide/getting_started/installation.html#containers",
    "user_guide/concepts/cublasdx_removal_design.html": "contributing/codegen_architecture.html",
    "user_guide/concepts/resource_tier_design_notes.html": "user_guide/cuda/resource_tier_system.html#design-rationale",
    "user_guide/concepts/resource_tier_changelog.html": "user_guide/cuda/resource_tier_system.html",
}

MOVES_FILE = Path(__file__).resolve().with_name("site_moves.json")


def load_moves(path=MOVES_FILE):
    """Read the moves ledger as ``{old.html: (new.html[#id], {old id: new.html#id})}``.

    A page that leaves ``docs/source`` keeps its URL through an entry here: the
    assembler writes a redirect at the old path under the legacy root and under
    ``/docs/``. ``anchors`` sends an old section id to the page and id that hold
    the section now; an id that is not listed is kept on the new page as is.
    """
    def html(target, default):
        name, _, fragment = target.partition("#")
        return (name or default) + ".html" + ("#" + fragment if fragment else "")

    moves = {}
    for entry in json.loads(Path(path).read_text(encoding="utf-8"))["moves"]:
        new = entry["new"].partition("#")[0]
        moves[entry["old"] + ".html"] = (html(entry["new"], new), {
            anchor: html(target, new) for anchor, target in entry.get("anchors", {}).items()})
    return moves


def load_retired(path=MOVES_FILE):
    """Read the retired anchors as ``{page.html: {old id: new.html#id}}``.

    A retired anchor is a section id that left a page which is still built. No
    redirect page stands at that path, so the assembler keeps the id on the page
    itself (see ``retire_anchors``).
    """
    retired = {}
    for entry in json.loads(Path(path).read_text(encoding="utf-8")).get("retired_anchors", ()):
        name, _, fragment = entry["new"].partition("#")
        if not fragment:
            raise ValueError(f"Retired anchor needs a destination id: {entry['page']}#{entry['anchor']}")
        retired.setdefault(entry["page"] + ".html", {})[entry["anchor"]] = (
            (name or entry["page"]) + ".html#" + fragment)
    return retired


RETIRED_SCRIPT = ('<script>(function () {{ var m = {anchors}; function go() {{ var h = location.hash.slice(1); '
                  'try {{ h = decodeURIComponent(h); }} catch (e) {{}} '
                  'if (Object.prototype.hasOwnProperty.call(m, h)) {{ var t = m[h], i = t.indexOf("#"); '
                  'location.replace(i < 0 ? t + location.search : t.slice(0, i) + location.search + t.slice(i)); }} }} '
                  'go(); window.addEventListener("hashchange", go); }})();</script>')


def retire_anchors(text, page, anchors, has_id):
    """Keep the retired ids of one built page alive in its HTML.

    An id whose section is still on the page becomes an empty span directly in
    front of the element that carries the new id, so the old fragment scrolls to
    the same place without a script. An id whose section went to another page
    becomes an empty span at the top of the article, and a script forwards that
    fragment to the new page, keeping the query string as the moved-page
    redirects do; without scripts the reader stays on the old page.
    """
    def element(anchor):
        return re.search(r'<[a-z][^<>]*\bid="' + re.escape(anchor) + r'"[^<>]*>', text)

    forwarded = {}
    for old, target in sorted(anchors.items()):
        name, _, fragment = target.partition("#")
        if element(old):
            raise ValueError(f"Retired anchor is still an id of its page: {page}#{old}")
        if not has_id(name, fragment):
            raise ValueError(f"Missing retired anchor destination: {page}#{old} -> {target}")
        if name == page:
            at = element(fragment).start()
            text = text[:at] + f'<span id="{html.escape(old, quote=True)}"></span>' + text[at:]
        else:
            up = "../" * (len(Path(page).parts) - 1)
            forwarded[old] = up + quote(target, safe="/#")
    if forwarded:
        top = re.search(r'<article\b[^<>]*\bbd-article\b[^<>]*>', text) or re.search(r'<body\b[^<>]*>', text)
        if not top:
            raise ValueError(f"No article to hold retired anchors: {page}")
        spans = "".join(f'<span id="{html.escape(old, quote=True)}"></span>' for old in forwarded)
        script = RETIRED_SCRIPT.format(anchors=json.dumps(forwarded, sort_keys=True))
        text = text[:top.end()] + spans + script + text[top.end():]
    return text


LEDGER_FILE = Path(__file__).resolve().with_name("MOVES_0_7_6.md")
KINDS = ("moved", "split", "merged", "dropped")


def ledger_markdown(path=MOVES_FILE):
    """The removals-and-moves ledger a pull request cites, written from the moves data."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    moves = sorted(data["moves"], key=lambda entry: (KINDS.index(entry["kind"]), entry["old"]))
    published = [entry for entry in moves if not entry.get("unpublished")]
    count = {kind: sum(entry["kind"] == kind for entry in published) for kind in KINDS}

    def source(target):
        name, _, fragment = target.partition("#")
        return f"`{name}.rst`" + (f" (`#{fragment}`)" if fragment else "")

    lines = [
        f"# Documentation pages moved, merged, split or dropped in {data['release']}",
        "",
        "Written by `python docs/build_site.py --write-ledger` from `docs/site_moves.json`; edit that file,",
        "not this one. `docs/test_site.py` fails when the two differ. The assembler writes a redirect for every",
        "row at the old path, under the legacy root and under `/docs/`, and `docs/check_site.py` follows every",
        "path and anchor of the site as it was published (`docs/site_inventory.json`) to an existing section.",
        "Paths are relative to `docs/source/`.",
        "",
        f"{len(published)} published pages: " + ", ".join(f"{count[kind]} {kind}" for kind in KINDS)
        + f". {len(data['created'])} pages were created to receive them. {len(moves) - len(published)} further rows"
        " are paths that were never published and redirect only for links written during the release.",
        "",
        "| Old page | What happened | Now at | Sections that went to another page | Note |",
        "|---|---|---|---|---|",
    ]
    for entry in moves:
        new = entry["new"].partition("#")[0]
        others = sorted({target.partition("#")[0] for target in entry.get("anchors", {}).values()} - {"", new})
        gone = entry["kind"] == "dropped"
        lines.append(f"| `{entry['old']}.rst` | {entry['kind']} | "
                     + ("removed; the old URL redirects to " if gone else "") + source(entry["new"]) + " | "
                     + (", ".join(f"`{other}.rst`" for other in others) or "none") + f" | {entry['note']} |")
    lines += ["", "## Pages created", "", "| Page | Content |", "|---|---|"]
    lines += [f"| `{entry['page']}.rst` | {entry['note']} |" for entry in data["created"]]
    retired = sorted(data.get("retired_anchors", ()), key=lambda entry: (entry["page"], entry["anchor"]))
    if retired:
        lines += ["", "## Section anchors retired on pages that stayed", "",
                  "The page is still built, so no redirect stands at its path. The assembler keeps each old id on",
                  "the page: in front of the section that replaced it, or, when the section went to another page,",
                  "at the top of the page with a script that forwards the fragment.", "",
                  "| Page | Old anchor | Now at |", "|---|---|---|"]
        lines += [f"| `{entry['page']}.rst` | `#{entry['anchor']}` | "
                  + source((entry["new"].partition("#")[0] or entry["page"]) + "#" + entry["new"].partition("#")[2])
                  + " |" for entry in retired]
    return "\n".join(lines) + "\n"


def redirect_page(target, anchors=None):
    escaped = html.escape(target, quote=True)
    # json.dumps leaves "</" alone; a target is a relative URL and never holds it.
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GRiD documentation has moved</title>
<script>var t = {json.dumps(target)}, m = {json.dumps(anchors or {}, sort_keys=True)}, h = location.hash.slice(1);
try {{ h = decodeURIComponent(h); }} catch (e) {{}}
var moved = Object.prototype.hasOwnProperty.call(m, h);
if (moved) t = m[h];
var i = t.indexOf("#");
if (moved && i < 0) location.replace(t + location.search);
else location.replace(i < 0 ? t + location.search + location.hash : t.slice(0, i) + location.search + t.slice(i));</script>
</head><body><p>GRiD documentation has moved. <a href="{escaped}">Continue to the documentation</a>.</p></body></html>
'''


def assemble(sphinx, landing, output, preview_assets=None, moves=None, retired=None):
    moves = moves or {}
    retired = retired or {}
    if not (sphinx / "index.html").is_file():
        raise ValueError(f"Missing Sphinx HTML build: {sphinx}")
    if output.exists():
        raise ValueError(f"Output exists; choose a fresh directory: {output}")
    if output.is_relative_to(sphinx) or sphinx.is_relative_to(output):
        raise ValueError("Sphinx source and site output must not overlap")
    if preview_assets is not None:
        preview_assets = preview_assets.resolve()
        if not (preview_assets / 'audit.json').is_file():
            raise ValueError('Preview assets require an audited export')
        if output.is_relative_to(preview_assets) or preview_assets.is_relative_to(output):
            raise ValueError('Preview assets and site output must not overlap')
    for target in LEGACY_ROUTES.values():
        # A destination may carry a #fragment (merged section); check_site
        # validates the anchor itself once the redirect page is assembled.
        if not (sphinx / target.split("#", 1)[0]).is_file():
            raise ValueError(f"Missing legacy route destination: {target}")
    for old, (new, anchors) in moves.items():
        if (sphinx / old).is_file():
            raise ValueError(f"Moved page is still built: {old}")
        for target in (new, *anchors.values()):
            if not (sphinx / target.split("#", 1)[0]).is_file():
                raise ValueError(f"Missing moved page destination: {old} -> {target}")
    for page in retired:
        if not (sphinx / page).is_file():
            raise ValueError(f"Retired anchor on a page that is not built (use the move's anchors): {page}")
    # Keep legacy assets/downloads available as well as the new /docs paths.
    shutil.copytree(sphinx, output, ignore=shutil.ignore_patterns(".doctrees"))
    shutil.copytree(sphinx, output / "docs", ignore=shutil.ignore_patterns(".doctrees"))
    redirects = {p.relative_to(sphinx).as_posix(): p.relative_to(sphinx).as_posix()
                 for p in sphinx.rglob("*.html")
                 if not any(part.startswith("_") for part in p.relative_to(sphinx).parts)
                 and p.relative_to(sphinx).as_posix() != "index.html"}
    redirects.update(LEGACY_ROUTES)
    redirects = {old: (new, {}) for old, new in redirects.items()}
    redirects.update(moves)
    for old, (new, anchors) in redirects.items():
        up = "../" * (len(Path(old).parts) - 1)
        # The legacy root always redirects into /docs. A moved page also leaves
        # a redirect at its old /docs path, which LEGACY_ROUTES alone never wrote.
        for base, prefix in ((output, up + "docs/"), (output / "docs", up)):
            if base != output and old not in moves:
                continue
            page = base / old
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(redirect_page(
                prefix + quote(new, safe="/#"),
                {anchor: prefix + quote(target, safe="/#") for anchor, target in anchors.items()}),
                encoding="utf-8")
    for page, anchors in retired.items():
        # The copy at the legacy root is a redirect by now; only /docs holds the page.
        built = output / "docs" / page
        built.write_text(retire_anchors(
            built.read_text(encoding="utf-8"), page, anchors,
            lambda name, fragment: (sphinx / name).is_file()
            and f'id="{fragment}"' in (sphinx / name).read_text(encoding="utf-8")), encoding="utf-8")
    shutil.copytree(landing, output / "landing",
                    ignore=shutil.ignore_patterns("README.md", "index.html"))
    shutil.copyfile(landing / "index.html", output / "index.html")
    if preview_assets is not None:
        for base in (output, output / 'docs'):
            shutil.copytree(preview_assets, base / '_static/release', dirs_exist_ok=True)
            # Sphinx copies image directives to _images; targets still use _static.
            for image in preview_assets.iterdir():
                copied_image = base / '_images' / image.name
                if image.suffix in ('.svg', '.png') and copied_image.is_file():
                    shutil.copyfile(image, copied_image)
            # Download directives get hashed directories too. Keep their data
            # aligned with the preview figures rather than the published set.
            for download in (base / '_downloads').glob('*/*'):
                replacement = preview_assets / download.name
                if download.is_file() and replacement.is_file():
                    shutil.copyfile(replacement, download)
        (output / 'LOCAL_PREVIEW.txt').write_text(
            'Local review only. Assets overlaid from ' + str(preview_assets) + '\n')
    (output / ".nojekyll").touch()
    print(f"Review site: {output}")


def main():
    docs = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sphinx", type=Path, default=docs / "build" / "html")
    parser.add_argument("--output", type=Path, default=docs / "build" / "site")
    parser.add_argument("--preview-assets", type=Path,
                        help="Overlay audited local figure/table exports without changing tracked assets")
    parser.add_argument("--write-ledger", action="store_true",
                        help=f"Write {LEDGER_FILE.name} from {MOVES_FILE.name} and exit")
    args = parser.parse_args()
    if args.write_ledger:
        LEDGER_FILE.write_text(ledger_markdown(), encoding="utf-8")
        print(f"Ledger: {LEDGER_FILE}")
        return
    assemble(args.sphinx.resolve(), docs / "landing", args.output.resolve(), args.preview_assets,
             moves=load_moves(), retired=load_retired())


if __name__ == "__main__":
    main()
