#!/usr/bin/env python3
"""Check local page/asset targets, homepage anchors, and legacy redirects.

``--write-inventory`` records the published URL surface of an assembled site
(every HTML path under /docs, the anchors of each page's article, and the links
into the site from files in the repository) in ``site_inventory.json``. The
inventory is taken before pages move, so that later moves can be checked
against the URLs readers already hold.
"""
import argparse
import hashlib
import json
import posixpath
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from build_site import LEGACY_ROUTES, load_moves, load_retired

INVENTORY_FILE = Path(__file__).resolve().with_name("site_inventory.json")
REDIRECT = re.compile(r'<script>var t = (".*?"), m = (\{.*?\}), h = location\.hash')
# A built page that forwards the fragments of sections which went to another page.
FORWARD = re.compile(r'<script>\(function \(\) \{ var m = (\{.*?\}); function go\(\)')


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.home_links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "data-grid-home" in attrs:
            self.home_links.append(attrs.get("href", ""))
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])


class ArticleIds(HTMLParser):
    """The ids inside a Sphinx page's article; theme chrome is not a link target."""
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.ids = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "article":
            if self.depth or "bd-article" in (attrs.get("class") or "").split():
                self.depth += 1
        # sphinx-design numbers its tab inputs by position on the page.
        if self.depth and attrs.get("id") and not attrs["id"].startswith("sd-tab-"):
            self.ids.append(attrs["id"])

    def handle_endtag(self, tag):
        if tag == "article" and self.depth:
            self.depth -= 1


SITE_URL = re.compile(r"https?://a2r-lab\.org/GRiD/([A-Za-z0-9_./%-]+\.html(?:#[A-Za-z0-9_.:%-]+)?)")
COVER_HREF = re.compile(r'href="(docs/[^"#?]+\.html(?:#[^"]+)?)"')
# Files outside the Sphinx sources that link into the published site.
INBOUND_SOURCES = ("README.md", ".github/CONTRIBUTING.md", "CLAUDE.md", "bindings/README.md", "docs/AGENT_INTEGRATION_GUIDE.md",
                   "examples", "docs/landing/index.html", "docs/examples", "grid_assets", "test")


def inbound_links(repo):
    """Links into the site from tracked files: (file, line, site-relative target)."""
    files = subprocess.run(["git", "-C", str(repo), "ls-files", "--", *INBOUND_SOURCES],
                           check=True, capture_output=True, text=True).stdout.split()
    found = []
    for name in sorted(files):
        path = repo / name
        if path.suffix not in (".md", ".py", ".ipynb", ".html", ".rst", ".txt", ".cu", ".sh"):
            continue
        pattern = COVER_HREF if name == "docs/landing/index.html" else SITE_URL
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for target in pattern.findall(line):
                found.append({"file": name, "line": number, "target": target})
    return found


def inventory(root, repo):
    """The published URL surface of an assembled site, as plain data."""
    docs = root / "docs"
    pages = {}
    for page in sorted(docs.rglob("*.html")):
        relative = page.relative_to(docs).as_posix()
        if relative.startswith("_static/"):
            continue
        parser = ArticleIds()
        parser.feed(page.read_text(encoding="utf-8"))
        pages[relative] = sorted(set(parser.ids))
    return {"pages": pages, "inbound_links": inbound_links(repo)}


def follow(root, path, fragment=None, query=None):
    """Where a browser ends up from ``path?query#fragment``: the redirect pages' own rule.

    Returns the site-relative path and fragment of the first page that is not a
    redirect, or ``None`` when a hop is missing or the chain does not end. With
    ``query`` (a string that starts with ``?``) the result has a third item, the
    query string the browser still holds: a hop keeps it only when its script
    splices ``location.search`` into the destination, and drops it otherwise.
    """
    def result():
        return (path, fragment) if query is None else (path, fragment, query)

    for _ in range(4):
        page = root / path
        if not page.is_file():
            return None
        text = page.read_text(encoding="utf-8")
        redirect = REDIRECT.search(text)
        if not redirect:
            forward = FORWARD.search(text)
            target = json.loads(forward.group(1)).get(fragment) if forward and fragment else None
            if target is None:
                return result()
            if query and "location.search" not in text[forward.start():text.index("</script>", forward.start())]:
                query = ""
            target, _, fragment = target.partition("#")
            path = posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(target)))
            continue
        target, anchors = json.loads(redirect.group(1)), json.loads(redirect.group(2))
        if query and "location.search" not in text[redirect.start():text.index("</script>", redirect.start())]:
            query = ""
        moved = fragment in anchors
        if moved:
            target = anchors[fragment]
        target, _, target_fragment = target.partition("#")
        if target_fragment or moved:
            fragment = target_fragment or None
        path = posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(target)))
    return None


def check_retired(root, retired, ids):
    """Every retired anchor is still an id of its page and leads to the section that replaced it."""
    errors = []
    for page, anchors in retired.items():
        built = root / "docs" / page
        if not built.is_file():
            errors.append(f"Retired anchor on a missing page: {page}")
            continue
        text = built.read_text(encoding="utf-8")
        for old, target in anchors.items():
            name, _, fragment = target.partition("#")
            if old not in ids(built):
                errors.append(f"Retired anchor is no longer an id of its page: {page}#{old}")
            elif name == page:
                # Same page: the old id must sit directly in front of the element with the new id.
                if not re.search(r'<span id="' + re.escape(old) + r'"></span>(?:<span id="[^"]*"></span>)*'
                                 r'<[a-z][^<>]*\bid="' + re.escape(fragment) + '"', text):
                    errors.append(f"Retired anchor is not at its section: {page}#{old} -> #{fragment}")
            elif follow(root, "docs/" + page, old) != ("docs/" + name, fragment):
                errors.append(f"Retired anchor is not forwarded: {page}#{old} -> {target}")
            elif follow(root, "docs/" + page, old, "?from=guide") != ("docs/" + name, fragment, "?from=guide"):
                errors.append(f"Retired anchor drops the query string: {page}#{old} -> {target}")
            elif fragment not in ids(root / "docs" / name):
                errors.append(f"Retired anchor has no section at {target}: {page}#{old}")
    return errors


def check_inventory(root, inventory, moves, ids, retired=None):
    """Every URL of the inventoried site still reaches a page, and every anchor a section.

    Both published forms are followed: the legacy root (``/page.html``) and
    ``/docs/page.html``. A moved page must arrive where the moves ledger says.
    """
    errors = []
    retired = retired or {}

    def arrive(start, fragment, expected=None):
        url = start + ("#" + fragment if fragment else "")
        end = follow(root, start, fragment)
        if end is None:
            errors.append(f"Published URL no longer resolves: {url}")
        elif expected and end[0] != expected:
            errors.append(f"Published URL arrives at {end[0]}, ledger says {expected}: {url}")
        elif end[1] and end[1] not in ids(root / end[0]):
            errors.append(f"Published anchor has no section at {end[0]}#{end[1]}: {url}")
        elif fragment and not end[1] and end[0] != start:
            errors.append(f"Published anchor lost its section at {end[0]}: {url}")

    for page, anchors in inventory["pages"].items():
        new, moved_anchors = moves.get(page, (page, {}))
        for start in (page, "docs/" + page):
            if start == page and (page == "index.html" or page.startswith("_")):
                # The cover owns /index.html; underscore directories are copied, not redirected.
                if not (root / page).is_file():
                    errors.append(f"Published URL no longer resolves: {page}")
                continue
            arrive(start, None, "docs/" + new.partition("#")[0])
            for anchor in anchors:
                target = moved_anchors.get(anchor, retired.get(page, {}).get(anchor, new)).partition("#")[0]
                arrive(start, anchor, "docs/" + target)
    for link in inventory.get("inbound_links", ()):
        path, _, fragment = link["target"].partition("#")
        before = len(errors)
        arrive(path, fragment or None)
        errors[before:] = [f"{link['file']}:{link['line']}: {error}" for error in errors[before:]]
    return errors


def check(root, allow_preview=False, moves=None, inventory=None, retired=None):
    moves = moves or {}
    retired = retired or {}
    if allow_preview and not (root / 'LOCAL_PREVIEW.txt').is_file():
        raise SystemExit('Preview validation requires a locally assembled preview marker')
    errors = []
    parsed = {}

    def parse(page):
        if page not in parsed:
            parser = Links()
            parser.feed(page.read_text(encoding="utf-8"))
            parsed[page] = parser
        return parsed[page]

    pages = [p for p in root.rglob("*.html")
             if not any(part.startswith("_") for part in p.relative_to(root).parts)]
    if not (root / "index.html").is_file() or not (root / "docs/index.html").is_file():
        raise SystemExit("Missing cover page or /docs/index.html")
    for page in pages:
        for link in parse(page).home_links:
            target = (page.parent / link).resolve()
            if target != root:
                errors.append(f"Project home must return to cover: {page.relative_to(root)}")
        for link in parse(page).links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = ((root / unquote(url.path.lstrip("/"))) if url.path.startswith("/")
                      else page.parent / unquote(url.path)) if url.path else page
            target = target.resolve()
            if target.is_dir():
                target /= "index.html"
            if not target.is_relative_to(root) or not target.exists():
                errors.append(f"{page.relative_to(root)}: missing local target {link}")
            elif url.fragment and target.suffix == ".html":
                if unquote(url.fragment) not in parse(target).ids:
                    errors.append(f"{page.relative_to(root)}: missing anchor: {link}")
    routes = {p.relative_to(root / "docs").as_posix(): p.relative_to(root / "docs").as_posix()
              for p in pages if p.is_relative_to(root / "docs")
              and p != root / "docs/index.html"
              and p.relative_to(root / "docs").as_posix() not in moves}
    routes.update(LEGACY_ROUTES)
    for old, new in routes.items():
        legacy = root / old
        if not legacy.is_file():
            errors.append(f"Missing legacy redirect: {old}")
            continue
        expected = (root / "docs" / new.split("#", 1)[0]).resolve()   # fragment checked above
        if not any((legacy.parent / unquote(urlsplit(link).path)).resolve() == expected
                   for link in parse(legacy).links):
            errors.append(f"Wrong legacy redirect destination: {old}")
        if "location.search + location.hash" not in legacy.read_text(encoding="utf-8"):
            errors.append(f"Legacy query/fragment preservation missing: {old}")
    for old, (new, anchors) in moves.items():
        for start in (old, "docs/" + old):
            if follow(root, start) != ("docs/" + new.partition("#")[0], new.partition("#")[2] or None):
                errors.append(f"Wrong redirect for moved page: {start}")
            for anchor, target in anchors.items():
                if follow(root, start, anchor) != ("docs/" + target.partition("#")[0],
                                                   target.partition("#")[2] or None):
                    errors.append(f"Wrong redirect for moved anchor: {start}#{anchor}")
    errors += check_retired(root, retired, lambda page: parse(page).ids)
    if inventory is not None:
        errors += check_inventory(root, inventory, moves, lambda page: parse(page).ids, retired)
    if errors:
        raise SystemExit("\n".join(errors))
    assets = root / "docs/_static/release"
    if (assets / "manifest.json").exists():
        manifest = json.loads((assets / "manifest.json").read_text())
        if not manifest.get("approved") and not allow_preview:
            raise SystemExit("Release figures are tracked but not approved (docs/plot_release_figures.py --approve)")
        for name, digest in manifest["outputs"].items():
            path = assets / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise SystemExit(f"Release figure asset hash mismatch: {name}")
    print(f"PASS: {len(pages)} pages; local links/assets and anchors, {len(routes)} redirects, "
          f"{len(moves)} moved pages, {sum(map(len, retired.values()))} retired anchors"
          + (f"; {len(inventory['pages'])} published paths and "
             f"{sum(map(len, inventory['pages'].values()))} anchors still resolve" if inventory else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--allow-preview', action='store_true',
                        help='Validate a marked local preview without approving publication')
    parser.add_argument('--write-inventory', type=Path, metavar='JSON',
                        help='Record the published paths, anchors and in-repo links of this site, then exit')
    parser.add_argument('--source-commit', default='',
                        help='Commit the inventoried site was built from (recorded in the inventory)')
    args = parser.parse_args()
    if args.write_inventory:
        data = {"source_commit": args.source_commit,
                **inventory(args.root.resolve(), Path(__file__).resolve().parents[1])}
        args.write_inventory.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Inventory: {len(data['pages'])} pages, {sum(map(len, data['pages'].values()))} anchors, "
              f"{len(data['inbound_links'])} in-repo links -> {args.write_inventory}")
        raise SystemExit(0)
    check(args.root.resolve(), args.allow_preview, moves=load_moves(), retired=load_retired(),
          inventory=json.loads(INVENTORY_FILE.read_text(encoding="utf-8")))
