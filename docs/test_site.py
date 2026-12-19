"""CPU-only regression tests for website assembly and legacy URL handling."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from build_site import (LEDGER_FILE, LEGACY_ROUTES, MOVES_FILE, assemble, ledger_markdown, load_moves,
                        load_retired)
from check_site import INVENTORY_FILE, ArticleIds, Links, check, follow, inbound_links

DOCS = Path(__file__).resolve().parent


class SiteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sphinx = self.root / "html"
        self.landing = self.root / "landing"
        self.output = self.root / "site"
        self.sphinx.mkdir()
        self.landing.mkdir()
        # A legacy route may target a merged section (path#fragment): the
        # placeholder page must carry that id so check_site's anchor check holds.
        anchors = "".join(f'<div id="{t.split("#", 1)[1]}"></div>'
                          for t in LEGACY_ROUTES.values() if "#" in t)
        for name in {*(t.split("#", 1)[0] for t in LEGACY_ROUTES.values()),
                     "index.html", "guide/topic.html"}:
            path = self.sphinx / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'<html><body id="section">Documentation{anchors}</body></html>')
        (self.sphinx / "_static").mkdir()
        (self.sphinx / "_static/logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
        (self.landing / "index.html").write_text(
            '<html><head><link href="landing/style.css" rel="stylesheet"></head>'
            '<body id="main"><a href="#main">Home</a>'
            '<a href="docs/guide/topic.html#section">Docs</a></body></html>')
        (self.landing / "style.css").write_text("body { color: black; }")

    def assemble(self):
        assemble(self.sphinx, self.landing, self.output)

    def test_assembly_and_local_links(self):
        self.assemble()
        check(self.output)
        self.assertEqual((self.output / "index.html").read_text(),
                         (self.landing / "index.html").read_text())
        self.assertTrue((self.output / "_static/logo.svg").is_file())
        self.assertTrue((self.output / "docs/_static/logo.svg").is_file())

    def test_preview_overlay_does_not_modify_source_assets(self):
        preview = self.root / 'preview'
        preview.mkdir()
        (preview / 'audit.json').write_text('{"publication_approved": false}')
        (preview / 'figure.svg').write_text('local candidate')
        (preview / 'table.csv').write_text('updated preview data')
        download = self.sphinx / '_downloads' / 'hash' / 'table.csv'
        download.parent.mkdir(parents=True)
        download.write_text('published data')
        assemble(self.sphinx, self.landing, self.output, preview)
        self.assertEqual((self.output / 'docs/_static/release/figure.svg').read_text(), 'local candidate')
        self.assertTrue((self.output / 'LOCAL_PREVIEW.txt').is_file())
        self.assertFalse((self.sphinx / '_static/release/figure.svg').exists())
        for base in (self.output, self.output / 'docs'):
            self.assertEqual((base / '_downloads/hash/table.csv').read_text(),
                             'updated preview data')
        self.assertEqual(download.read_text(), 'published data')
        check(self.output, allow_preview=True)

    def test_preview_validation_requires_local_marker(self):
        self.assemble()
        with self.assertRaisesRegex(SystemExit, 'preview marker'):
            check(self.output, allow_preview=True)

    def test_redirects_keep_prefix_query_and_fragment(self):
        self.assemble()
        text = (self.output / "guide/topic.html").read_text()
        self.assertIn('var t = "../docs/guide/topic.html"', text)
        self.assertIn("location.search + location.hash", text)
        # an anchored destination keeps its fragment and splices the query in front of it
        anchored = next(old for old, new in LEGACY_ROUTES.items() if "#" in new)
        text = (self.output / anchored).read_text()
        self.assertIn("#" + LEGACY_ROUTES[anchored].split("#", 1)[1] + '"', text)
        self.assertIn("t.slice(0, i) + location.search + t.slice(i)", text)
        old = (self.output / "user_guide/landing_page.html").read_text()
        self.assertIn("../docs/index.html", old)

    def test_refuses_existing_output_without_modification(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("user work")
        with self.assertRaisesRegex(ValueError, "Output exists"):
            self.assemble()
        self.assertEqual(sentinel.read_text(), "user work")

    def test_refuses_overlapping_output(self):
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            assemble(self.sphinx, self.landing, self.sphinx / "site")

    def test_missing_legacy_destination_rejected(self):
        (self.sphinx / "how_do_i.html").unlink()
        with self.assertRaisesRegex(ValueError, "Missing legacy route"):
            self.assemble()

    def test_missing_asset_detected(self):
        self.assemble()
        (self.output / "landing/style.css").unlink()
        with self.assertRaisesRegex(SystemExit, "missing local target"):
            check(self.output)

    def test_invalid_homepage_fragment_detected(self):
        self.assemble()
        (self.output / "index.html").write_text('<a href="docs/index.html#absent">Bad</a>')
        with self.assertRaisesRegex(SystemExit, "missing anchor"):
            check(self.output)

    def test_wrong_redirect_detected(self):
        self.assemble()
        (self.output / "guide/topic.html").write_text('<a href="../docs/index.html">Wrong</a>')
        with self.assertRaisesRegex(SystemExit, "Wrong legacy redirect"):
            check(self.output)

    def test_invalid_documentation_fragment_detected(self):
        self.assemble()
        (self.output / "docs/index.html").write_text(
            '<a href="guide/topic.html#absent">Bad documentation anchor</a>')
        with self.assertRaisesRegex(SystemExit, "missing anchor"):
            check(self.output)

    def test_project_home_cannot_link_to_docs_itself(self):
        self.assemble()
        (self.output / "docs/index.html").write_text('<a data-grid-home href="#">Project home</a>')
        with self.assertRaisesRegex(SystemExit, "Project home must return to cover"):
            check(self.output)

    def test_inventory_reads_article_anchors_only(self):
        parser = ArticleIds()
        parser.feed('<div id="chrome"><article class="bd-article"><section id="topic">'
                    '<span id="label"></span><input id="sd-tab-item-0"></section></article>'
                    '<footer id="after"></footer></div>')
        self.assertEqual(parser.ids, ["topic", "label"])

    # A page that left the Sphinx tree: "guide/old" was split between
    # "guide/topic" and "index", and its section "kept" keeps its id.
    MOVES = {"guide/old.html": ("guide/topic.html", {"went": "index.html#section",
                                                     "renamed": "guide/topic.html#section"})}
    INVENTORY = {"pages": {"guide/old.html": ["went", "renamed", "section"],
                           "guide/topic.html": ["section"], "index.html": ["section"]},
                 "inbound_links": [{"file": "README.md", "line": 1, "target": "docs/guide/old.html#went"}]}

    def test_moved_page_redirects_at_both_published_paths(self):
        assemble(self.sphinx, self.landing, self.output, moves=self.MOVES)
        check(self.output, moves=self.MOVES, inventory=self.INVENTORY)
        for start in ("guide/old.html", "docs/guide/old.html"):
            self.assertEqual(follow(self.output, start), ("docs/guide/topic.html", None))
            self.assertEqual(follow(self.output, start, "went"), ("docs/index.html", "section"))
            self.assertEqual(follow(self.output, start, "renamed"), ("docs/guide/topic.html", "section"))
            # an id the ledger does not list is carried to the new page unchanged
            self.assertEqual(follow(self.output, start, "section"), ("docs/guide/topic.html", "section"))
        text = (self.output / "docs/guide/old.html").read_text()
        self.assertIn('var t = "../guide/topic.html", m = {"renamed": "../guide/topic.html#section", "went": "../index.html#section"}', text)
        self.assertIn("location.search + location.hash", text)

    def test_legacy_route_alone_leaves_no_docs_redirect(self):
        self.assemble()
        self.assertTrue((self.output / "faq.html").is_file())
        self.assertFalse((self.output / "docs/faq.html").exists())

    def test_moved_page_still_built_rejected(self):
        with self.assertRaisesRegex(ValueError, "still built"):
            assemble(self.sphinx, self.landing, self.output,
                     moves={"guide/topic.html": ("index.html", {})})

    def test_missing_moved_destination_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing moved page destination"):
            assemble(self.sphinx, self.landing, self.output,
                     moves={"guide/old.html": ("guide/absent.html", {})})

    def test_published_path_without_redirect_detected(self):
        self.assemble()
        with self.assertRaisesRegex(SystemExit, "no longer resolves: guide/old.html"):
            check(self.output, inventory=self.INVENTORY)

    def test_published_anchor_without_section_detected(self):
        assemble(self.sphinx, self.landing, self.output, moves=self.MOVES)
        inventory = {"pages": {"guide/old.html": ["absent"]}}
        with self.assertRaisesRegex(SystemExit, "no section at docs/guide/topic.html#absent"):
            check(self.output, moves=self.MOVES, inventory=inventory)

    def test_redirect_disagreeing_with_ledger_detected(self):
        assemble(self.sphinx, self.landing, self.output, moves=self.MOVES)
        with self.assertRaisesRegex(SystemExit, "Wrong redirect for moved page: docs/guide/old.html"):
            check(self.output, moves={"guide/old.html": ("index.html", {})})

    def test_ledger_loads_document_names(self):
        ledger = self.root / "moves.json"
        ledger.write_text(json.dumps({"moves": [{
            "old": "guide/old", "new": "guide/topic#top", "kind": "split",
            "anchors": {"went": "index#section", "renamed": "#section"}}]}))
        self.assertEqual(load_moves(ledger), {"guide/old.html": (
            "guide/topic.html#top", {"went": "index.html#section", "renamed": "guide/topic.html#section"})})


    # A page that is still built: its section "old-name" was renamed "section",
    # and its section "left" went to the page "index".
    RETIRED = {"guide/topic.html": {"old-name": "guide/topic.html#section", "left": "index.html#section"}}

    def test_retired_anchor_stays_an_id_of_its_page(self):
        inventory = {"pages": {"guide/topic.html": ["section", "old-name", "left"]}}
        self.assemble()
        with self.assertRaisesRegex(SystemExit, "no section at docs/guide/topic.html#old-name"):
            check(self.output, inventory=inventory)
        shutil.rmtree(self.output)
        assemble(self.sphinx, self.landing, self.output, retired=self.RETIRED)
        check(self.output, inventory=inventory, retired=self.RETIRED)
        text = (self.output / "docs/guide/topic.html").read_text()
        # the renamed section: the old id sits directly in front of the element with the new id
        self.assertIn('<span id="old-name"></span><body id="section">', text)
        # the section that left: the id is on the page and its fragment is forwarded
        self.assertIn('<span id="left"></span><script>(function () { var m = {"left": "../index.html#section"};', text)
        for start in ("guide/topic.html", "docs/guide/topic.html"):
            self.assertEqual(follow(self.output, start, "left"), ("docs/index.html", "section"))
            self.assertEqual(follow(self.output, start, "old-name"), ("docs/guide/topic.html", "old-name"))
            self.assertEqual(follow(self.output, start, "section"), ("docs/guide/topic.html", "section"))
        # the Sphinx build itself is not modified
        self.assertNotIn("old-name", (self.sphinx / "guide/topic.html").read_text())

    def test_every_redirect_form_keeps_the_query_string(self):
        query = "?from=guide"
        moves = {"guide/old.html": ("guide/topic.html#section", {"went": "index.html#section"})}
        assemble(self.sphinx, self.landing, self.output, moves=moves, retired=self.RETIRED)
        check(self.output, moves=moves, retired=self.RETIRED)
        # a retired section on another page, from the built page and from its legacy-root redirect
        for start in ("guide/topic.html", "docs/guide/topic.html"):
            self.assertEqual(follow(self.output, start, "left", query), ("docs/index.html", "section", query))
        # a moved page and a moved section, at both published paths
        for start in ("guide/old.html", "docs/guide/old.html"):
            self.assertEqual(follow(self.output, start, None, query), ("docs/guide/topic.html", "section", query))
            self.assertEqual(follow(self.output, start, "went", query), ("docs/index.html", "section", query))
        # without a query the result keeps its two-item form
        self.assertEqual(follow(self.output, "docs/guide/topic.html", "left"), ("docs/index.html", "section"))
        page = self.output / "docs/guide/topic.html"
        text = page.read_text()
        self.assertIn('var t = m[h], i = t.indexOf("#"); '
                      "location.replace(i < 0 ? t + location.search : t.slice(0, i) + location.search + t.slice(i));",
                      text)
        # the script as it was: the fragment is still forwarded and the query is lost
        page.write_text(text.replace(
            '{ var t = m[h], i = t.indexOf("#"); location.replace(i < 0 ? t + location.search : '
            "t.slice(0, i) + location.search + t.slice(i)); }", "location.replace(m[h]);"))
        self.assertEqual(follow(self.output, "docs/guide/topic.html", "left", query), ("docs/index.html", "section", ""))
        with self.assertRaisesRegex(SystemExit, "drops the query string: guide/topic.html#left"):
            check(self.output, moves=moves, retired=self.RETIRED)

    def test_retired_anchor_dropped_from_the_page_detected(self):
        assemble(self.sphinx, self.landing, self.output, retired=self.RETIRED)
        page = self.output / "docs/guide/topic.html"
        text = page.read_text()
        page.write_text(text.replace('<span id="old-name"></span>', ""))
        with self.assertRaisesRegex(SystemExit, "no longer an id of its page: guide/topic.html#old-name"):
            check(self.output, retired=self.RETIRED)
        page.write_text(text.replace('<span id="old-name"></span>', "") + '<span id="old-name"></span>')
        with self.assertRaisesRegex(SystemExit, "not at its section: guide/topic.html#old-name"):
            check(self.output, retired=self.RETIRED)
        page.write_text(text.replace('"../index.html#section"', '"../index.html#absent"'))
        with self.assertRaisesRegex(SystemExit, "not forwarded: guide/topic.html#left"):
            check(self.output, retired=self.RETIRED)

    def test_bad_retired_anchor_rejected(self):
        for retired, message in (
                ({"guide/old.html": {"gone": "index.html#section"}}, "page that is not built"),
                ({"guide/topic.html": {"gone": "index.html#absent"}}, "Missing retired anchor destination"),
                ({"guide/topic.html": {"gone": "guide/absent.html#section"}}, "Missing retired anchor destination"),
                ({"guide/topic.html": {"section": "index.html#section"}}, "still an id of its page")):
            with self.assertRaisesRegex(ValueError, message):
                assemble(self.sphinx, self.landing, self.output, retired=retired)
            shutil.rmtree(self.output, ignore_errors=True)

    def test_retired_anchors_load_document_names(self):
        ledger = self.root / "moves.json"
        ledger.write_text(json.dumps({"moves": [], "retired_anchors": [
            {"page": "guide/topic", "anchor": "old-name", "new": "#section"},
            {"page": "guide/topic", "anchor": "left", "new": "index#section"}]}))
        self.assertEqual(load_retired(ledger), self.RETIRED)
        ledger.write_text(json.dumps({"moves": [], "retired_anchors": [
            {"page": "guide/topic", "anchor": "left", "new": "index"}]}))
        with self.assertRaisesRegex(ValueError, "needs a destination id"):
            load_retired(ledger)


class PublishedSiteTests(unittest.TestCase):
    """The real site, built and assembled as the Pages workflow does (no GPU)."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        subprocess.run([sys.executable, "-m", "sphinx", "-b", "html", "-W", "-q",
                        str(DOCS / "source"), str(root / "html")], check=True)
        cls.site = root / "site"
        cls.moves = load_moves(MOVES_FILE)
        cls.inventory = json.loads(INVENTORY_FILE.read_text())
        cls.retired = load_retired(MOVES_FILE)
        assemble(root / "html", DOCS / "landing", cls.site, moves=cls.moves, retired=cls.retired)

    def test_every_published_path_and_anchor_resolves_in_both_forms(self):
        self.assertGreater(len(self.inventory["pages"]), 50)
        self.assertGreater(sum(map(len, self.inventory["pages"].values())), 700)
        check(self.site, moves=self.moves, inventory=self.inventory, retired=self.retired)

    def test_python_task_links_reach_documented_operations(self):
        # Without nitpicky mode, Sphinx can render a missing Python target
        # as plain text. Link checking alone would never see the lost shortcut.
        import re

        page = Path("api_reference/grid_rbd")
        source = (DOCS / "source" / page.with_suffix(".rst")).read_text()
        index = source.split(".. _python-task-index:", 1)[1].split("Model inspection", 1)[0]
        targets = set(re.findall(r":py:(?:func|meth|attr):`~([^`]+)`", index))
        self.assertIn("grid_rbd.RobotHandle.plant_step_hessian", targets)
        rendered = Links()
        rendered.feed((self.site / "docs" / page.with_suffix(".html")).read_text())
        for target in targets:
            self.assertIn(target, rendered.ids)
            self.assertIn("#" + target, rendered.links)

    def test_retired_anchors_are_published_ids_of_pages_still_built(self):
        self.assertTrue(self.retired)
        for page, anchors in self.retired.items():
            self.assertFalse(set(anchors) - set(self.inventory["pages"][page]), page)
        # a section that left a page which stayed: both published forms reach its new home
        old = "user_guide/getting_started/migrating_to_0_7_6.html"
        for start in (old, "docs/" + old):
            self.assertEqual(self.arrives(start, "world-fixed-loads"), "docs/user_guide/python/mjx_convention.html")
        # the source pages carry no hand-written anchor spans
        for path in (DOCS / "source").rglob("*.rst"):
            self.assertNotIn('<span id="', path.read_text(), path.name)

    def test_ledger_is_written_from_the_redirect_data(self):
        self.assertEqual(LEDGER_FILE.read_text(), ledger_markdown(MOVES_FILE),
                         "run: python docs/build_site.py --write-ledger")

    def test_ledger_covers_every_page_that_left_and_every_page_created(self):
        data = json.loads(MOVES_FILE.read_text())
        source = DOCS / "source"
        published = {page[:-len(".html")] for page in self.inventory["pages"]
                     if not page.startswith("_") and page not in ("genindex.html", "search.html", "py-modindex.html")}
        built = {path.relative_to(source).with_suffix("").as_posix() for path in source.rglob("*.rst")}
        # An "unpublished" entry is a path that only this release's candidate tree used.
        unpublished = {entry["old"] for entry in data["moves"] if entry.get("unpublished")}
        self.assertEqual({entry["old"] for entry in data["moves"]} - unpublished, published - built)
        self.assertFalse(unpublished & (published | built))
        created = {entry["page"] for entry in data["created"]}
        arrived = {entry["new"].partition("#")[0] for entry in data["moves"]}
        self.assertEqual(created | arrived - published, built - published)
        self.assertFalse(created & published)
        self.assertEqual(set(self.moves), {entry["old"] + ".html" for entry in data["moves"]})
        for entry in data["moves"]:
            self.assertIn(entry["kind"], ("moved", "split", "merged", "dropped"))
            self.assertTrue(entry["note"])

    def arrives(self, start, fragment):
        end = follow(self.site, start, fragment)
        self.assertIsNotNone(end, f"{start}#{fragment}")
        path, anchor = end
        self.assertTrue(path.startswith("docs/"), path)
        self.assertIn(f'id="{anchor}"', (self.site / path).read_text())
        return path

    def test_links_from_the_repository_reach_their_sections(self):
        links = inbound_links(DOCS.parent)
        self.assertGreater(len(links), 30)
        for link in links:
            path, _, fragment = link["target"].partition("#")
            with self.subTest(f"{link['file']}:{link['line']}"):
                end = follow(self.site, path, fragment or None)
                self.assertIsNotNone(end, link["target"])
                if end[1]:
                    self.assertIn(f'id="{end[1]}"', (self.site / end[0]).read_text(), link["target"])

    def test_entrances_lead_to_first_result(self):
        first = "docs/user_guide/getting_started/first_result.html"
        self.assertTrue((self.site / first).is_file())
        self.assertIn(f'<a class="button primary" href="{first}">', (self.site / "index.html").read_text())
        self.assertIn("https://a2r-lab.org/GRiD/" + first, (DOCS.parent / "README.md").read_text())
        self.assertIn('href="user_guide/getting_started/first_result.html"',
                      (self.site / "docs/index.html").read_text())

    def test_deep_measurement_link(self):
        for start in ("release_measurements.html", "docs/release_measurements.html"):
            path = self.arrives(start, "figure-1-where-the-time-goes")
            self.assertIn("Figure 1", (self.site / path).read_text())

    def test_old_go2_quickstart_anchor(self):
        old = "user_guide/getting_started/fast_robot_setup.html"
        for start in (old, "docs/" + old):
            path = self.arrives(start, "go2-first-run")
            self.assertIn("go2_self_clearance.py", (self.site / path).read_text())


if __name__ == "__main__":
    unittest.main()
