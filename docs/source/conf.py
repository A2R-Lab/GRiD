# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'GRiD'
copyright = '2026, A²R Lab'
author = 'Kwamena Awotwi, Zachary Pestrikov, Danelle Tuchman, Abhinav Sharma, Brian Plancher'
# The release is the package version in pyproject.toml, so the docs never lag a bump.
import re as _re
from pathlib import Path as _Path
release = _re.search(r'^version = "([^"]+)"', (_Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(), _re.M).group(1)

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
# grid_rbd (the pip package the users call) lives under bindings/; its _core
# pybind extension and the jax/torch frameworks are imported LAZILY, so the
# numpy-surface autodoc works in the docs CI without a compiled extension.
sys.path.insert(0, str(REPO_ROOT / "bindings"))
sys.path.insert(0, str(REPO_ROOT / "external"))

# Keep validation claims tied to the recorded candidate, including between releases.
_receipt = json.loads((REPO_ROOT / 'gpu-proof.json').read_text())
_device = _receipt['environment']['gpu_info']['devices'][0]
rst_epilog = f"""
.. |primary-tests| replace:: {len(_receipt['tests']):,}
.. |primary-shards| replace:: {len(_receipt['shards'])}
.. |primary-sha| replace:: {_receipt['repo']['commit_sha'][:8]}
.. |primary-gpu| replace:: {_device['name']}
.. |primary-driver| replace:: {_device['driver_version']}
.. |primary-date| replace:: {_receipt['session']['ended_at'][:10]}
"""

extensions = [
	'sphinx.ext.autodoc',
	'sphinx.ext.autosummary',
	'sphinx.ext.napoleon',
	'sphinx.ext.viewcode',
    'sphinx.ext.autosectionlabel',
    'sphinx_design',
]

# Keep section labels useful without generating duplicate labels for repeated
# low-level API headings such as "Parameters", "Returns", and "Example".
autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 2


# Configure autodoc
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'special-members': '__init__',
    'undoc-members': True,
    'exclude-members': '__weakref__'
}

# confugre autosummary
autosummary_generate = True

# Configure Napoleon for Google-style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_type_aliases = None

templates_path = ['_templates']
exclude_patterns = []

# Enable numref feature
numfig = True

# LaTeX configuration for math
latex_elements = {
    'preamble': r'''
    \usepackage{amsmath}
    \usepackage{amsfonts}
    \usepackage{amssymb}
    ''',
}


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'pydata_sphinx_theme'
html_favicon = '_static/favicon/favicon.ico'
# html_theme = 'furo'
html_theme_options = {
    'navigation_depth': 3,
    "github_url": "https://github.com/A2R-Lab/GRiD", # Link to github
    "use_edit_page_button": True, # Enables edit button
        "logo": {
        "image_light": "_static/a2r_lab.png",
        "image_dark": "_static/a2r_lab.png",
    },
    "collapse_navigation": True,
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["project-home"],
    # Add light/dark mode and documentation version switcher:
    "navbar_end": [
        "search-button",
        "theme-switcher",
        "navbar-icon-links"
    ],
    "navbar_persistent": [],
    "show_version_warning_banner": True,
}
html_static_path = ['_static']
html_css_files = ['custom.css']
html_logo = "_static/favicon/favicon.ico"
# A useful primary tree replaces the duplicate top-level header links.
html_sidebars = {"**": ["search-field.html", "docs-navigation.html"]}
html_theme_options["secondary_sidebar_items"] = ["page-toc", "edit-this-page"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_context = {
    "display_github": True,
    "github_user": "A2R-Lab",
    "github_repo": "GRiD",
    "github_version": os.environ.get("GRID_DOCS_REF", "main"),
    "conf_py_path": "/source/",
    "doc_path": "docs/source"
}


def configure_page(app, pagename, templatename, context, doctree):
    context["grid_cover_href"] = "../" * (pagename.count("/") + 1)
    if pagename == "index":
        context["theme_secondary_sidebar_items"] = []


def setup(app):
    app.connect("html-page-context", configure_page)
