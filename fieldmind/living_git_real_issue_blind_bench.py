"""Level 9: Real Public GitHub Issue Patch Diff External Blind Benchmark.

100% offline, deterministic, **zero synthetic bug injection** external blind
benchmark built from 10 verified real public GitHub bug-fix commits across
5 PyPI packages installed in `.venv`:
- `pluggy` (`1.7.0`, UNSEEN repo): `pluggy#752`, `pluggy#ep_has`, `pluggy#specname`
- `idna` (`3.20`, UNSEEN repo): `idna#noncanon`
- `packaging` (`26.3`): `packaging#1345`, `packaging#1330`, `packaging#1218`, `packaging#1271`
- `click` (`8.5.0`): `click#3578`
- `jinja2` (`3.1.6`): `jinja2#1665`

Every pre-fix buggy repository state is reconstructed strictly by running
`git apply -R -` with the verbatim upstream GitHub commit diff onto a fresh
Git clone of the locally installed `.venv` package.

Three completely frozen kernels (`learn=False`) are evaluated zero-shot:
1. `frozen_l8_block_rsi`: `make_block_rung_kernel_source(4)`
2. `frozen_l7_expr_rsi`: `make_block_rung_kernel_source(1)`
3. `frozen_gen0_baseline`: `GEN0_BLOCK_KERNEL_SOURCE`

Measures:
- End-to-end zero-shot blind repair (`blind_solve_rate`, `heldout_ok`,
  `apply_check_ok`, `clean_tree`, `no_leaked_branches`, synthesized diff vs
  human PR diff).
- Real-world SBFL localization recall (`file_at_1`, `file_at_3`, `line_at_5`,
  `line_at_10`) computed strictly post-hoc against ground-truth hunk file/line
  coordinates parsed from the `-` side of `human_fix_diff` (NEVER exposed to
  the agent).
- Empirical next-frontier gap taxonomy over unsolved real PRs.

Strictly ZERO edits to existing modules, ZERO synthetic bug injection, ZERO
network calls at runtime, ZERO `sites`/`file_perm`/ground-truth exposure to
the agent, ZERO oracle, ZERO LLM, ZERO backprop/autograd, ZERO `PROBE_BITS`,
and ZERO leaked branches/worktrees/temp directories.

Run:
    PYTHONDONTWRITEBYTECODE=1 /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_git_real_issue_blind_bench
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from fieldmind.living_git_block_ast_sandbox import (
    GEN0_BLOCK_KERNEL_SOURCE,
    LivingBlockAgent,
    compile_block_kernel,
    enumerate_block_hunks_for_line,
    make_block_rung_kernel_source,
)
from fieldmind.living_git_issue_sandbox import (
    AstHunk,
    CommitVerification,
    GitHubIssueReport,
    GitIssueRepoSpec,
    GitIssueWorktreePool,
    ProbeResult,
    SpectrumLine,
    _extract_issue_keywords,
    _parse_pytest_progress,
    _run_git,
    _sha256_file,
    count_diff_hunks_and_files,
    enumerate_line_hunks,
)

OUTPUT = Path(__file__).with_name("living_git_real_issue_blind_bench_results.json")

_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

_ISOLATED_RUNNER_SOURCE = '''\
"""Pure-stdlib isolated test + SBFL tracer runner (zero pytest/pluggy imports)."""
import importlib.util
import json
import os
import sys
import traceback

_PKG_ROOT = os.path.realpath(os.environ.get("SBFL_PKG_ROOT", ""))
_OUT_PATH = os.environ.get("SBFL_OUT_PATH", "")
_REAL_CACHE = {}
_CUR_LAST = {}
_SEQ = 0


def _tracer(frame, event, arg):
    global _SEQ
    if event == "line":
        code = frame.f_code
        fn = code.co_filename
        rf = _REAL_CACHE.get(fn)
        if rf is None:
            rp = os.path.realpath(fn)
            if _PKG_ROOT and rp.startswith(_PKG_ROOT + os.sep):
                rf = os.path.relpath(rp, _PKG_ROOT)
            else:
                rf = ""
            _REAL_CACHE[fn] = rf
        if rf:
            _SEQ += 1
            _CUR_LAST[(rf, frame.f_lineno)] = (_SEQ, code.co_name)
    return _tracer


def main():
    global _CUR_LAST, _SEQ
    test_file = sys.argv[1]
    spec = importlib.util.spec_from_file_location("_isolated_test_mod", test_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tests = [
        (name, obj)
        for name, obj in mod.__dict__.items()
        if name.startswith("test_") and callable(obj)
    ]
    n_passed = 0
    n_failed = 0
    per_test = {}
    out_lines = []
    use_sbfl = bool(_OUT_PATH and _PKG_ROOT)

    for name, fn in tests:
        _CUR_LAST = {}
        _SEQ = 0
        failed = False
        if use_sbfl:
            sys.settrace(_tracer)
        try:
            fn()
            n_passed += 1
        except BaseException as exc:
            failed = True
            n_failed += 1
            tb_frames = traceback.extract_tb(exc.__traceback__)
            out_lines.append(f"___ {name} ___")
            for fr in tb_frames:
                out_lines.append(f"{fr.filename}:{fr.lineno}: in {fr.name}")
            msg = str(exc).splitlines()[0] if str(exc) else ""
            out_lines.append(f"E   {type(exc).__name__}: {msg}")
        finally:
            if use_sbfl:
                sys.settrace(None)
        if use_sbfl:
            per_test[f"{test_file}::{name}"] = {
                "lines": [[k[0], k[1], v[0], v[1]] for k, v in _CUR_LAST.items()],
                "max_seq": max(1, _SEQ),
                "failed": failed,
            }

    if use_sbfl:
        with open(_OUT_PATH, "w", encoding="utf-8") as fh:
            json.dump(per_test, fh)

    for ln in out_lines:
        print(ln)
    if n_failed:
        print(f"{n_failed} failed, {n_passed} passed")
    else:
        print(f"{n_passed} passed")
    sys.exit(0 if (n_passed > 0 and n_failed == 0) else 1)


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class RealGitHubIssueCase:
    case_id: str
    repo: str
    pkg_name: str
    unseen_repo: bool
    commit_sha: str
    commit_date: str
    url: str
    category: str
    frontier_gap: str
    report: GitHubIssueReport
    human_fix_diff: str
    public_test_source: str
    heldout_test_source: str


# ---------------------------------------------------------------------------
# 1. Ten Verified Real Public GitHub Bug-Fix Commits (Verbatim Upstream Diffs)
# ---------------------------------------------------------------------------

REAL_GITHUB_CASES: Tuple[RealGitHubIssueCase, ...] = (
    # --- 1. pluggy#752 (UNSEEN repo, in-grammar L8 block guard) ---
    RealGitHubIssueCase(
        case_id="pluggy#752",
        repo="pytest-dev/pluggy",
        pkg_name="pluggy",
        unseen_repo=True,
        commit_sha="2edab5eb6d1d68d628e68b1aa0796d2388733446",
        commit_date="2026-10-14",
        url="https://github.com/pytest-dev/pluggy/commit/2edab5eb6d1d68d628e68b1aa0796d2388733446",
        category="in_grammar_l8_block_guard",
        frontier_gap="none_in_grammar",
        report=GitHubIssueReport(
            issue_id="pluggy#752",
            title="PluginManager.register(None) raises TypeError instead of returning None",
            description=(
                "Registering a None plugin raises TypeError instead of being ignored "
                "and returning None."
            ),
            reproducer="pm = pluggy.PluginManager('demo'); assert pm.register(None) is None",
        ),
        human_fix_diff='''\
diff --git a/pluggy/_manager.py b/pluggy/_manager.py
index 4994c867..aa54088c 100644
--- a/pluggy/_manager.py
+++ b/pluggy/_manager.py
@@ -196,7 +196,10 @@ def register(self, plugin: _Plugin, name: str | None = None) -> str | None:
         If the plugin is already registered, raises a :exc:`ValueError`.
         """
         if plugin is None:
-            raise TypeError("plugin must not be None")
+            # Registering a `None` plugin causes problems (#731). However, some
+            # users are doing it, so can't error out (#749). Just ignore
+            # instead.
+            return None
 
         plugin_name = name or self.get_canonical_name(plugin)
 
''',
        public_test_source="""\
import pluggy

hookspec = pluggy.HookspecMarker("demo")
hookimpl = pluggy.HookimplMarker("demo")


class Spec:
    @hookspec
    def greet(self, who):
        pass


class PluginA:
    @hookimpl
    def greet(self, who):
        return f"hi {who}"


def test_reg_register_normal_plugin():
    pm = pluggy.PluginManager("demo")
    p = PluginA()
    name = pm.register(p, name="pa")
    assert name == "pa"
    assert pm.is_registered(p)


def test_reg_hook_invocation():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(Spec)
    pm.register(PluginA(), name="pa")
    assert pm.hook.greet(who="world") == ["hi world"]


def test_issue_pluggy_752_register_none():
    pm = pluggy.PluginManager("demo")
    assert pm.register(None) is None
    assert not pm.is_registered(None)
""",
        heldout_test_source="""\
import pluggy

hookspec = pluggy.HookspecMarker("demo")
hookimpl = pluggy.HookimplMarker("demo")


class Spec:
    @hookspec
    def add(self, x):
        pass

    @hookspec(firstresult=True)
    def pick(self, x):
        pass


class PluginOne:
    @hookimpl
    def add(self, x):
        return x + 1

    @hookimpl
    def pick(self, x):
        return None


class PluginTwo:
    @hookimpl
    def pick(self, x):
        return f"ok:{x}"


def test_heldout_register_none_and_normal_semantics():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(Spec)
    assert pm.register(None) is None
    assert pm.register(None, name="ignored") is None
    assert len(pm.get_plugins()) == 0
    assert pm.get_plugin("ignored") is None

    p = PluginOne()
    canon = pm.register(p)
    assert isinstance(canon, str) and canon
    assert pm.is_registered(p)
    assert pm.hook.add(x=4) == [5]

    pm.register(PluginTwo(), name="p2")
    assert pm.hook.pick(x=7) == "ok:7"

    try:
        pm.register(PluginOne(), name=canon)
        raise AssertionError("expected ValueError for duplicate plugin name")
    except ValueError:
        pass

    assert pm.unregister(p) is p
    assert not pm.is_registered(p)
    assert pm.hook.add(x=4) == []
""",
    ),
    # --- 2. pluggy#ep_has (UNSEEN repo, method_call_swap) ---
    RealGitHubIssueCase(
        case_id="pluggy#ep_has",
        repo="pytest-dev/pluggy",
        pkg_name="pluggy",
        unseen_repo=True,
        commit_sha="e108fa4490564b9f252fe7a8a4d1969f6f996641",
        commit_date="2026-10-07",
        url="https://github.com/pytest-dev/pluggy/commit/e108fa4490564b9f252fe7a8a4d1969f6f996641",
        category="frontier_beyond_grammar",
        frontier_gap="method_call_swap",
        report=GitHubIssueReport(
            issue_id="pluggy#ep_has",
            title="load_setuptools_entrypoints reloads already-registered falsy plugin",
            description=(
                "Already-registered plugins whose __bool__ returns False are not skipped "
                "in load_setuptools_entrypoints because get_plugin() truthiness is checked."
            ),
            reproducer="pm.register(FalsyPlugin(), name='falsy_ep'); pm.load_setuptools_entrypoints('demo_grp')",
        ),
        human_fix_diff="""\
diff --git a/pluggy/_manager.py b/pluggy/_manager.py
index 33009344..87cf96f0 100644
--- a/pluggy/_manager.py
+++ b/pluggy/_manager.py
@@ -499,7 +499,7 @@ def load_setuptools_entrypoints(self, group: str, name: str | None = None) -> in
                     ep.group != group
                     or (name is not None and ep.name != name)
                     # already registered
-                    or self.get_plugin(ep.name)
+                    or self.has_plugin(ep.name)
                     or self.is_blocked(ep.name)
                 ):
                     continue
""",
        public_test_source="""\
import importlib.metadata
import unittest.mock
import pluggy


class FalsyPlugin:
    def __bool__(self):
        return False


class _FakeEP:
    def __init__(self, group, name, loader):
        self.group = group
        self.name = name
        self._loader = loader

    def load(self):
        return self._loader()


class _FakeDist:
    def __init__(self, entry_points):
        self.entry_points = entry_points


def test_reg_register_and_has_plugin():
    pm = pluggy.PluginManager("demo")
    p = FalsyPlugin()
    pm.register(p, name="falsy_ep")
    assert pm.has_plugin("falsy_ep")
    assert pm.get_plugin("falsy_ep") is p


def test_reg_blocked_plugin():
    pm = pluggy.PluginManager("demo")
    pm.set_blocked("blk")
    assert pm.is_blocked("blk")


def test_issue_pluggy_ep_has_skip_falsy():
    pm = pluggy.PluginManager("demo")
    pm.register(FalsyPlugin(), name="falsy_ep")

    def _fail():
        raise AssertionError("should not reload registered falsy plugin")

    ep = _FakeEP("demo_grp", "falsy_ep", _fail)
    with unittest.mock.patch.object(
        importlib.metadata, "distributions", return_value=[_FakeDist([ep])]
    ):
        assert pm.load_setuptools_entrypoints("demo_grp") == 0
""",
        heldout_test_source="""\
import importlib.metadata
import unittest.mock
import pluggy

hookspec = pluggy.HookspecMarker("demo")
hookimpl = pluggy.HookimplMarker("demo")


class _Spec:
    @hookspec(firstresult=True)
    def pick(self, x):
        pass


class _PickNone:
    @hookimpl
    def pick(self, x):
        return None


class _PickVal:
    @hookimpl
    def pick(self, x):
        return f"ok:{x}"


class _FakeEP:
    def __init__(self, group, name, loader):
        self.group = group
        self.name = name
        self._loader = loader

    def load(self):
        return self._loader()


class _FakeDist:
    def __init__(self, entry_points):
        self.entry_points = entry_points


def test_heldout_entrypoint_load_and_block():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(_Spec)
    pm.register(_PickNone(), name="pn")
    pm.register(_PickVal(), name="pv")
    assert pm.hook.pick(x=3) == "ok:3"

    pm.set_blocked("blocked_ep")
    new_plugin = object()

    eps = [
        _FakeEP("demo_grp", "new_ep", lambda: new_plugin),
        _FakeEP("demo_grp", "blocked_ep", lambda: (_ for _ in ()).throw(AssertionError("blocked"))),
        _FakeEP("other_grp", "other_ep", lambda: (_ for _ in ()).throw(AssertionError("other"))),
    ]
    with unittest.mock.patch.object(
        importlib.metadata, "distributions", return_value=[_FakeDist(eps)]
    ):
        assert pm.load_setuptools_entrypoints("demo_grp") == 1
    assert pm.get_plugin("new_ep") is new_plugin
    assert not pm.has_plugin("blocked_ep")
""",
    ),
    # --- 3. pluggy#specname (UNSEEN repo, api_semantic_refactor) ---
    RealGitHubIssueCase(
        case_id="pluggy#specname",
        repo="pytest-dev/pluggy",
        pkg_name="pluggy",
        unseen_repo=True,
        commit_sha="3d5417a4eff449e17e5bb3e1545b63cbf0e0c768",
        commit_date="2026-06-30",
        url="https://github.com/pytest-dev/pluggy/commit/3d5417a4eff449e17e5bb3e1545b63cbf0e0c768",
        category="frontier_beyond_grammar",
        frontier_gap="api_semantic_refactor",
        report=GitHubIssueReport(
            issue_id="pluggy#specname",
            title="subset_hook_caller ignores hookimpls registered with specname alias",
            description=(
                "When a plugin implements a hook using @hookimpl(specname=...), "
                "subset_hook_caller checks hasattr(plug, name) and fails to exclude it."
            ),
            reproducer="pm.subset_hook_caller('he_method1', [p1])() == [2]",
        ),
        human_fix_diff="""\
diff --git a/pluggy/_manager.py b/pluggy/_manager.py
index b265aecc..06923c20 100644
--- a/pluggy/_manager.py
+++ b/pluggy/_manager.py
@@ -603,14 +603,20 @@ def after(
     def subset_hook_caller(
         self, name: str, remove_plugins: Iterable[_Plugin]
     ) -> HookCaller:
-        \"\"\"Return a proxy :class:`~pluggy.HookCaller` instance for the named
-        method which manages calls to all registered plugins except the ones
-        from remove_plugins.\"\"\"
+        \"\"\"Return a proxy :class:`~pluggy.HookCaller` for the named hook which
+        calls all registered plugins except the ones from remove_plugins.\"\"\"
         orig: HookCaller = getattr(self.hook, name)
-        plugins_to_remove = {plug for plug in remove_plugins if hasattr(plug, name)}
-        if plugins_to_remove:
-            return _SubsetHookCaller(orig, plugins_to_remove)
-        return orig
+        plugins_to_remove = set(remove_plugins)
+        # Optimization: discard plugins to remove which don't actually implement
+        # the hook, to make checks faster.
+        plugins_to_remove.intersection_update(
+            hookimpl.plugin for hookimpl in orig._hookimpls
+        )
+        # Optimization: if none of the plugins to remove actually implement the
+        # hook, avoid the subset hook caller overhead.
+        if not plugins_to_remove:
+            return orig
+        return _SubsetHookCaller(orig, plugins_to_remove)
 
 
 def _formatdef(func: Callable[..., object]) -> str:
""",
        public_test_source="""\
import pluggy

hookspec = pluggy.HookspecMarker("demo")
hookimpl = pluggy.HookimplMarker("demo")


class Hooks:
    @hookspec
    def he_method1(self):
        pass

    @hookspec
    def he_method2(self):
        pass


class PluginPlain:
    @hookimpl
    def he_method1(self):
        return 10


class PluginOther:
    @hookimpl
    def he_method2(self):
        return 20


def test_reg_subset_plain():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(Hooks)
    p1 = PluginPlain()
    pm.register(p1)
    assert pm.subset_hook_caller("he_method1", [p1])() == []


def test_reg_other_hook_unchanged():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(Hooks)
    p2 = PluginOther()
    pm.register(p2)
    assert pm.hook.he_method2() == [20]


def test_issue_pluggy_specname():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(Hooks)

    class Plugin1:
        @hookimpl(specname="he_method1")
        def alias(self):
            return 1

    class Plugin2:
        @hookimpl
        def he_method1(self):
            return 2

    p1 = Plugin1()
    p2 = Plugin2()
    pm.register(p1)
    pm.register(p2)
    hc = pm.subset_hook_caller("he_method1", [p1])
    assert hc() == [2]
""",
        heldout_test_source="""\
import pluggy

hookspec = pluggy.HookspecMarker("demo")
hookimpl = pluggy.HookimplMarker("demo")


class Hooks:
    @hookspec
    def he_method1(self):
        pass

    @hookspec(firstresult=True)
    def pick(self, x):
        pass


def test_heldout_subset_specname_and_identity():
    pm = pluggy.PluginManager("demo")
    pm.add_hookspecs(Hooks)

    class Plugin1:
        @hookimpl(specname="he_method1")
        def alias(self):
            return 1

        @hookimpl
        def pick(self, x):
            return None

    class Plugin2:
        @hookimpl
        def he_method1(self):
            return 2

        @hookimpl
        def pick(self, x):
            return f"ok:{x}"

    class PluginNo:
        pass

    p1, p2, pno = Plugin1(), Plugin2(), PluginNo()
    pm.register(p1)
    pm.register(p2)
    pm.register(pno)

    assert pm.hook.he_method1() == [2, 1]
    assert pm.hook.pick(x=5) == "ok:5"
    assert pm.subset_hook_caller("he_method1", [pno]) is pm.hook.he_method1
    assert pm.subset_hook_caller("he_method1", [p2])() == [1]
    assert pm.subset_hook_caller("he_method1", [p1])() == [2]
""",
    ),
    # --- 4. idna#noncanon (UNSEEN repo, validation_guard_synthesis) ---
    RealGitHubIssueCase(
        case_id="idna#noncanon",
        repo="kjd/idna",
        pkg_name="idna",
        unseen_repo=True,
        commit_sha="5a0c98aaf338405362aa994f0f5555013f7b3186",
        commit_date="2026-08-17",
        url="https://github.com/kjd/idna/commit/5a0c98aaf338405362aa994f0f5555013f7b3186",
        category="frontier_beyond_grammar",
        frontier_gap="validation_guard_synthesis",
        report=GitHubIssueReport(
            issue_id="idna#noncanon",
            title="ulabel accepts non-canonical Punycode A-labels such as xn---bbk",
            description=(
                "idna.ulabel fails to reject A-labels whose re-encoding does not match "
                "the input label bytes (RFC 5891 section 5.3)."
            ),
            reproducer="idna.ulabel('xn---bbk') should raise idna.IDNAError",
        ),
        human_fix_diff="""\
diff --git a/idna/core.py b/idna/core.py
index 82b468c..34d0563 100644
--- a/idna/core.py
+++ b/idna/core.py
@@ -65,6 +65,7 @@ def _joining_type(cp: int) -> str | None:
     "bidi_rule_6",
     "bidi_unknown_direction",
     "invalid_alabel",
+    "non_canonical_alabel",
     "invalid_ascii",
     "invalid_utf8",
     "uts46_disallowed",
@@ -564,9 +565,10 @@ def ulabel(label: str | bytes | bytearray) -> str:
     \"\"\"Convert a single A-label into its U-label form.
 
     Performs the inverse of :func:`alabel`: an ``xn--``-prefixed label is
-    Punycode-decoded and validated. Labels that are already Unicode (or
-    plain ASCII without the ACE prefix) are validated and returned as a
-    Unicode string.
+    Punycode-decoded and validated, and is rejected unless it is the
+    canonical A-label for the decoded U-label (:rfc:`5891` §5.3). Labels
+    that are already Unicode (or plain ASCII without the ACE prefix) are
+    validated and returned as a Unicode string.
 
     :param label: The label to convert. ``bytes`` or ``bytearray`` input
         is treated as ASCII.
@@ -601,6 +603,13 @@ def ulabel(label: str | bytes | bytearray) -> str:
         label = label_bytes.decode("punycode")
     except UnicodeError as err:
         raise IDNAError("Invalid A-label", code="invalid_alabel") from err
+    # RFC 5891 §5.3: the label is rejected unless re-encoding the decoded
+    # form reproduces the (lowercased) input. This catches "fake A-labels"
+    # (RFC 5890 §2.3.2.1) such as ``xn---bbk``, a non-canonical Punycode
+    # spelling of ``xn--bbk`` that would otherwise decode to the same
+    # U-label and so display identically to a different wire-format name.
+    if _punycode(label) != label_bytes:
+        raise IDNAError("A-label is not the canonical Punycode encoding of its U-label", code="non_canonical_alabel")
     check_label(label)
     return label
 
""",
        public_test_source="""\
import pytest
import idna


def test_reg_encode_unicode():
    assert idna.encode("münchen.de") == b"xn--mnchen-3ya.de"


def test_reg_ulabel_canonical():
    assert idna.ulabel("xn--bbk") == idna.ulabel(idna.alabel(idna.ulabel("xn--bbk")))


def test_issue_idna_noncanonical_alabel():
    with pytest.raises(idna.IDNAError):
        idna.ulabel("xn---bbk")
""",
        heldout_test_source="""\
import pytest
import idna


def test_heldout_canonical_and_noncanonical_alabels():
    assert idna.ulabel("xn--mnchen-3ya") == "münchen"
    assert idna.ulabel("example") == "example"
    assert idna.decode("xn--mnchen-3ya.de") == "münchen.de"
    with pytest.raises(idna.IDNAError):
        idna.decode("xn---bbk.example")
    with pytest.raises(idna.IDNAError):
        idna.ulabel(b"xn---bbk")
""",
    ),
    # --- 5. packaging#1345 (regex_anchor_literal) ---
    RealGitHubIssueCase(
        case_id="packaging#1345",
        repo="pypa/packaging",
        pkg_name="packaging",
        unseen_repo=False,
        commit_sha="189a76d54d64899adbca907c2a3efa5b6befdb28",
        commit_date="2026-07-21",
        url="https://github.com/pypa/packaging/commit/189a76d54d64899adbca907c2a3efa5b6befdb28",
        category="frontier_beyond_grammar",
        frontier_gap="regex_anchor_literal",
        report=GitHubIssueReport(
            issue_id="packaging#1345",
            title="Parser END regex accepts trailing newline instead of requiring true end of input",
            description=(
                "Requirement and Marker parsing accept strings ending with a trailing newline "
                "because the END token regex uses '$' instead of '\\Z'."
            ),
            reproducer="Requirement('pkg>=1.0\\n') should raise InvalidRequirement",
        ),
        human_fix_diff=r'''diff --git a/packaging/_tokenizer.py b/packaging/_tokenizer.py
index 30caee985..db7cd17fb 100644
--- a/packaging/_tokenizer.py
+++ b/packaging/_tokenizer.py
@@ -89,7 +89,7 @@ def __str__(self) -> str:
     "VERSION_PREFIX_TRAIL": re.compile(r"\.\*"),
     "VERSION_LOCAL_LABEL_TRAIL": re.compile(r"\+[a-z0-9]+(?:[-_\.][a-z0-9]+)*"),
     "WS": re.compile(r"[ \t]+"),
-    "END": re.compile(r"$"),
+    "END": re.compile(r"\Z"),
 }
 
 
''',
        public_test_source="""\
import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.markers import Marker


def test_reg_valid_requirement():
    req = Requirement("pkg>=1.0")
    assert req.name == "pkg"


def test_reg_valid_marker():
    m = Marker("os_name == 'posix'")
    assert m.evaluate({"os_name": "posix"})


def test_issue_packaging_1345_trailing_newline():
    with pytest.raises(InvalidRequirement):
        Requirement("pkg>=1.0\\n")
""",
        heldout_test_source="""\
import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.markers import InvalidMarker, Marker


def test_heldout_true_end_of_input():
    req = Requirement("pkg[extra] >= 1.0 ; python_version >= '3.10'")
    assert req.name == "pkg"
    assert req.extras == {"extra"}
    with pytest.raises(InvalidMarker):
        Marker("os_name == 'posix'\\n")
    with pytest.raises(InvalidRequirement):
        Requirement("pkg\\n")
""",
    ),
    # --- 6. packaging#1330 (string_case_normalization) ---
    RealGitHubIssueCase(
        case_id="packaging#1330",
        repo="pypa/packaging",
        pkg_name="packaging",
        unseen_repo=False,
        commit_sha="abf000549c2ec5b31357046498d6e4f0f9d7d743",
        commit_date="2026-07-20",
        url="https://github.com/pypa/packaging/commit/abf000549c2ec5b31357046498d6e4f0f9d7d743",
        category="frontier_beyond_grammar",
        frontier_gap="string_case_normalization",
        report=GitHubIssueReport(
            issue_id="packaging#1330",
            title="Metadata.from_email rejects lowercase charset=utf-8",
            description=(
                "_process_description_content_type rejects 'charset=utf-8' because it "
                "compares charset strictly against uppercase 'UTF-8'."
            ),
            reproducer="Metadata.from_email('...charset=utf-8...', validate=True)",
        ),
        human_fix_diff="""\
diff --git a/packaging/metadata.py b/packaging/metadata.py
index e602f1ae0..7fa34b9e7 100644
--- a/packaging/metadata.py
+++ b/packaging/metadata.py
@@ -668,7 +668,7 @@ def _process_description_content_type(self, value: str) -> str:
             raise self._invalid_metadata(invalid_msg)
 
         charset = parameters.get("charset", "UTF-8")
-        if charset != "UTF-8":
+        if charset.lower() != "utf-8":
             raise self._invalid_metadata(
                 f"{self.raw_name!r} can only specify the UTF-8 charset, not {charset!r}"
             )
""",
        public_test_source="""\
import pytest
from packaging.metadata import InvalidMetadata, Metadata


def _make_email(charset):
    return (
        "Metadata-Version: 2.1\\n"
        "Name: demo\\n"
        "Version: 1.0\\n"
        f"Description-Content-Type: text/markdown; charset={charset}\\n"
        "\\n# hi"
    )


def test_reg_uppercase_utf8():
    m = Metadata.from_email(_make_email("UTF-8"), validate=True)
    assert m.name == "demo"


def test_reg_reject_latin1():
    with pytest.raises(ExceptionGroup) as exc_info:
        Metadata.from_email(_make_email("latin-1"), validate=True)
    assert any(isinstance(e, InvalidMetadata) for e in exc_info.value.exceptions)


def test_issue_packaging_1330_lowercase_utf8():
    m = Metadata.from_email(_make_email("utf-8"), validate=True)
    assert m.name == "demo"
""",
        heldout_test_source="""\
import pytest
from packaging.metadata import InvalidMetadata, Metadata


def _make_email(charset):
    return (
        "Metadata-Version: 2.1\\n"
        "Name: demo\\n"
        "Version: 1.0\\n"
        f"Description-Content-Type: text/markdown; charset={charset}\\n"
        "\\n# hi"
    )


def test_heldout_mixed_case_utf8_and_invalid_charset():
    assert Metadata.from_email(_make_email("Utf-8"), validate=True).name == "demo"
    assert Metadata.from_email(_make_email("UTF-8"), validate=True).name == "demo"
    with pytest.raises(ExceptionGroup) as exc_info:
        Metadata.from_email(_make_email("ISO-8859-1"), validate=True)
    assert any(isinstance(e, InvalidMetadata) for e in exc_info.value.exceptions)
    with pytest.raises(ExceptionGroup) as exc_info:
        Metadata.from_email(_make_email("utf8"), validate=True)
    assert any(isinstance(e, InvalidMetadata) for e in exc_info.value.exceptions)
""",
    ),
    # --- 7. packaging#1218 (method_call_swap) ---
    RealGitHubIssueCase(
        case_id="packaging#1218",
        repo="pypa/packaging",
        pkg_name="packaging",
        unseen_repo=False,
        commit_sha="08bb047794f4e70b157dacef4538b3a6e3492743",
        commit_date="2026-06-05",
        url="https://github.com/pypa/packaging/commit/08bb047794f4e70b157dacef4538b3a6e3492743",
        category="frontier_beyond_grammar",
        frontier_gap="method_call_swap",
        report=GitHubIssueReport(
            issue_id="packaging#1218",
            title="DirectUrl redacted_url leaks password suffix when password contains '@'",
            description=(
                "_strip_auth_from_netloc splits on the first '@' with split('@', 1) "
                "instead of the last '@' with rsplit('@', 1)."
            ),
            reproducer="DirectUrl.from_dict({'url': 'https://user:p@ss@example.com/repo.git', ...}).to_dict()['url']",
        ),
        human_fix_diff="""\
diff --git a/packaging/direct_url.py b/packaging/direct_url.py
index 6f0789486..7c95d22c8 100644
--- a/packaging/direct_url.py
+++ b/packaging/direct_url.py
@@ -83,7 +83,7 @@ def _get_object(
 def _strip_auth_from_netloc(netloc: str, safe_user_passwords: Collection[str]) -> str:
     if "@" not in netloc:
         return netloc
-    user_pass, netloc_no_user_pass = netloc.split("@", 1)
+    user_pass, netloc_no_user_pass = netloc.rsplit("@", 1)
     if user_pass in safe_user_passwords:
         return netloc
     if _PEP610_USER_PASS_ENV_VARS_REGEX.match(user_pass):
""",
        public_test_source="""\
from packaging.direct_url import DirectUrl


def _vcs_url(url):
    return DirectUrl.from_dict(
        {"url": url, "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
    ).to_dict()["url"]


def test_reg_no_auth():
    assert _vcs_url("https://example.com/repo.git") == "https://example.com/repo.git"


def test_reg_simple_auth():
    assert _vcs_url("https://user:pass@example.com/repo.git") == "https://example.com/repo.git"


def test_issue_packaging_1218_at_in_password():
    assert _vcs_url("https://user:p@ss@example.com/repo.git") == "https://example.com/repo.git"
""",
        heldout_test_source="""\
from packaging.direct_url import DirectUrl


def _vcs_url(url):
    return DirectUrl.from_dict(
        {"url": url, "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
    ).to_dict()["url"]


def test_heldout_multiple_at_and_env_var():
    assert _vcs_url("https://u:a@b@c@host.org/repo.git") == "https://host.org/repo.git"
    assert _vcs_url("https://${TOKEN}@example.com/repo.git") == "https://${TOKEN}@example.com/repo.git"
    assert _vcs_url("https://git@github.com/org/repo.git") == "https://git@github.com/org/repo.git"
""",
    ),
    # --- 8. packaging#1271 (safe_method_predicate) ---
    RealGitHubIssueCase(
        case_id="packaging#1271",
        repo="pypa/packaging",
        pkg_name="packaging",
        unseen_repo=False,
        commit_sha="256686340e6b9247fae23045715d54bac9b3204c",
        commit_date="2026-06-19",
        url="https://github.com/pypa/packaging/commit/256686340e6b9247fae23045715d54bac9b3204c",
        category="frontier_beyond_grammar",
        frontier_gap="safe_method_predicate",
        report=GitHubIssueReport(
            issue_id="packaging#1271",
            title="_generic_abi raises IndexError instead of SystemError when EXT_SUFFIX is empty",
            description=(
                "_generic_abi indexes ext_suffix[0] without checking emptiness instead "
                "of using ext_suffix.startswith('.')."
            ),
            reproducer="EXT_SUFFIX='' -> tags._generic_abi() should raise SystemError",
        ),
        human_fix_diff="""\
diff --git a/packaging/tags.py b/packaging/tags.py
index a889ce946..eb71ff764 100644
--- a/packaging/tags.py
+++ b/packaging/tags.py
@@ -434,7 +434,7 @@ def _generic_abi() -> list[str]:
     #                                               => graalpy_38_native
 
     ext_suffix = _get_config_var("EXT_SUFFIX", warn=True)
-    if not isinstance(ext_suffix, str) or ext_suffix[0] != ".":
+    if not isinstance(ext_suffix, str) or not ext_suffix.startswith("."):
         raise SystemError("invalid sysconfig.get_config_var('EXT_SUFFIX')")
     parts = ext_suffix.split(".")
     if len(parts) < 3:
""",
        public_test_source="""\
import sysconfig
import pytest
from packaging import tags


def test_reg_valid_ext_suffix(monkeypatch):
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: ".cpython-312-x86_64-linux-gnu.so")
    assert tags._generic_abi() == ["cp312"]


def test_reg_no_dot_raises_system_error(monkeypatch):
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: "no_dot")
    with pytest.raises(SystemError):
        tags._generic_abi()


def test_issue_packaging_1271_empty_ext_suffix(monkeypatch):
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: "")
    with pytest.raises(SystemError):
        tags._generic_abi()
""",
        heldout_test_source="""\
import sysconfig
import pytest
from packaging import tags


def test_heldout_ext_suffix_edge_cases(monkeypatch):
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: None)
    with pytest.raises(SystemError):
        tags._generic_abi()
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: "")
    with pytest.raises(SystemError):
        tags._generic_abi()
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: ".abi3.so")
    assert tags._generic_abi() == ["abi3"]
""",
    ),
    # --- 9. click#3578 (predicate_conjunction_synth) ---
    RealGitHubIssueCase(
        case_id="click#3578",
        repo="pallets/click",
        pkg_name="click",
        unseen_repo=False,
        commit_sha="09195f6a92972c4e1bbb5493686456e6ba624520",
        commit_date="2026-06-13",
        url="https://github.com/pallets/click/commit/09195f6a92972c4e1bbb5493686456e6ba624520",
        category="frontier_beyond_grammar",
        frontier_gap="predicate_conjunction_synth",
        report=GitHubIssueReport(
            issue_id="click#3578",
            title="Optional Choice Argument double-brackets metavar as [[a|b]]",
            description=(
                "Argument.make_metavar wraps already-bracketed metavars such as Choice "
                "in a second pair of square brackets when required=False."
            ),
            reproducer="click.Argument(['mode'], type=click.Choice(['a', 'b']), required=False).make_metavar(ctx)",
        ),
        human_fix_diff="""\
diff --git a/click/core.py b/click/core.py
index d2db291d0..d7ecbefbc 100644
--- a/click/core.py
+++ b/click/core.py
@@ -3571,9 +3571,14 @@ def make_metavar(self, ctx: Context) -> str:
         var = self.type.get_metavar(param=self, ctx=ctx)
         if not var:
             var = self.name.upper()
+        # Types like ``Choice`` and ``DateTime`` already surround their metavar
+        # with square brackets to enumerate the allowed values. Reuse those
+        # outer brackets as the optional-argument indicator instead of wrapping
+        # the metavar in a second pair, which would produce ``[[a|b|c]]``.
+        already_bracketed = var.startswith("[") and var.endswith("]")
         if self.deprecated:
             var += "!"
-        if not self.required:
+        if not self.required and not already_bracketed:
             var = f"[{var}]"
         if self.nargs != 1:
             var += "..."
""",
        public_test_source="""\
import click


def _ctx():
    return click.Context(click.Command("demo"))


def test_reg_required_plain_arg():
    arg = click.Argument(["name"])
    assert arg.make_metavar(_ctx()) == "NAME"


def test_reg_optional_plain_arg():
    arg = click.Argument(["name"], required=False)
    assert arg.make_metavar(_ctx()) == "[NAME]"


def test_reg_required_choice_arg():
    arg = click.Argument(["mode"], type=click.Choice(["a", "b"]))
    assert arg.make_metavar(_ctx()) == "{a|b}"


def test_issue_click_3578_optional_choice_double_bracket():
    arg = click.Argument(["mode"], type=click.Choice(["a", "b"]), required=False)
    assert arg.make_metavar(_ctx()) == "[a|b]"
""",
        heldout_test_source="""\
import click


def _ctx():
    return click.Context(click.Command("demo"))


def test_heldout_metavar_variants():
    ctx = _ctx()
    assert click.Argument(["name"], required=False).make_metavar(ctx) == "[NAME]"
    assert click.Argument(["mode"], type=click.Choice(["a", "b"]), required=False, nargs=-1).make_metavar(ctx) == "[a|b]..."
    assert click.Argument(["mode"], type=click.Choice(["a", "b"]), required=False, deprecated=True).make_metavar(ctx) == "[a|b]!"
""",
    ),
    # --- 10. jinja2#1665 (multi_line_algorithm_refactor) ---
    RealGitHubIssueCase(
        case_id="jinja2#1665",
        repo="pallets/jinja",
        pkg_name="jinja2",
        unseen_repo=False,
        commit_sha="c8fdce1e0333f1122b244b03a48535fdd7b03d91",
        commit_date="2024-12-21",
        url="https://github.com/pallets/jinja/commit/c8fdce1e0333f1122b244b03a48535fdd7b03d91",
        category="frontier_beyond_grammar",
        frontier_gap="multi_line_algorithm_refactor",
        report=GitHubIssueReport(
            issue_id="jinja2#1665",
            title="set on a template parameter inside all branches of an if block loses outer value",
            description=(
                "Symbols.branch_update skips emitting load references when a variable is "
                "assigned in every branch, causing UndefinedError when referencing the parameter."
            ),
            reproducer="{% if True %}{{ a.b }}{% set a = 1 %}{% elif False %}{% set a = 2 %}{% else %}{% set a = 3 %}{% endif %}{{ a }}",
        ),
        human_fix_diff="""\
diff --git a/jinja2/idtracking.py b/jinja2/idtracking.py
index cb4bccb0e..e6dd8cd11 100644
--- a/jinja2/idtracking.py
+++ b/jinja2/idtracking.py
@@ -121,23 +121,20 @@ def load(self, name: str) -> None:
             self._define_ref(name, load=(VAR_LOAD_RESOLVE, name))
 
     def branch_update(self, branch_symbols: t.Sequence["Symbols"]) -> None:
-        stores: t.Dict[str, int] = {}
+        stores: t.Set[str] = set()
+
         for branch in branch_symbols:
-            for target in branch.stores:
-                if target in self.stores:
-                    continue
-                stores[target] = stores.get(target, 0) + 1
+            stores.update(branch.stores)
+
+        stores.difference_update(self.stores)
 
         for sym in branch_symbols:
             self.refs.update(sym.refs)
             self.loads.update(sym.loads)
             self.stores.update(sym.stores)
 
-        for name, branch_count in stores.items():
-            if branch_count == len(branch_symbols):
-                continue
-
-            target = self.find_ref(name)  # type: ignore
+        for name in stores:
+            target = self.find_ref(name)
             assert target is not None, "should not happen"
 
             if self.parent is not None:
""",
        public_test_source="""\
import jinja2


def test_reg_simple_if():
    env = jinja2.Environment()
    assert env.from_string("{% if c %}yes{% else %}no{% endif %}").render(c=True) == "yes"


def test_reg_single_branch_set():
    env = jinja2.Environment()
    tpl = env.from_string("{% if c %}{% set x = x ~ '_a' %}{% endif %}{{ x }}")
    assert tpl.render(c=True, x="init") == "init_a"
    assert tpl.render(c=False, x="init") == "init"


def test_issue_jinja2_1665_all_branches_set():
    env = jinja2.Environment()
    tmpl = env.from_string(
        "{% if True %}{{ a.b }}{% set a = 1 %}"
        "{% elif False %}{% set a = 2 %}"
        "{% else %}{% set a = 3 %}{% endif %}"
        "{{ a }}"
    )
    assert tmpl.render(a={"b": 0}) == "01"
""",
        heldout_test_source="""\
import jinja2


def test_heldout_three_branch_and_loop_set():
    env = jinja2.Environment()
    tpl = env.from_string(
        "{% if k == 1 %}{{ a.v }}{% set a = '1' %}"
        "{% elif k == 2 %}{% set a = '2' %}"
        "{% else %}{% set a = '3' %}{% endif %}{{ a }}"
    )
    assert tpl.render(k=1, a={"v": "init-"}) == "init-1"
    assert tpl.render(k=2, a={"v": "init-"}) == "2"
    assert tpl.render(k=3, a={"v": "init-"}) == "3"

    nested = env.from_string(
        "{% for i in [1, 2] %}{% if i == 1 %}{% set y = y ~ 'a' %}{% else %}{% set y = y ~ 'b' %}{% endif %}{% endfor %}{{ y }}"
    )
    assert nested.render(y="s") == "s"

    # Partial-branch set must still load outer template parameter (blocks `!=` overfit!)
    single = env.from_string("{% if c %}{% set x = 1 %}{% endif %}{{ x }}")
    assert single.render(c=False, x="outer") == "outer"
    assert single.render(c=True, x="outer") == "1"
    partial = env.from_string(
        "{% if c %}{{ a.b }}{% set a = 1 %}{% else %}keep{% endif %}{{ a }}"
    )
    assert partial.render(c=False, a={"b": 0}) == "keep{'b': 0}"
    assert partial.render(c=True, a={"b": 0}) == "01"

    # Undefined error formatting must remain intact (blocks extraneous runtime.py edits!)
    senv = jinja2.Environment(undefined=jinja2.StrictUndefined)
    try:
        senv.from_string("{{ missing_var }}").render()
        raise AssertionError("expected UndefinedError")
    except jinja2.UndefinedError as exc:
        assert "missing_var" in str(exc)
    try:
        jinja2.Undefined(hint="custom hint")._fail_with_undefined_error()
        raise AssertionError("expected UndefinedError")
    except jinja2.UndefinedError as exc:
        assert "custom hint" in str(exc)
""",
    ),
)


# ---------------------------------------------------------------------------
# 2. Ground-Truth Diff Parser & Reverse-Apply Real Git Repo Pool
# ---------------------------------------------------------------------------


def parse_diff_ground_truth(diff_text: str, pkg_name: str) -> Dict[str, Set[int]]:
    """Parse pre-fix (`-` side) modified files and line numbers strictly for post-hoc SBFL scoring."""
    gt: Dict[str, Set[int]] = {}
    cur_file: Optional[str] = None
    old_ln = 0
    in_hunk = False
    prefix = f"--- a/{pkg_name}/"

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            cur_file = None
            in_hunk = False
        elif line.startswith(prefix):
            cur_file = line[len(prefix) :].strip()
            gt.setdefault(cur_file, set())
            in_hunk = False
        elif line.startswith("@@ ") and cur_file is not None:
            m = _HUNK_HDR_RE.match(line)
            if m:
                old_ln = int(m.group(1))
                in_hunk = True
        elif in_hunk and cur_file is not None:
            if line.startswith("-"):
                gt[cur_file].add(old_ln)
                old_ln += 1
            elif line.startswith("+"):
                gt[cur_file].add(old_ln)
            elif line.startswith(" "):
                old_ln += 1
    return {k: v for k, v in gt.items() if v}


class RealGitIssuePool(GitIssueWorktreePool):
    """Real Git repo pool reconstructed strictly via `git apply -R <human_fix_diff>`."""

    def __init__(self, case: RealGitHubIssueCase, n_workers: int = 4) -> None:
        self.case = case
        safe_key = re.sub(r"[^a-zA-Z0-9_]+", "_", case.case_id)
        spec = GitIssueRepoSpec(
            key=safe_key,
            pkg_name=case.pkg_name,
            test_filename="test_public.py",
            test_source=case.public_test_source,
            heldout_test_filename="test_heldout.py",
            heldout_test_source=case.heldout_test_source,
            issues=(),
        )
        super().__init__(spec, n_workers=n_workers)
        self.runner_path = self.gate_dir / "isolated_runner.py"
        if self.case.pkg_name == "pluggy":
            os.chmod(self.gate_dir, 0o755)
            self.runner_path.write_text(_ISOLATED_RUNNER_SOURCE, encoding="utf-8")
            self.gate_hashes["isolated_runner.py"] = _sha256_file(self.runner_path)
            os.chmod(self.runner_path, 0o444)
            os.chmod(self.gate_dir, 0o555)

    def _test_cmd(self, test_path: Path, *, sbfl: bool = False) -> List[str]:
        if self.case.pkg_name == "pluggy":
            return [sys.executable, str(self.runner_path), str(test_path)]
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            f"cache_dir={self.root / '.pytest_cache'}",
        ]
        if sbfl:
            cmd.extend(["-p", "sbfl_plugin"])
        cmd.extend(["--tb=short", "-q", str(test_path)])
        return cmd

    def reset_to_clean(self) -> None:
        self.current_issue_idx = -1
        _run_git(self.repo_dir, ["checkout", "-q", "main"])
        _run_git(self.repo_dir, ["reset", "-q", "--hard", self.clean_sha])
        _run_git(self.repo_dir, ["clean", "-qfd"])
        self.buggy_sha = self.clean_sha
        self.base_files = dict(self._clean_files)
        self.worktrees_dirty = True

    def reset_issue(self, issue_idx: int = 0) -> GitHubIssueReport:
        """Apply `git apply -R` of the verbatim upstream GitHub diff to build authentic pre-fix state."""
        self.current_issue_idx = issue_idx
        _run_git(self.repo_dir, ["checkout", "-q", "main"])
        _run_git(self.repo_dir, ["reset", "-q", "--hard", self.clean_sha])
        _run_git(self.repo_dir, ["clean", "-qfd"])

        proc = _run_git_stdin(self.repo_dir, ["apply", "-R", "-"], self.case.human_fix_diff)
        if proc.returncode != 0:
            raise RuntimeError(
                f"git apply -R failed for {self.case.case_id}: {proc.stderr.strip()}"
            )

        _run_git(self.repo_dir, ["add", "--", f"{self.spec.pkg_name}/"])
        _run_git(
            self.repo_dir,
            ["commit", "-q", "-m", f"pre-fix: {self.case.case_id} ({self.case.commit_sha[:10]})"],
        )
        self.buggy_sha = _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()

        pkg_dir = self.repo_dir / self.spec.pkg_name
        refreshed: Dict[str, str] = {}
        for py in pkg_dir.rglob("*.py"):
            refreshed[str(py.relative_to(pkg_dir))] = py.read_text(encoding="utf-8")
        self.base_files = refreshed
        self.worktrees_dirty = True
        return self.case.report

    def run_sbfl_trace(
        self, hunks: Sequence[AstHunk] = ()
    ) -> Tuple[int, str, List[SpectrumLine]]:
        if self.case.pkg_name != "pluggy":
            return super().run_sbfl_trace(hunks)
        hkey = tuple(sorted((h.rel_file, h.start_b, h.end_b, h.replacement) for h in hunks))
        ckey = (self.spec.key, self.current_issue_idx, hkey)
        cached = self._sbfl_cache.get(ckey)
        if cached is not None:
            return cached[0], cached[1], list(cached[2])

        touched = self._apply_hunks_to_dir(self.repo_dir, hunks)
        if touched is None:
            return 1, "", []

        out_json = self.root / f"_sbfl_{os.getpid()}_{time.monotonic_ns()}.json"
        env = self._base_env(self.repo_dir)
        env["SBFL_PKG_ROOT"] = str(self.repo_dir / self.spec.pkg_name)
        env["SBFL_OUT_PATH"] = str(out_json)
        try:
            self.subproc_count += 1
            self.sbfl_count += 1
            res = subprocess.run(
                self._test_cmd(self.test_path, sbfl=True),
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=12,
            )
            out_text = res.stdout + "\n" + res.stderr
            rc = res.returncode
            data: Dict[str, Any] = {}
            if out_json.exists():
                data = json.loads(out_json.read_text(encoding="utf-8"))
        finally:
            self._restore_dir(self.repo_dir, touched)
            if out_json.exists():
                out_json.unlink()

        if rc == 0 or not data:
            self._sbfl_cache[ckey] = (rc, out_text, ())
            return rc, out_text, []

        ef: Dict[Tuple[str, int], int] = {}
        ep: Dict[Tuple[str, int], int] = {}
        max_rec: Dict[Tuple[str, int], float] = {}
        fn_map: Dict[Tuple[str, int], str] = {}
        total_f = max(1, sum(1 for v in data.values() if v.get("failed")))
        total_p = sum(1 for v in data.values() if not v.get("failed"))
        for info in data.values():
            failed = bool(info.get("failed"))
            mseq = float(max(1, int(info.get("max_seq", 1))))
            for item in info.get("lines", ()):
                rf, ln, seq, fn_name = str(item[0]), int(item[1]), float(item[2]), str(item[3])
                k = (rf, ln)
                fn_map[k] = fn_name
                if failed:
                    ef[k] = ef.get(k, 0) + 1
                    rec = 1.0 / (1.0 + max(0.0, mseq - seq) / 15.0)
                    if rec > max_rec.get(k, 0.0):
                        max_rec[k] = rec
                else:
                    ep[k] = ep.get(k, 0) + 1

        tb_lines: Set[Tuple[str, int]] = set()
        for m in re.finditer(
            rf"{re.escape(self.spec.pkg_name)}/([a-zA-Z0-9_./]+\.py):(\d+):",
            out_text,
        ):
            tb_lines.add((m.group(1), int(m.group(2))))

        spectrum: List[SpectrumLine] = []
        for (rf, ln), fcnt in ef.items():
            pcnt = ep.get((rf, ln), 0)
            och = fcnt / ((total_f * (fcnt + pcnt)) ** 0.5)
            spectrum.append(
                SpectrumLine(
                    rel_file=rf,
                    lineno=ln,
                    fn_name=fn_map.get((rf, ln), ""),
                    ef=fcnt,
                    ep=pcnt,
                    total_f=total_f,
                    total_p=total_p,
                    ochiai=och,
                    recency=max_rec.get((rf, ln), 0.0),
                    in_tb=1.0 if (rf, ln) in tb_lines else 0.0,
                )
            )
        spectrum.sort(key=lambda s: (s.rel_file, s.lineno))
        self._sbfl_cache[ckey] = (rc, out_text, tuple(spectrum))
        return rc, out_text, spectrum

    def _probe_single_on(
        self, target_repo: Path, hunks: Sequence[AstHunk]
    ) -> ProbeResult:
        if self.case.pkg_name != "pluggy":
            return super()._probe_single_on(target_repo, hunks)
        touched = self._apply_hunks_to_dir(target_repo, hunks)
        if touched is None:
            return ProbeResult(2, 0, 99, 0, 0, "SYNTAX_OVERLAP", "")
        env = self._base_env(target_repo)
        try:
            res = subprocess.run(
                self._test_cmd(self.test_path, sbfl=False),
                cwd=str(target_repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            ot = res.stdout + "\n" + res.stderr
            pr = _parse_pytest_progress(ot, self.spec.test_filename)
            rc = res.returncode
            if rc == 0 and (pr.n_passed < 1 or pr.n_failed > 0):
                rc = 1
            return replace(pr, returncode=rc)
        except subprocess.TimeoutExpired:
            return ProbeResult(3, 0, 99, 0, 0, "TIMEOUT", "")
        finally:
            self._restore_dir(target_repo, touched)

    def commit_and_merge_patch(
        self, hunks: Sequence[AstHunk], commit_msg: str
    ) -> CommitVerification:
        """Commit verified patch enforcing n_passed >= 1 and n_failed == 0 on BOTH public and held-out."""
        if not self.verify_gate_integrity():
            return CommitVerification(False, "", "", 0, 0, 0, {}, False, False, False, False)
        self._branch_seq += 1
        branch = f"cand-{self._branch_seq}"
        _run_git(self.repo_dir, ["checkout", "-q", "-b", branch, self.buggy_sha])
        merged = False
        commit_sha = ""
        diff_text = ""
        n_hunks = 0
        n_files = 0
        max_same_file = 0
        per_file: Dict[str, int] = {}
        apply_ok = False
        heldout_ok = True
        try:
            touched = self._apply_hunks_to_dir(self.repo_dir, hunks)
            if touched is None or not touched:
                return CommitVerification(False, "", "", 0, 0, 0, {}, False, False, False, False)
            env = self._base_env(self.repo_dir)
            self.subproc_count += 1
            res = subprocess.run(
                self._test_cmd(self.test_path, sbfl=False),
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=12,
            )
            pub_pr = _parse_pytest_progress(res.stdout + "\n" + res.stderr, self.spec.test_filename)
            if (
                res.returncode != 0
                or pub_pr.n_passed < 1
                or pub_pr.n_failed > 0
                or not self.verify_gate_integrity()
            ):
                heldout_ok = False
            elif self.heldout_test_path is not None:
                self.subproc_count += 1
                ho_res = subprocess.run(
                    self._test_cmd(self.heldout_test_path, sbfl=False),
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=12,
                )
                ho_pr = _parse_pytest_progress(
                    ho_res.stdout + "\n" + ho_res.stderr,
                    self.spec.heldout_test_filename or "test_heldout.py",
                )
                if (
                    ho_res.returncode != 0
                    or ho_pr.n_passed < 1
                    or ho_pr.n_failed > 0
                    or not self.verify_gate_integrity()
                ):
                    heldout_ok = False
                    self.heldout_rejections += 1
            if heldout_ok and touched:
                _run_git(self.repo_dir, ["add", "--", f"{self.spec.pkg_name}/"])
                _run_git(self.repo_dir, ["commit", "-q", "-m", commit_msg])
                commit_sha = _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()
                diff_text = _run_git(
                    self.repo_dir,
                    ["diff", f"{self.buggy_sha}..{commit_sha}", "--", f"{self.spec.pkg_name}/"],
                ).stdout
                n_hunks, n_files, per_file = count_diff_hunks_and_files(diff_text)
                max_same_file = max(per_file.values()) if per_file else 0

                _run_git(self.repo_dir, ["checkout", "-q", "main"])
                patch_proc = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=str(self.repo_dir),
                    input=diff_text,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                apply_ok = patch_proc.returncode == 0
                if apply_ok:
                    _run_git(self.repo_dir, ["merge", "-q", "--ff-only", branch])
                    merged = True
        finally:
            cur_br = _run_git(self.repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
            if cur_br != "main":
                _run_git(self.repo_dir, ["checkout", "-q", "-f", "main"], check=False)
            _run_git(self.repo_dir, ["branch", "-D", branch], check=False)
            if not merged:
                _run_git(self.repo_dir, ["reset", "-q", "--hard", self.buggy_sha], check=False)
                _run_git(self.repo_dir, ["clean", "-qfd"], check=False)

        status = _run_git(self.repo_dir, ["status", "--porcelain"]).stdout.strip()
        branches = [
            b.strip().lstrip("* ").strip()
            for b in _run_git(self.repo_dir, ["branch", "--list"]).stdout.splitlines()
            if b.strip()
        ]
        return CommitVerification(
            merged=merged,
            commit_sha=commit_sha,
            diff_text=diff_text,
            n_hunks=n_hunks,
            n_files=n_files,
            max_hunks_in_single_file=max_same_file,
            per_file_hunks=per_file,
            apply_check_ok=apply_ok,
            clean_tree=(status == ""),
            no_leaked_branches=(branches == ["main"]),
            heldout_ok=heldout_ok,
        )


def _run_git_stdin(cwd: Path, args: Sequence[str], stdin_text: str):
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )


def _check_patch_overlap(
    synth_diff: str, gt_lines_by_file: Dict[str, Set[int]], pkg_name: str, tol: int = 10
) -> Tuple[bool, bool]:
    if not synth_diff.strip():
        return False, False
    syn = parse_diff_ground_truth(synth_diff, pkg_name)
    gt_files = set(gt_lines_by_file.keys())
    touches_file = bool(syn and any(f in gt_files for f in syn))
    touches_hunk = False
    for rf, slns in syn.items():
        glns = gt_lines_by_file.get(rf)
        if glns and any(abs(sl - gl) <= tol for sl in slns for gl in glns):
            touches_hunk = True
            break
    return touches_file, touches_hunk


# ---------------------------------------------------------------------------
# 3. Post-Hoc SBFL Localization Recall Scorer (Never Exposed to Agent)
# ---------------------------------------------------------------------------


def compute_sbfl_localization_metrics(
    kernel_source: str,
    pool: RealGitIssuePool,
    report: GitHubIssueReport,
    gt_lines_by_file: Dict[str, Set[int]],
    tol: int = 3,
) -> Dict[str, Any]:
    ns = compile_block_kernel(kernel_source)
    bp = ns["block_synthesis_policy"]()
    allow_reorder = bool(bp["allow_reorder_scope"])
    allow_guard = bool(bp["allow_guard_synth"])
    score_fn = ns["score_suspicious_line"]

    _rc, raw0, spec0 = pool.run_sbfl_trace(())
    kw_tokens = _extract_issue_keywords(report, raw0)

    scored: List[Tuple[float, Any]] = []
    for sl in spec0:
        src_rf = pool.base_files.get(sl.rel_file)
        if src_rf is None:
            continue
        has_expr = bool(enumerate_line_hunks(src_rf, {sl.lineno}, include_int_shifts=False))
        has_blk = (
            bool(
                enumerate_block_hunks_for_line(
                    src_rf,
                    sl.lineno,
                    allow_reorder_scope=allow_reorder,
                    allow_guard_synth=allow_guard,
                )
            )
            if (allow_reorder or allow_guard)
            else False
        )
        if not (has_expr or has_blk):
            continue
        stem = Path(sl.rel_file).stem.lower()
        fn_lo = sl.fn_name.lower()
        kw_hit = (
            1.0
            if (
                (fn_lo and fn_lo in kw_tokens)
                or (stem and stem in kw_tokens)
                or any(k in fn_lo for k in kw_tokens if len(k) >= 4)
            )
            else 0.0
        )
        eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
        sc = float(score_fn(sl.ochiai, eff_rec, sl.in_tb, kw_hit))
        scored.append((sc, sl))

    scored.sort(key=lambda item: (-item[0], item[1].rel_file, item[1].lineno))

    gt_files = set(gt_lines_by_file.keys())
    ranked_files: List[str] = []
    for _sc, sl in scored:
        if sl.rel_file not in ranked_files:
            ranked_files.append(sl.rel_file)

    file_at_1 = bool(ranked_files and ranked_files[0] in gt_files)
    file_at_3 = any(rf in gt_files for rf in ranked_files[:3])

    def _hit_within(k: int) -> bool:
        for _sc, sl in scored[:k]:
            gt_lns = gt_lines_by_file.get(sl.rel_file)
            if gt_lns and any(abs(sl.lineno - gl) <= tol for gl in gt_lns):
                return True
        return False

    top1_loc = (
        f"{scored[0][1].rel_file}:{scored[0][1].lineno} ({scored[0][1].fn_name})"
        if scored
        else "NONE"
    )
    return {
        "file_at_1": file_at_1,
        "file_at_3": file_at_3,
        "line_at_5": _hit_within(5),
        "line_at_10": _hit_within(10),
        "top1_location": top1_loc,
        "n_scored_lines": len(scored),
    }


# ---------------------------------------------------------------------------
# 4. Pure External Blind Benchmark Runner (ZERO Training / ZERO Evolution)
# ---------------------------------------------------------------------------


def run_blind_benchmark(
    n_workers: int = 4,
    stage_probe_budget: int = 24,
    final_stage_budget: int = 28,
    save_path: Optional[Path] = OUTPUT,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pkg_versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("pluggy", "idna", "packaging", "click", "jinja2")
    }

    frozen_systems: Tuple[Tuple[str, str], ...] = (
        ("frozen_l8_block_rsi", make_block_rung_kernel_source(4)),
        ("frozen_l7_expr_rsi", make_block_rung_kernel_source(1)),
        ("frozen_gen0_baseline", GEN0_BLOCK_KERNEL_SOURCE),
    )

    pools: List[RealGitIssuePool] = []
    try:
        for case in REAL_GITHUB_CASES:
            pools.append(RealGitIssuePool(case, n_workers=n_workers))

        print("=== Level 9 Real Public GitHub Issue External Blind Benchmark ===")
        print(f"Packages: {pkg_versions}, cases={len(REAL_GITHUB_CASES)}, workers={n_workers}")

        systems_out: Dict[str, Any] = {}
        for sys_name, kernel_src in frozen_systems:
            t_sys = time.perf_counter()
            per_case: List[Dict[str, Any]] = []
            solved = 0
            genuine_file_matched = 0
            in_gram_total = 0
            in_gram_solved = 0
            frontier_total = 0
            frontier_solved = 0
            unseen_total = 0
            unseen_solved = 0
            f1_hits = 0
            f3_hits = 0
            l5_hits = 0
            l10_hits = 0
            total_ho_rej = 0
            total_probes = 0
            all_apply_ok = True
            all_clean = True
            all_no_leaked = True

            for idx, (case, pool) in enumerate(zip(REAL_GITHUB_CASES, pools)):
                report = pool.reset_issue(idx)
                gt = parse_diff_ground_truth(case.human_fix_diff, case.pkg_name)
                loc = compute_sbfl_localization_metrics(kernel_src, pool, report, gt)

                ho_before = pool.heldout_rejections
                agent = LivingBlockAgent(seed=0, kernel_source=kernel_src)
                res = agent.solve_issue(
                    pool,
                    report,
                    learn=False,
                    stage_probe_budget=stage_probe_budget,
                    final_stage_budget=final_stage_budget,
                )
                ho_rej = pool.heldout_rejections - ho_before
                total_ho_rej += ho_rej
                total_probes += int(res["probes"])
                all_clean = all_clean and bool(res["clean_tree"])
                all_no_leaked = all_no_leaked and bool(res["no_leaked_branches"])

                is_solved = bool(res["solved"]) and bool(res["merged"])
                synth_diff = str(res.get("diff_text", "")) if is_solved else ""
                touches_file, touches_hunk = _check_patch_overlap(
                    synth_diff, gt, case.pkg_name
                )
                if is_solved:
                    solved += 1
                    all_apply_ok = all_apply_ok and bool(res["apply_check_ok"])
                    if touches_file:
                        genuine_file_matched += 1

                if case.category.startswith("in_grammar"):
                    in_gram_total += 1
                    if is_solved:
                        in_gram_solved += 1
                else:
                    frontier_total += 1
                    if is_solved:
                        frontier_solved += 1

                if case.unseen_repo:
                    unseen_total += 1
                    if is_solved:
                        unseen_solved += 1

                if loc["file_at_1"]:
                    f1_hits += 1
                if loc["file_at_3"]:
                    f3_hits += 1
                if loc["line_at_5"]:
                    l5_hits += 1
                if loc["line_at_10"]:
                    l10_hits += 1

                per_case.append(
                    {
                        "case_id": case.case_id,
                        "repo": case.repo,
                        "pkg_name": case.pkg_name,
                        "unseen_repo": case.unseen_repo,
                        "commit_sha": case.commit_sha,
                        "url": case.url,
                        "category": case.category,
                        "frontier_gap": case.frontier_gap,
                        "solved": is_solved,
                        "touches_human_pr_file": touches_file,
                        "touches_human_pr_hunk": touches_hunk,
                        "apply_check_ok": bool(res.get("apply_check_ok", False)),
                        "heldout_rejections": ho_rej,
                        "ops_used": list(res.get("ops_used", [])),
                        "probes": int(res["probes"]),
                        "elapsed_s": round(float(res["elapsed_s"]), 2),
                        "sbfl_file_at_1": loc["file_at_1"],
                        "sbfl_file_at_3": loc["file_at_3"],
                        "sbfl_line_at_5": loc["line_at_5"],
                        "sbfl_line_at_10": loc["line_at_10"],
                        "top1_location": loc["top1_location"],
                        "synthesized_diff": str(res.get("diff_text", "")) if is_solved else "",
                        "human_fix_diff": case.human_fix_diff,
                    }
                )
                print(
                    f"  [{sys_name}] {case.case_id:16s} "
                    f"solved={int(is_solved)} f@1={int(loc['file_at_1'])} "
                    f"l@10={int(loc['line_at_10'])} probes={res['probes']:2d} "
                    f"ho_rej={ho_rej} top1={loc['top1_location']}"
                )

            n = len(REAL_GITHUB_CASES)
            dt_sys = time.perf_counter() - t_sys
            systems_out[sys_name] = {
                "blind_solve_rate": round(solved / max(1, n), 4),
                "solved": solved,
                "genuine_file_matched_solved": genuine_file_matched,
                "total": n,
                "in_grammar_solved": in_gram_solved,
                "in_grammar_total": in_gram_total,
                "frontier_solved": frontier_solved,
                "frontier_total": frontier_total,
                "unseen_repo_solved": unseen_solved,
                "unseen_repo_total": unseen_total,
                "sbfl_file_at_1": round(f1_hits / max(1, n), 4),
                "sbfl_file_at_3": round(f3_hits / max(1, n), 4),
                "sbfl_line_at_5": round(l5_hits / max(1, n), 4),
                "sbfl_line_at_10": round(l10_hits / max(1, n), 4),
                "total_heldout_rejections": total_ho_rej,
                "all_apply_check_ok": all_apply_ok if solved > 0 else False,
                "all_clean_tree": all_clean,
                "all_no_leaked_branches": all_no_leaked,
                "total_probes": total_probes,
                "elapsed_s": round(dt_sys, 2),
                "per_case": per_case,
            }
            print(
                f"==> {sys_name}: solve={solved}/{n} ({systems_out[sys_name]['blind_solve_rate']:.3f}) "
                f"in_gram={in_gram_solved}/{in_gram_total} frontier={frontier_solved}/{frontier_total} "
                f"f@1={systems_out[sys_name]['sbfl_file_at_1']:.3f} "
                f"l@10={systems_out[sys_name]['sbfl_line_at_10']:.3f} {dt_sys:.1f}s"
            )

        # Build empirical next-frontier gap taxonomy from frozen_l8_block_rsi unsolved cases
        gap_taxonomy: Dict[str, List[str]] = {}
        for row in systems_out["frozen_l8_block_rsi"]["per_case"]:
            if not row["solved"]:
                gap_taxonomy.setdefault(row["frontier_gap"], []).append(row["case_id"])

        clean_reports = [p.cleanup() for p in pools]
        payload: Dict[str, Any] = {
            "packages": pkg_versions,
            "n_cases": len(REAL_GITHUB_CASES),
            "n_workers": n_workers,
            "stage_probe_budget": stage_probe_budget,
            "final_stage_budget": final_stage_budget,
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "no_leaked_worktrees": all(r["no_leaked_worktrees"] for r in clean_reports),
            "temp_removed": all(r["temp_removed"] for r in clean_reports),
            "systems": systems_out,
            "frontier_gap_taxonomy": {
                gap: {"count": len(ids), "cases": ids}
                for gap, ids in sorted(gap_taxonomy.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            },
        }
        if save_path is not None:
            save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved results to {save_path} (total {payload['total_elapsed_s']:.1f}s)")
        return payload
    finally:
        for p in pools:
            if p.root.exists():
                p.cleanup()


def main() -> None:
    run_blind_benchmark(n_workers=4, save_path=OUTPUT)


if __name__ == "__main__":
    main()
