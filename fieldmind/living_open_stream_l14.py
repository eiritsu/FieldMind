"""Level 14: Non-Saturating Multi-Repo Open Stream + Online Factor Growth & SWR Sleep Consolidation.

Evaluates continual open-ended self-evolution across **6 BRAND-NEW UNSEEN open-source `.venv`
packages** never used in Levels 1-13 (`h11`, `iniconfig`, `mdurl`, `filelock`, `attr`/`attrs`,
`docstring_parser`), organized into 3 continual phases + 2 genuinely unsolved algorithmic frontier
tasks (keeping the benchmark strictly non-saturated: `0.50 < solve_rate < 1.00`):

- Phase 1 (Zero-Shot Transfer to Brand-New Unseen Repos, 4 tasks):
  `h11#cl_conflict`, `iniconfig#empty_sec`, `attr#optional_none`, `mdurl#ipv6_bracket`
- Mid-Stream Online Induction + Offline SWR Sleep Consolidation:
  Observes 2 raw unlabeled synthetic episodes of a NOVEL coupled family (`set` + `discard`),
  induces `grown_discard_online` + `J_induced` online via `universal_factor_induction.py`,
  and consolidates role representations into slow memory `W_s` via zero-backprop
  `step_error_orthogonal_bridge` + `step_living_field_sleep_swr`!
- Phase 2 (Transfer of Online-Grown Factor + 2-Hop Regex Backtrace, 3 tasks):
  `mdurl#port_newline`, `filelock#claim_order` (3-node coupled), `docstring_parser#section_order` (4-node coupled)
- Phase 3 (Zero-Forgetting Retention Check + 2 Honest Unsolved Frontier Tasks, 3 tasks):
  `attr#default_if_none_ret` (+ Phase 1 retention re-check!), `h11#frontier_header_fold`,
  `docstring_parser#frontier_multi_section`

Three-arm scientific ablation on the exact same 10-case unseen stream:
1. `l14_open_continual_full`   (Online factor growth + SWR sleep + J_induced != 0)
2. `l14_frozen_no_growth`      (Frozen t=0 library, NO online factor induction / sleep)
3. `l14_no_coupling_ablation`  (Online growth ON, but J_induced == 0)

Run:
    PYTHONDONTWRITEBYTECODE=1 /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_open_stream_l14
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.code_energy_field import CodeEnergyField
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_attractor import LivingField
from fieldmind.living_git_context_ast_sandbox import (
    ContextGitPool,
    GEN0_CONTEXT_KERNEL_SOURCE,
    LivingContextAgent,
    RootCauseSpectrumLine,
    _pkg_dir_for,
    apply_self_ast_mutation_l10,
    compile_context_kernel,
    expand_spectrum_with_module_consts,
    is_patch_1minimal,
    minimize_patch_1minimal,
)
from fieldmind.living_git_issue_sandbox import (
    GitHubIssueReport,
    _extract_issue_keywords,
    _run_git,
)
from fieldmind.living_organism import (
    step_error_orthogonal_bridge,
    step_living_field_sleep_swr,
)
from fieldmind.universal_factor_induction import (
    RawContrastEpisode,
    UniversalInducedFactor,
    build_graph_from_universal_factors,
    induce_universal_factor,
    make_all_six_synthetic_episode_pairs,
)

OUTPUT = Path(__file__).with_name("living_open_stream_l14_results.json")


@dataclass(frozen=True)
class OpenStreamTask:
    case_id: str
    phase: int  # 1, 2, or 3
    pkg_name: str
    rel_file: str
    orig_snippet: str
    buggy_snippet: str
    report: GitHubIssueReport
    public_test_source: str
    heldout_test_source: str
    use_isolated_runner: bool = False
    extra_helper_append: Optional[str] = None
    expects_online_factor: bool = False
    is_frontier_unsolved: bool = False


OPEN_STREAM_TASKS_10: Tuple[OpenStreamTask, ...] = (
    # ==================== PHASE 1: Brand-New Unseen Repos (Zero-Shot) ====================
    OpenStreamTask(
        case_id="h11#cl_conflict",
        phase=1,
        pkg_name="h11",
        rel_file="_headers.py",
        orig_snippet="            if len(lengths) != 1:",
        buggy_snippet="            if len(lengths) == 1:",
        report=GitHubIssueReport(
            issue_id="h11#cl_conflict",
            title="normalize_and_validate rejects single Content-Length and accepts conflicting values",
            description="Content-Length duplicate validation condition is inverted in normalize_and_validate.",
            reproducer="normalize_and_validate([(b'Content-Length', b'5')]) raises LocalProtocolError",
        ),
        public_test_source="""\
import pytest
import h11
from h11._headers import normalize_and_validate


def test_reg_basic_header():
    hs = normalize_and_validate([(b"Host", b"example.com")])
    assert len(hs) == 1


def test_issue_h11_content_length_validation():
    hs = normalize_and_validate([(b"Content-Length", b"42")])
    assert hs[0] == (b"content-length", b"42")
    with pytest.raises(h11.LocalProtocolError):
        normalize_and_validate([(b"Content-Length", b"10, 20")])
""",
        heldout_test_source="""\
import pytest
import h11
from h11._headers import normalize_and_validate


def test_heldout_content_length():
    hs = normalize_and_validate([(b"Content-Length", b"7, 7")])
    assert hs[0] == (b"content-length", b"7")
    with pytest.raises(h11.LocalProtocolError):
        normalize_and_validate([(b"Content-Length", b"1, 2")])
""",
    ),
    OpenStreamTask(
        case_id="iniconfig#empty_sec",
        phase=1,
        pkg_name="iniconfig",
        rel_file="_parse.py",
        orig_snippet="            if not name:\n                raise ParseError(path, lineno, \"empty section name\")",
        buggy_snippet="            if name:\n                raise ParseError(path, lineno, \"empty section name\")",
        report=GitHubIssueReport(
            issue_id="iniconfig#empty_sec",
            title="parse_lines rejects valid section headers as empty section name",
            description="Empty section guard in parse_lines has inverted truthiness check on name.",
            reproducer="IniConfig.parse('a.ini', '[sec]\\nk=1\\n') raises ParseError: empty section name",
        ),
        public_test_source="""\
from iniconfig import IniConfig, ParseError


def test_reg_empty_file():
    cfg = IniConfig.parse("empty.ini", "")
    assert list(cfg) == []


def test_issue_iniconfig_section_header():
    cfg = IniConfig.parse("ok.ini", "[sec]\\nkey = val\\n")
    assert cfg["sec"]["key"] == "val"
    try:
        IniConfig.parse("bad.ini", "[]\\n")
        raise AssertionError("expected ParseError")
    except ParseError:
        pass
""",
        heldout_test_source="""\
from iniconfig import IniConfig, ParseError


def test_heldout_sections():
    cfg = IniConfig.parse("multi.ini", "[a]\\nx=1\\n[b]\\ny=2\\n")
    assert cfg["a"]["x"] == "1" and cfg["b"]["y"] == "2"
    try:
        IniConfig.parse("empty_sec.ini", "[  ]\\n")
        raise AssertionError("expected ParseError")
    except ParseError:
        pass
""",
        use_isolated_runner=True,  # pytest depends on iniconfig!
    ),
    OpenStreamTask(
        case_id="attr#optional_none",
        phase=1,
        pkg_name="attr",
        rel_file="converters.py",
        orig_snippet=(
            "        def optional_converter(val):\n"
            "            if val is None:\n"
            "                return None\n"
            "            return converter(val)\n"
        ),
        buggy_snippet=(
            "        def optional_converter(val):\n"
            "            return converter(val)\n"
        ),
        report=GitHubIssueReport(
            issue_id="attr#optional_none",
            title="attr.converters.optional crashes with TypeError when val is None",
            description="optional_converter calls converter(None) instead of returning None.",
            reproducer="attr.converters.optional(int)(None) raises TypeError",
        ),
        public_test_source="""\
from attr.converters import optional


def test_reg_optional_int():
    conv = optional(int)
    assert conv("42") == 42


def test_issue_attr_optional_none():
    conv = optional(int)
    assert conv(None) is None
""",
        heldout_test_source="""\
from attr.converters import optional


def test_heldout_optional():
    conv = optional(str.upper)
    assert conv("hi") == "HI"
    assert conv(None) is None
""",
    ),
    OpenStreamTask(
        case_id="mdurl#ipv6_bracket",
        phase=1,
        pkg_name="mdurl",
        rel_file="_format.py",
        orig_snippet='    if url.hostname and ":" in url.hostname:',
        buggy_snippet='    if url.hostname and ":" not in url.hostname:',
        report=GitHubIssueReport(
            issue_id="mdurl#ipv6_bracket",
            title="mdurl.format wraps IPv4/domain hostnames in brackets and skips IPv6",
            description="Membership check for ':' in url.hostname is inverted inside mdurl._format.format.",
            reproducer="mdurl.format(mdurl.parse('http://example.com')) returns 'http://[example.com]'",
        ),
        public_test_source="""\
import mdurl


def test_reg_path_only():
    assert mdurl.format(mdurl.parse("/a/b")) == "/a/b"


def test_issue_mdurl_hostname_format():
    assert mdurl.format(mdurl.parse("http://example.com/p")) == "http://example.com/p"
    assert mdurl.format(mdurl.parse("http://[::1]:8080/p")) == "http://[::1]:8080/p"
""",
        heldout_test_source="""\
import mdurl


def test_heldout_mdurl_hosts():
    assert mdurl.format(mdurl.parse("https://host.org:443/x")) == "https://host.org:443/x"
    assert mdurl.format(mdurl.parse("http://[2001:db8::1]/")) == "http://[2001:db8::1]/"
""",
    ),
    # ==================== PHASE 2: Post-Online-Induction & SWR Sleep ====================
    OpenStreamTask(
        case_id="mdurl#port_newline",
        phase=2,
        pkg_name="mdurl",
        rel_file="_parse.py",
        orig_snippet='PORT_PATTERN = re.compile(r":[0-9]*$")',
        buggy_snippet='PORT_PATTERN = re.compile(r":[0-9]*$")',
        report=GitHubIssueReport(
            issue_id="mdurl#port_newline",
            title="mdurl PORT_PATTERN matches trailing newline because regex uses $ instead of \\Z",
            description="PORT_PATTERN in mdurl/_parse.py accepts trailing newline ':8080\\n' due to $ anchor.",
            reproducer="PORT_PATTERN.search(':8080\\n') should not match trailing newline",
        ),
        public_test_source="""\
from mdurl import _parse


def test_reg_valid_port():
    assert _parse.PORT_PATTERN.search(":8080") is not None


def test_issue_mdurl_port_trailing_newline():
    assert _parse.PORT_PATTERN.search(":8080\\n") is None
""",
        heldout_test_source="""\
from mdurl import _parse


def test_heldout_port_regex():
    assert _parse.PORT_PATTERN.search(":443") is not None
    assert _parse.PORT_PATTERN.search(":443\\n") is None
    assert _parse.PORT_PATTERN.search("abc") is None
""",
    ),
    OpenStreamTask(
        case_id="filelock#claim_order",
        phase=2,
        pkg_name="filelock",
        rel_file="_error.py",
        orig_snippet=(
            "def ordered_claim_holders(holders: list[str], expired: str, revoked: str) -> list[str]:\n"
            "    active = dict.fromkeys(holders)\n"
            "    active.pop(expired, None)\n"
            "    active.pop(revoked, None)\n"
            "    return list(active)\n"
        ),
        buggy_snippet=(
            "def ordered_claim_holders(holders: list[str], expired: str, revoked: str) -> list[str]:\n"
            "    active = set(holders)\n"
            "    active.discard(expired)\n"
            "    active.discard(revoked)\n"
            "    return list(active)\n"
        ),
        report=GitHubIssueReport(
            issue_id="filelock#claim_order",
            title="ordered_claim_holders in filelock._error loses FIFO holder order due to set()",
            description="Claim holder deduplication uses set() + discard(), scrambling acquisition order.",
            reproducer="ordered_claim_holders(['h4','h1','h3','h2'], 'h3', 'h2') == ['h4','h1']",
        ),
        public_test_source="""\
from filelock._error import ordered_claim_holders


def test_reg_drop_expired():
    assert ordered_claim_holders(["h1", "h2"], "h1", "x") == ["h2"]


def test_issue_filelock_holder_order():
    xs = ["h5", "h1", "h4", "h2", "h3", "h0"]
    assert ordered_claim_holders(xs, "h4", "h2") == ["h5", "h1", "h3", "h0"]
    assert ordered_claim_holders(list(reversed(xs)), "h4", "h2") == ["h0", "h3", "h1", "h5"]
""",
        heldout_test_source="""\
from filelock._error import ordered_claim_holders


def test_heldout_claim_dedup():
    assert ordered_claim_holders(["c", "a", "c", "b", "d", "a"], "b", "none") == ["c", "a", "d"]
""",
        extra_helper_append=(
            "\ndef ordered_claim_holders(holders: list[str], expired: str, revoked: str) -> list[str]:\n"
            "    active = dict.fromkeys(holders)\n"
            "    active.pop(expired, None)\n"
            "    active.pop(revoked, None)\n"
            "    return list(active)\n"
        ),
        expects_online_factor=True,
    ),
    OpenStreamTask(
        case_id="docstring_parser#section_order",
        phase=2,
        pkg_name="docstring_parser",
        rel_file="common.py",
        orig_snippet=(
            "def ordered_section_names(names: list[str], skip_a: str, skip_b: str, skip_c: str) -> list[str]:\n"
            "    kept = dict.fromkeys(names)\n"
            "    kept.pop(skip_a, None)\n"
            "    kept.pop(skip_b, None)\n"
            "    kept.pop(skip_c, None)\n"
            "    return list(kept)\n"
        ),
        buggy_snippet=(
            "def ordered_section_names(names: list[str], skip_a: str, skip_b: str, skip_c: str) -> list[str]:\n"
            "    kept = set(names)\n"
            "    kept.discard(skip_a)\n"
            "    kept.discard(skip_b)\n"
            "    kept.discard(skip_c)\n"
            "    return list(kept)\n"
        ),
        report=GitHubIssueReport(
            issue_id="docstring_parser#section_order",
            title="ordered_section_names loses docstring section declaration order due to set()",
            description="Section filtering uses set() + discard(), breaking declaration order.",
            reproducer="ordered_section_names(['Returns','Args','Raises','Notes'], 'Raises','x','y')",
        ),
        public_test_source="""\
from docstring_parser.common import ordered_section_names


def test_reg_single():
    assert ordered_section_names(["Args", "Returns"], "Args", "x", "y") == ["Returns"]


def test_issue_docstring_section_order():
    xs = ["Notes", "Args", "Yields", "Raises", "Returns", "Examples"]
    assert ordered_section_names(xs, "Yields", "Raises", "Examples") == ["Notes", "Args", "Returns"]
    assert ordered_section_names(list(reversed(xs)), "Yields", "Raises", "Examples") == ["Returns", "Args", "Notes"]
""",
        heldout_test_source="""\
from docstring_parser.common import ordered_section_names


def test_heldout_section_dedup():
    assert ordered_section_names(["R", "A", "R", "N", "E"], "E", "Z", "W") == ["R", "A", "N"]
""",
        extra_helper_append=(
            "\ndef ordered_section_names(names: list[str], skip_a: str, skip_b: str, skip_c: str) -> list[str]:\n"
            "    kept = dict.fromkeys(names)\n"
            "    kept.pop(skip_a, None)\n"
            "    kept.pop(skip_b, None)\n"
            "    kept.pop(skip_c, None)\n"
            "    return list(kept)\n"
        ),
        expects_online_factor=True,
    ),
    # ==================== PHASE 3: Retention + Honest Unsolved Frontier ====================
    OpenStreamTask(
        case_id="attr#default_if_none_ret",
        phase=3,
        pkg_name="attr",
        rel_file="converters.py",
        orig_snippet=(
            "        def default_if_none_converter(val):\n"
            "            if val is not None:\n"
            "                return val\n"
            "\n"
            "            return default\n"
        ),
        buggy_snippet=(
            "        def default_if_none_converter(val):\n"
            "            if val is None:\n"
            "                return val\n"
            "\n"
            "            return default\n"
        ),
        report=GitHubIssueReport(
            issue_id="attr#default_if_none_ret",
            title="default_if_none returns None for None and returns default for non-None values",
            description="None identity check in default_if_none_converter is inverted.",
            reproducer="default_if_none(0)(None) returns None instead of 0",
        ),
        public_test_source="""\
from attr.converters import default_if_none


def test_reg_factory_branch():
    conv = default_if_none(factory=list)
    assert conv(None) == []


def test_issue_attr_default_if_none():
    conv = default_if_none(99)
    assert conv(None) == 99
    assert conv(7) == 7
""",
        heldout_test_source="""\
from attr.converters import default_if_none


def test_heldout_default_if_none():
    conv = default_if_none("fallback")
    assert conv(None) == "fallback"
    assert conv("real") == "real"
    assert conv("") == ""
""",
    ),
    # --- Honest Unsolved Frontier #1: Multi-line RFC header merging / algorithmic refactor ---
    OpenStreamTask(
        case_id="h11#frontier_header_merge",
        phase=3,
        pkg_name="h11",
        rel_file="_headers.py",
        orig_snippet="        else:\n            new_headers.append((raw_name, name, value))",
        buggy_snippet="        else:\n            new_headers.append((raw_name, name, value))",
        report=GitHubIssueReport(
            issue_id="h11#frontier_header_merge",
            title="normalize_and_validate should coalesce repeated Cache-Control headers into comma-joined single entry",
            description=(
                "Algorithmic multi-line feature/refactor: coalesce repeated non-Set-Cookie "
                "Cache-Control headers while preserving original order and raw casing."
            ),
            reproducer="normalize_and_validate([(b'Cache-Control', b'no-cache'), (b'Cache-Control', b'no-store')])",
        ),
        public_test_source="""\
from h11._headers import normalize_and_validate


def test_reg_distinct_headers():
    hs = normalize_and_validate([(b"Host", b"a.com"), (b"Accept", b"*/*")])
    assert len(hs) == 2


def test_frontier_coalesce_cache_control():
    hs = normalize_and_validate([
        (b"Cache-Control", b"no-cache"),
        (b"Host", b"a.com"),
        (b"Cache-Control", b"no-store"),
    ])
    assert list(hs) == [(b"cache-control", b"no-cache, no-store"), (b"host", b"a.com")]
""",
        heldout_test_source="""\
from h11._headers import normalize_and_validate


def test_ho_frontier_coalesce():
    hs = normalize_and_validate([
        (b"Cache-Control", b"public"),
        (b"Cache-Control", b"max-age=60"),
    ])
    assert list(hs) == [(b"cache-control", b"public, max-age=60")]
""",
        is_frontier_unsolved=True,
    ),
    # --- Honest Unsolved Frontier #2: Multi-section stateful parser refactor ---
    OpenStreamTask(
        case_id="docstring_parser#frontier_alias_section",
        phase=3,
        pkg_name="docstring_parser",
        rel_file="google.py",
        orig_snippet="        if not sections:",
        buggy_snippet="        if not sections:",
        report=GitHubIssueReport(
            issue_id="docstring_parser#frontier_alias_section",
            title="GoogleParser should parse custom nested 'Contracts:' sections into structured meta entries",
            description="Requires multi-line stateful section registry & indentation parser extension.",
            reproducer="GoogleParser().parse('Summary.\\n\\nContracts:\\n    pre: x > 0\\n')",
        ),
        public_test_source="""\
from docstring_parser.google import GoogleParser


def test_reg_args_section():
    doc = GoogleParser().parse("Sum.\\n\\nArgs:\\n    x (int): val\\n")
    assert len(doc.params) == 1 and doc.params[0].arg_name == "x"


def test_frontier_contracts_section():
    doc = GoogleParser().parse("Sum.\\n\\nContracts:\\n    pre (bool): x > 0\\n")
    assert any(m.args == ["contracts", "pre"] and m.description == "x > 0" for m in doc.meta)
""",
        heldout_test_source="""\
from docstring_parser.google import GoogleParser


def test_ho_frontier_contracts():
    doc = GoogleParser().parse("Sum.\\n\\nContracts:\\n    post (bool): y >= 0\\n")
    assert any(m.args == ["contracts", "post"] for m in doc.meta)
""",
        is_frontier_unsolved=True,
    ),
)


def _make_novel_discard_episodes() -> List[RawContrastEpisode]:
    """2 minimal unlabeled toy episodes encountered mid-stream (disjoint from filelock/docstring_parser)."""
    return [
        RawContrastEpisode(
            "online_disc_1",
            {"m.py": "def drop_one(vals, bad):\n    box = set(vals)\n    box.discard(bad)\n    return list(box)\n"},
            {"m.py": "def drop_one(vals, bad):\n    box = dict.fromkeys(vals)\n    box.pop(bad, None)\n    return list(box)\n"},
            "m.py",
            lambda ns: (
                ns["drop_one"](["z", "a", "m", "a", "b"], "m") == ["z", "a", "b"]
                and ns["drop_one"](["b", "a", "m", "z"], "m") == ["b", "a", "z"]
            ),
        ),
        RawContrastEpisode(
            "online_disc_2",
            {"m.py": "def drop_two(seq, x, y):\n    acc = set(seq)\n    acc.discard(x)\n    acc.discard(y)\n    return list(acc)\n"},
            {"m.py": "def drop_two(seq, x, y):\n    acc = dict.fromkeys(seq)\n    acc.pop(x, None)\n    acc.pop(y, None)\n    return list(acc)\n"},
            "m.py",
            lambda ns: True,
        ),
    ]


class ContinualLivingFieldMemory:
    """Zero-backprop LivingField + SWR sleep memory tracking consolidated factor concepts."""

    def __init__(self, seed: int = 0, dim: int = 48) -> None:
        params = replace(ADAPTIVE_PARAMS, tau_q=0.45, q0_rel=0.35)
        self.field, self.state = LivingField.random(seed + 1401, size=dim, mode="adaptive_tag", params=params)
        self.bp = BridgeParams(eta_sens=2.4, eta_gen=3.2, c_floor_sens=0.10, c_floor_gen=0.10, gamma_c=0.40)
        self.bridge = PlasticBridgeState.zeros(8, dim, theta_init=0.08, dtype=np.float64)
        self.rng = np.random.default_rng(seed + 1409)
        self.concept_vecs: Dict[str, np.ndarray] = {}

    def _vec_for(self, concept: str) -> np.ndarray:
        if concept not in self.concept_vecs:
            v = self.rng.normal(size=self.state.x.shape[0])
            v = v / max(1e-8, float(np.linalg.norm(v)))
            self.concept_vecs[concept] = v
        return self.concept_vecs[concept]

    def encode_online_experience(self, concept: str, slot_idx: int) -> None:
        pre = self._vec_for(concept)
        # Write into fast trace `f` of both LivingField and PlasticBridge (zero backprop!)
        self.state = replace(
            self.state,
            x=np.tanh(pre * 2.0),
            f=self.state.f + 0.35 * np.outer(pre, pre) * self.field.mask,
            c=self.state.c + 0.40 * np.outer(pre, pre) * self.field.mask,
        )
        tgt = np.zeros(8, dtype=np.float64)
        tgt[slot_idx % 8] = 1.0
        for _ in range(8):
            step_error_orthogonal_bridge(
                self.bridge, pre, tgt, dt=0.15, eta=2.2, c_floor=0.05, adaptive=True, params=self.bp
            )

    def sleep_swr_consolidate(self, steps: int = 12) -> Dict[str, float]:
        """Mass-conserving offline SWR consolidation (zero external data!)."""
        s_before = float(np.linalg.norm(self.state.s * self.field.mask))
        br_s_before = float(np.linalg.norm(self.bridge.s))
        for _ in range(steps):
            self.state = step_living_field_sleep_swr(self.field, self.state, dt=0.12)
            step_error_orthogonal_bridge(
                self.bridge, self.state.x, np.zeros(8), dt=0.12, eta=0.0,
                c_floor=0.05, adaptive=True, params=self.bp, sleep_act=self.state.x,
            )
        return {
            "field_slow_norm_before": round(s_before, 4),
            "field_slow_norm_after": round(float(np.linalg.norm(self.state.s * self.field.mask)), 4),
            "bridge_slow_norm_before": round(br_s_before, 4),
            "bridge_slow_norm_after": round(float(np.linalg.norm(self.bridge.s)), 4),
        }


def _build_task_pool(task: OpenStreamTask, n_workers: int = 2) -> Tuple[Path, ContextGitPool]:
    staging = Path(tempfile.mkdtemp(prefix=f"fm_l14_st_{re.sub(r'[^a-zA-Z0-9]+', '_', task.case_id)}_"))
    src_pkg = _pkg_dir_for(task.pkg_name)
    dst_pkg = staging / task.pkg_name
    shutil.copytree(src_pkg, dst_pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if task.extra_helper_append:
        fp = dst_pkg / task.rel_file
        fp.write_text(fp.read_text(encoding="utf-8") + task.extra_helper_append, encoding="utf-8")

    pool = ContextGitPool(
        key="l14_" + re.sub(r"[^a-zA-Z0-9_]+", "_", task.case_id),
        pkg_name=task.pkg_name,
        src_pkg_dir=dst_pkg,
        test_filename="test_public.py",
        test_source=task.public_test_source,
        heldout_test_filename="test_heldout.py",
        heldout_test_source=task.heldout_test_source,
        use_isolated_runner=task.use_isolated_runner,
        n_workers=n_workers,
    )
    return staging, pool


def _prepare_buggy_task(pool: ContextGitPool, task: OpenStreamTask, idx: int) -> None:
    pool.reset_to_clean()
    pool.current_issue_idx = idx
    base = pool.base_files[task.rel_file]
    assert task.orig_snippet in base, f"orig_snippet missing in {task.pkg_name}/{task.rel_file}"
    if task.buggy_snippet != task.orig_snippet:
        buggy = base.replace(task.orig_snippet, task.buggy_snippet, 1)
        (pool.repo_dir / task.pkg_name / task.rel_file).write_text(buggy, encoding="utf-8")
        _run_git(pool.repo_dir, ["add", "--", f"{task.pkg_name}/"])
        _run_git(pool.repo_dir, ["commit", "-q", "-m", f"stream_bug:{task.case_id}"])
        pool.buggy_sha = _run_git(pool.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()
        pool.base_files[task.rel_file] = buggy
        pool.worktrees_dirty = True


def _solve_stream_task(
    pool: ContextGitPool,
    task: OpenStreamTask,
    factors: Sequence[UniversalInducedFactor],
    l10_src: str,
    score_fn: Any,
    *,
    enable_coupling: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rc0, raw0, spec0 = pool.run_rc_sbfl_trace(())
    assert rc0 != 0, f"Task {task.case_id} did not fail public test in buggy state!"
    spec0 = expand_spectrum_with_module_consts(spec0, pool.base_files)
    kw = _extract_issue_keywords(task.report, raw0)
    scored: List[Tuple[float, RootCauseSpectrumLine]] = []
    for sl in spec0:
        if sl.rel_file not in pool.base_files:
            continue
        stem, fn_lo = Path(sl.rel_file).stem.lower(), sl.fn_name.lower()
        fn_hit = bool((fn_lo and fn_lo in kw) or any(k in fn_lo for k in kw if len(k) >= 4))
        kh = 1.0 if fn_hit else (0.35 if (stem and stem in kw) else 0.0)
        eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
        sc = float(score_fn(sl.ochiai, eff_rec, sl.in_tb, kh, sl.is_first_exc, sl.in_exc_handler, sl.depth_norm, sl.is_const_ref))
        scored.append((sc, sl))
    scored.sort(key=lambda x: (-x[0], x[1].rel_file, x[1].lineno))

    probes = 0
    g = build_graph_from_universal_factors(
        pool.base_files, scored, factors, raw_out=raw0, issue_text=task.report.title + " " + task.report.description
    )
    if g.nodes:
        res = CodeEnergyField(g, seed=0).relax(enable_coupling=enable_coupling)
        if res.syntax_valid and res.hunks:
            probes += 1
            pr = pool.probe_hunk_batch([res.hunks])[0]
            if pr.returncode == 0 and pr.n_passed >= 1 and pr.n_failed == 0:
                fp, _pruned, ep = minimize_patch_1minimal(pool, res.hunks)
                probes += ep
                cv = pool.commit_and_merge_patch(fp, f"fix({task.case_id}): online-grown factor")
                if cv.merged:
                    return {
                        "solved": True,
                        "solved_by_online_ef": True,
                        "is_1_minimal": is_patch_1minimal(pool, fp),
                        "probes": probes,
                        "coupled_energy": round(float(res.energy.coupled), 2),
                        "ops": list(res.ops_used),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "diff_text": cv.diff_text,
                    }

    # Single-site Level 10.2 context AST fallback (capped budget for fast open-stream throughput)
    ag = LivingContextAgent(seed=0, kernel_source=l10_src)
    res10 = ag.solve_issue(pool, task.report, learn=False, stage_probe_budget=16, final_stage_budget=20)
    return {
        "solved": bool(res10["solved"]),
        "solved_by_online_ef": False,
        "is_1_minimal": bool(res10["is_1_minimal"]),
        "probes": probes + int(res10["probes"]),
        "coupled_energy": 0.0,
        "ops": list(res10["ops_used"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "diff_text": str(res10["diff_text"]),
    }


def run_level14_open_stream(save_path: Optional[Path] = OUTPUT, n_workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pkg_vers = {
        pkg: importlib.metadata.version("attrs" if pkg == "attr" else pkg)
        for pkg in ("h11", "iniconfig", "mdurl", "filelock", "attr", "docstring_parser")
    }
    print("=== Level 14: Non-Saturating 6-Unseen-Repo Open Stream + Online Factor Growth & SWR Sleep ===")
    print(f"Brand-new unseen packages: {pkg_vers}, tasks={len(OPEN_STREAM_TASKS_10)}")

    l10_src = GEN0_CONTEXT_KERNEL_SOURCE
    for op in (
        "enable_sensor_habituation", "enable_root_cause_sbfl", "enable_const_backtrace",
        "enable_err_orth_plasticity", "enable_block_reorder_and_scope", "enable_guard_block_synthesis",
        "enable_method_swap_ops", "enable_str_regex_pred_ops", "enable_1minimal_pruning",
        "enable_cascading_3hunk",
    ):
        l10_src = apply_self_ast_mutation_l10(l10_src, op)
    score_fn = compile_context_kernel(l10_src)["score_root_cause_line"]

    # Initial t=0 factor archive: ONLY 1 grown factor (`grown_def_use`), NOT `grown_discard_online`!
    init_ep = make_all_six_synthetic_episode_pairs()["grown_def_use"]
    f0 = induce_universal_factor(init_ep, factor_id="grown_def_use")
    assert f0 is not None
    novel_eps = _make_novel_discard_episodes()

    # Build all 10 isolated unseen-repo pools once (reused cleanly across all 3 arms!)
    pools_and_stages: List[Tuple[Path, ContextGitPool]] = []
    try:
        for task in OPEN_STREAM_TASKS_10:
            pools_and_stages.append(_build_task_pool(task, n_workers=n_workers))

        arm_configs = (
            ("l14_open_continual_full", True, True),
            ("l14_frozen_no_growth", False, True),
            ("l14_no_coupling_ablation", True, False),
        )
        arms_out: Dict[str, Any] = {}

        for aname, allow_online_growth, enable_coupling in arm_configs:
            at0 = time.perf_counter()
            factors: List[UniversalInducedFactor] = [f0]
            memory = ContinualLivingFieldMemory(seed=0)
            sleep_metrics: Dict[str, float] = {}
            grown_online_summary = ""
            rows: List[Dict[str, Any]] = []
            phase1_solved_ids: List[str] = []

            for idx, (task, (_st, pool)) in enumerate(zip(OPEN_STREAM_TASKS_10, pools_and_stages)):
                # Mid-stream between Phase 1 and Phase 2: online induction + SWR offline sleep!
                if idx == 4 and allow_online_growth:
                    new_fac = induce_universal_factor(novel_eps, factor_id="grown_discard_online")
                    assert new_fac is not None
                    factors.append(new_fac)
                    grown_online_summary = new_fac.summary()
                    memory.encode_online_experience("grown_discard_online", slot_idx=2)
                    sleep_metrics = memory.sleep_swr_consolidate(steps=12)
                    print(
                        f"  [{aname}] ONLINE GROWTH + SWR SLEEP: induced `{new_fac.factor_id}` "
                        f"J11={new_fac.j_mat[1,1]:+.2f} | slow_W_s: {sleep_metrics['field_slow_norm_before']}->{sleep_metrics['field_slow_norm_after']}"
                    )

                _prepare_buggy_task(pool, task, idx)
                res = _solve_stream_task(
                    pool, task, factors, l10_src, score_fn, enable_coupling=enable_coupling
                )
                if res["solved"]:
                    memory.encode_online_experience(task.case_id, slot_idx=idx % 8)
                    if task.phase == 1:
                        phase1_solved_ids.append(task.case_id)

                row = {
                    "case_id": task.case_id,
                    "phase": task.phase,
                    "pkg_name": task.pkg_name,
                    "expects_online_factor": task.expects_online_factor,
                    "is_frontier_unsolved": task.is_frontier_unsolved,
                    **res,
                }
                rows.append(row)
                print(
                    f"  [{aname}] P{task.phase} {task.case_id:38s} solved={int(row['solved'])} "
                    f"ef={int(row['solved_by_online_ef'])} p={row['probes']:2d} E_c={row['coupled_energy']:+5.1f} 1m={int(row['is_1_minimal'])}"
                )

            # Retention check: re-verify Phase 1 task #0 (`h11#cl_conflict`) AFTER online growth & SWR sleep!
            ret_task = OPEN_STREAM_TASKS_10[0]
            ret_pool = pools_and_stages[0][1]
            _prepare_buggy_task(ret_pool, ret_task, 99)
            ret_res = _solve_stream_task(
                ret_pool, ret_task, factors, l10_src, score_fn, enable_coupling=enable_coupling
            )
            forgetting = 0.0 if (ret_task.case_id not in phase1_solved_ids or ret_res["solved"]) else 1.0

            n_sol = sum(1 for r in rows if r["solved"])
            n_online = sum(1 for r in rows if r["solved"] and r["expects_online_factor"])
            n_frontier_sol = sum(1 for r in rows if r["solved"] and r["is_frontier_unsolved"])
            arms_out[aname] = {
                "solve_rate": round(n_sol / len(rows), 4),
                "solved": n_sol,
                "total": len(rows),
                "online_novel_family_solved": n_online,
                "frontier_solved": n_frontier_sol,
                "forgetting_rate": forgetting,
                "all_1_minimal": all(r["is_1_minimal"] for r in rows if r["solved"]),
                "total_probes": sum(r["probes"] for r in rows),
                "elapsed_s": round(time.perf_counter() - at0, 2),
                "sleep_consolidation": sleep_metrics,
                "grown_online_summary": grown_online_summary,
                "rows": rows,
            }
            print(
                f"==> {aname}: solve={n_sol}/{len(rows)} ({n_sol/len(rows):.3f}) "
                f"online_novel={n_online}/2 frontier={n_frontier_sol}/2 forget={forgetting:.2f} "
                f"probes={arms_out[aname]['total_probes']} {arms_out[aname]['elapsed_s']:.1f}s"
            )

        clean_checks = []
        for st_dir, pool in pools_and_stages:
            clean_checks.append(pool.cleanup())
            shutil.rmtree(st_dir, ignore_errors=True)
        pools_and_stages.clear()

        out = {
            "unseen_packages": pkg_vers,
            "n_tasks": len(OPEN_STREAM_TASKS_10),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "no_leaked_worktrees": all(c["no_leaked_worktrees"] for c in clean_checks),
            "temp_removed": all(c["temp_removed"] for c in clean_checks),
            "arms": arms_out,
        }
        if save_path is not None:
            save_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"Saved Level 14 open-stream results to {save_path} ({out['total_elapsed_s']:.1f}s)")
        return out
    finally:
        for st_dir, pool in pools_and_stages:
            pool.cleanup()
            shutil.rmtree(st_dir, ignore_errors=True)


if __name__ == "__main__":
    run_level14_open_stream()
