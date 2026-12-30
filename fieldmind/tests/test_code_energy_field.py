"""Unit & physics phase-transition tests for Level 11 CodeEnergyField + AST/DFG graph builder."""

from __future__ import annotations

import textwrap

import numpy as np

from fieldmind.code_energy_field import (
    CodeEnergyField,
    FieldHyperParams,
    build_program_dependence_graph,
)
from fieldmind.living_git_context_ast_sandbox import RootCauseSpectrumLine
from fieldmind.living_git_issue_sandbox import apply_surgical_hunks


def _exec_patched(base_src: str, hunks) -> dict:
    spans = [(h.start_b, h.end_b, h.replacement) for h in hunks]
    patched = apply_surgical_hunks(base_src, spans)
    assert patched is not None, "apply_surgical_hunks returned None"
    ns: dict = {}
    exec(compile(patched, "<patched>", "exec"), ns)
    ns["__patched_source__"] = patched
    return ns


def test_def_use_coupled_phase_transition_vs_uncoupled() -> None:
    """Prove 3-node DEF_USE cluster co-relaxes coherently with J!=0 and fails to co-relax when J=0."""
    src = textwrap.dedent(
        """\
        def ordered_unique_drop(items, drop_a, drop_b):
            keep = set(items)
            keep.difference_update(drop_a)
            keep.difference_update(drop_b)
            return list(keep)
        """
    )
    sl = RootCauseSpectrumLine("mod.py", 2, "ordered_unique_drop", 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    graph = build_program_dependence_graph(
        {"mod.py": src},
        [(2.5, sl)],
        raw_out="AssertionError: assert ['b', 'a'] == ['a', 'b'] (declaration order not preserved)",
        issue_text="ordered_unique_drop loses sequence order due to set()",
        include_single_site_nodes=False,
    )
    ec = graph.edge_counts()
    assert len(graph.nodes) == 3, f"Expected 1 Def + 2 Use nodes, got {len(graph.nodes)}"
    assert ec.get("DEF_USE", 0) >= 2

    # 1. Coupled relaxation (J != 0): all 3 nodes co-relax together into (1, 1, 1)!
    field_coupled = CodeEnergyField(graph, seed=0)
    res_coupled = field_coupled.relax(enable_coupling=True, use_living_modulation=True)
    assert res_coupled.syntax_valid is True
    assert res_coupled.chosen_states == (1, 1, 1), f"Expected (1,1,1), got {res_coupled.chosen_states}"
    assert len(res_coupled.hunks) == 3
    assert res_coupled.energy.total < res_coupled.trajectory_energies[0]
    assert res_coupled.energy.coupled < 0.0

    # Execute materialized atomic 3-hunk patch: preserves order & deduplicates!
    ns = _exec_patched(src, res_coupled.hunks)
    fn = ns["ordered_unique_drop"]
    assert fn(["z", "a", "m", "a", "b", "k"], ["m"], ["b"]) == ["z", "a", "k"]
    assert fn(["k", "a", "z"], [], ["x"]) == ["k", "a", "z"]

    # 2. Uncoupled ablation (J == 0): identical drives & parsimony, NO DEF_USE coupling!
    field_uncoupled = CodeEnergyField(graph, seed=0)
    res_uncoupled = field_uncoupled.relax(enable_coupling=False, use_living_modulation=True)
    assert res_uncoupled.chosen_states != (1, 1, 1), (
        "Uncoupled field (J=0) should NOT solve coupled 3-node cluster without coupling!"
    )
    # If uncoupled produced a partial edit, executing it MUST fail (either wrong order or AttributeError/TypeError)
    if res_uncoupled.hunks:
        ns_u = _exec_patched(src, res_uncoupled.hunks)
        failed_or_wrong = False
        try:
            out_u = ns_u["ordered_unique_drop"](["z", "a", "m", "a", "b", "k"], ["m"], ["b"])
            if out_u != ["z", "a", "k"]:
                failed_or_wrong = True
        except (AttributeError, TypeError):
            failed_or_wrong = True
        assert failed_or_wrong is True


def test_all_four_coupled_structural_extractors_and_execution() -> None:
    """Verify CTRL_DEP, COMP_CHAIN, and API_DUAL coupled energy relaxations materialize working fixes."""
    # --- A. CTRL_DEP: Delimiter-idempotence guard ---
    src_ctrl = textwrap.dedent(
        """\
        def format_tag(raw, required, deprecated=False):
            val = raw
            if deprecated:
                val += "!"
            if not required:
                val = f"[{val}]"
            return val
        """
    )
    sl_c = RootCauseSpectrumLine("fmt.py", 5, "format_tag", 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    g_ctrl = build_program_dependence_graph(
        {"fmt.py": src_ctrl},
        [(2.4, sl_c)],
        raw_out="AssertionError: assert '[[a|b]]' == '[a|b]'",
        issue_text="optional bracketed metavar gets double-wrapped",
        include_single_site_nodes=False,
    )
    assert g_ctrl.edge_counts().get("CTRL_DEP", 0) == 1
    res_c = CodeEnergyField(g_ctrl, seed=1).relax(enable_coupling=True)
    assert res_c.syntax_valid is True and len(res_c.hunks) == 1
    fn_c = _exec_patched(src_ctrl, res_c.hunks)["format_tag"]
    assert fn_c("[a|b]", required=False) == "[a|b]"
    assert fn_c("[a|b]", required=False, deprecated=True) == "[a|b]!"
    assert fn_c("TEXT", required=False) == "[TEXT]"
    assert fn_c("TEXT", required=True) == "TEXT"

    # --- B. COMP_CHAIN: Nested comprehension AttributeError guard-lifting ---
    src_comp = textwrap.dedent(
        """\
        class DataNode:
            def __init__(self, text):
                self.text = text

        class GroupNode:
            def __init__(self, items):
                self.items = items

        class OtherNode:
            pass

        def check_only_spaces(body):
            if not all(
                isinstance(ch, DataNode) and ch.text.isspace()
                for grp in body
                for ch in grp.items
            ):
                raise ValueError("invalid body")
            return True
        """
    )
    sl_m = RootCauseSpectrumLine("chk.py", 15, "check_only_spaces", 1, 0, 1, 1, 1.0, 0.9, 1.0, 1.0, 0.0, 0.8, 0.0)
    g_comp = build_program_dependence_graph(
        {"chk.py": src_comp},
        [(2.8, sl_m)],
        raw_out="AttributeError: 'OtherNode' object has no attribute 'items'",
        issue_text="check_only_spaces crashes with AttributeError on non-GroupNode",
        include_single_site_nodes=False,
    )
    assert g_comp.edge_counts().get("COMP_CHAIN", 0) == 1
    res_m = CodeEnergyField(g_comp, seed=2).relax(enable_coupling=True)
    assert res_m.syntax_valid is True and len(res_m.hunks) == 1
    ns_m = _exec_patched(src_comp, res_m.hunks)
    fn_m = ns_m["check_only_spaces"]
    assert fn_m([]) is True
    assert fn_m([ns_m["GroupNode"]([ns_m["DataNode"]("   ")])]) is True
    for bad in ([ns_m["OtherNode"]()], [ns_m["GroupNode"]([ns_m["DataNode"]("abc")])]):
        raised = False
        try:
            fn_m(bad)
        except ValueError:
            raised = True
        assert raised is True

    # --- C. API_DUAL: Inverse round-trip canonical guard ---
    src_api = textwrap.dedent(
        """\
        class CodecError(ValueError):
            pass

        def _encode_tok(s):
            return s.lower().encode("ascii")

        def _decode_tok(b):
            return b.decode("ascii").lower()

        def parse_wire(raw):
            if not raw:
                raise CodecError("empty")
            val = _decode_tok(raw)
            return val
        """
    )
    sl_a = RootCauseSpectrumLine("cod.py", 13, "parse_wire", 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    g_api = build_program_dependence_graph(
        {"cod.py": src_api},
        [(2.5, sl_a)],
        raw_out="Failed: DID NOT RAISE <class 'CodecError'>",
        issue_text="parse_wire accepts non-canonical uppercase wire bytes",
        include_single_site_nodes=False,
    )
    assert g_api.edge_counts().get("API_DUAL", 0) == 1
    res_a = CodeEnergyField(g_api, seed=3).relax(enable_coupling=True)
    assert res_a.syntax_valid is True and len(res_a.hunks) == 1
    ns_a = _exec_patched(src_api, res_a.hunks)
    assert ns_a["parse_wire"](b"abc") == "abc"
    raised_a = False
    try:
        ns_a["parse_wire"](b"ABC")
    except ns_a["CodecError"]:
        raised_a = True
    assert raised_a is True


def test_span_conflict_repulsion_fatigue_switching_and_living_plasticity() -> None:
    """Verify SPAN_CONFLICT blocks overlapping edits, fatigue switches basins, and LivingField bridge updates cleanly."""
    src = textwrap.dedent(
        """\
        def demo(items, drop, flag, text):
            keep = set(items)
            keep.difference_update(drop)
            if not flag:
                text = f"[{text}]"
            return list(keep), text
        """
    )
    sls = [
        (2.4, RootCauseSpectrumLine("m.py", 2, "demo", 1, 0, 1, 1, 1.0, 0.8, 0.0, 0.0, 0.0, 0.8, 0.0)),
        (2.2, RootCauseSpectrumLine("m.py", 4, "demo", 1, 0, 1, 1, 0.9, 0.7, 0.0, 0.0, 0.0, 0.7, 0.0)),
    ]
    graph = build_program_dependence_graph(
        {"m.py": src},
        sls,
        raw_out="AssertionError: order mismatch and [[x]] double bracket",
        issue_text="order and bracket wrap issue",
        include_single_site_nodes=True,
    )
    assert graph.edge_counts().get("SPAN_CONFLICT", 0) >= 1

    ef = CodeEnergyField(graph, seed=7)
    attractors = ef.sample_attractors(max_attractors=4, enable_coupling=True, use_living_modulation=True)
    assert len(attractors) >= 2, f"Expected fatigue switching to yield >=2 distinct attractors, got {len(attractors)}"

    for att in attractors:
        assert att.syntax_valid is True
        # Strictly zero overlapping byte spans among active hunks in any settled attractor
        by_file: dict = {}
        for h in att.hunks:
            by_file.setdefault(h.rel_file, []).append((h.start_b, h.end_b))
        for spans in by_file.values():
            spans.sort()
            for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
                assert e0 <= s1, f"SPAN_CONFLICT violated: {(s0, e0)} overlaps {(s1, e1)}"

    # Zero-backprop LivingField error-orthogonal plasticity shifts role modulation toward solved role
    mod_before = ef.settle_living_modulation().copy()
    for _ in range(5):
        ef.update_role_plasticity(["dfg_ordered_container"], lr=0.20)
    mod_after = ef.settle_living_modulation()
    assert not np.allclose(mod_before, mod_after)
    assert float(mod_after[3]) > float(mod_before[3]), "Role modulation for dfg_ordered_container should increase"


def test_cross_object_obj_rel_and_bimap_phase_transitions() -> None:
    """Verify OBJ_REL_FILTER and BI_MAP_INVARIANT cross-object couplings co-relax with J!=0 and fail with J==0."""
    # --- A. OBJ_REL_FILTER across two separate modules ---
    entry_mod = textwrap.dedent(
        """\
        class Binding:
            def __init__(self, handler, alias):
                self.handler = handler
                self.alias = alias

        class Dispatcher:
            def __init__(self, bindings):
                self._bindings: list[Binding] = list(bindings)
        """
    )
    mgr_mod = textwrap.dedent(
        """\
        class Router:
            def __init__(self, table):
                self.table = table

            def exclude_handlers(self, route, drop_handlers):
                disp: Dispatcher = self.table[route]
                dropped = {h for h in drop_handlers if hasattr(h, route)}
                return dropped
        """
    )
    sl_o = RootCauseSpectrumLine("mgr.py", 7, "exclude_handlers", 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    g_o = build_program_dependence_graph(
        {"types.py": entry_mod, "mgr.py": mgr_mod},
        [(2.5, sl_o)],
        raw_out="AssertionError: aliased handler not filtered",
        issue_text="exclude_handlers misses aliased handler via hasattr",
        include_single_site_nodes=False,
    )
    assert g_o.edge_counts().get("OBJ_REL_FILTER", 0) == 1
    rc_o = CodeEnergyField(g_o, seed=0).relax(enable_coupling=True)
    ru_o = CodeEnergyField(g_o, seed=0).relax(enable_coupling=False)
    assert rc_o.chosen_states == (1, 1) and len(rc_o.hunks) == 1 and rc_o.syntax_valid
    assert ru_o.chosen_states == (1, 0) and len(ru_o.hunks) == 0

    ns_o: dict = {}
    exec(compile(entry_mod, "<types>", "exec"), ns_o)
    patched_mgr = apply_surgical_hunks(mgr_mod, [(h.start_b, h.end_b, h.replacement) for h in rc_o.hunks])
    assert patched_mgr is not None
    exec(compile(patched_mgr, "<mgr>", "exec"), ns_o)
    h1, h2 = object(), object()
    disp = ns_o["Dispatcher"]([ns_o["Binding"](h1, "r1")])
    router = ns_o["Router"]({"r1": disp})
    assert router.exclude_handlers("r1", [h1, h2]) == {h1}

    # --- B. BI_MAP_INVARIANT dual optional-arg consistency guard ---
    src_b = textwrap.dedent(
        """\
        class Registry:
            def __init__(self):
                self._k2v = {}

            def add(self, obj, key):
                self._k2v[key] = obj

            def get_obj(self, key):
                return self._k2v.get(key)

            def get_key(self, obj):
                for k, v in self._k2v.items():
                    if v is obj:
                        return k
                return None

            def drop(self, obj=None, key=None):
                if key is None:
                    assert obj is not None
                    key = self.get_key(obj)
                    assert key is not None
                if obj is None:
                    obj = self.get_obj(key)
                    if obj is None:
                        return None
                del self._k2v[key]
                return obj
        """
    )
    sl_b = RootCauseSpectrumLine("reg.py", 22, "drop", 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    g_b = build_program_dependence_graph(
        {"reg.py": src_b},
        [(2.5, sl_b)],
        raw_out="AssertionError: expected ValueError when obj and key disagree",
        issue_text="drop silently corrupts registry when obj and key disagree",
        include_single_site_nodes=False,
    )
    assert g_b.edge_counts().get("BI_MAP_INVARIANT", 0) == 1
    rc_b = CodeEnergyField(g_b, seed=0).relax(enable_coupling=True)
    ru_b = CodeEnergyField(g_b, seed=0).relax(enable_coupling=False)
    assert rc_b.chosen_states == (1, 1) and len(rc_b.hunks) == 1 and rc_b.syntax_valid
    assert ru_b.chosen_states == (1, 0) and len(ru_b.hunks) == 0

    ns_b = _exec_patched(src_b, rc_b.hunks)
    reg = ns_b["Registry"]()
    o1, o2 = object(), object()
    reg.add(o1, "k1")
    reg.add(o2, "k2")
    raised = False
    try:
        reg.drop(obj=o1, key="k2")
    except ValueError:
        raised = True
    assert raised is True
    assert reg.drop(obj=o1, key="k1") is o1
    assert reg.drop(obj=o2) is o2

