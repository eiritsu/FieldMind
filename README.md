<div align="center">

# ⚡ FieldMind

### Non-Ordered Coupled Energy-Field Relaxation & Zero-Backpropagation Factor Induction for Autonomous Software Repair and Self-Bootstrapping

*面向自主软件修复与受控本体自举的非有序耦合能量场松弛与零反向传播因子诱导架构*

<p>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="Zero LLM" src="https://img.shields.io/badge/LLM-0%25%20(Zero%20LLM)-1D5B9B?style=flat-square" />
  <img alt="Zero Backprop" src="https://img.shields.io/badge/Backprop-0%25%20(Error--Orthogonal%20%2B%20SWR)-1F8A7C?style=flat-square" />
  <img alt="Meta-Gates" src="https://img.shields.io/badge/Safety%20Gates-OS%200o444%20%2F%20SHA--256-B8332A?style=flat-square" />
  <a href="docs/paper/fieldmind_iclr.tex"><img alt="ICLR Paper" src="https://img.shields.io/badge/Paper-ICLR%20LaTeX-6C5CE7?style=flat-square&logo=latex&logoColor=white" /></a>
</p>

<p>
  <img alt="Real GitHub PRs" src="https://img.shields.io/badge/Real%20GitHub%20PRs-15%2F15%20(100%25)-1D5B9B?style=flat-square" />
  <img alt="Coupling Causal Lift" src="https://img.shields.io/badge/Coupling%20Lift-%2B40.0%25%20%7C%202.95%C3%97%20Faster-2A9D8F?style=flat-square" />
  <img alt="Factor Induction" src="https://img.shields.io/badge/Factor%20Induction-6%2F6%20Zero--Shot%20(Zero--Hardcoding)-C96A14?style=flat-square" />
  <img alt="Self-Bootstrap" src="https://img.shields.io/badge/Self--Bootstrap-1.763%C3%97%20Verified%20Speedup-1F8A7C?style=flat-square" />
  <img alt="Open Stream" src="https://img.shields.io/badge/6--Repo%20Open%20Stream-5%2F10%20%7C%200.00%20Forgetting-36455A?style=flat-square" />
</p>

<p>
  <a href="#system-architecture"><strong>Architecture</strong></a> ·
  <a href="#key-experimental--ablation-results"><strong>Key Results</strong></a> ·
  <a href="#evolution-roadmap-levels-114"><strong>Roadmap</strong></a> ·
  <a href="#quickstart--reproduction"><strong>Quickstart</strong></a> ·
  <a href="docs/ARCHITECTURE.md"><strong>Spec</strong></a> ·
  <a href="docs/PAPER_DRAFT.md"><strong>Paper Draft</strong></a> ·
  <a href="#citation"><strong>Citation</strong></a>
</p>

</div>

---

## Why Non-Ordered Energy Fields?

Most autonomous coding agents serialize programs into 1D token streams and decode left-to-right via LLMs trained with global backpropagation. **FieldMind** explores a fundamentally different physical paradigm: **parallel non-ordered contradiction minimization** over typed Program Dependence Graphs (`AST + DFG + CFG + Cross-Class Type Graph`).

| Dimension | 1D Autoregressive LLM Agents | **FieldMind (Non-Ordered Energy Field)** |
| :--- | :--- | :--- |
| **Inference Mechanism** | Sequential left-to-right next-token prediction | Parallel continuous Potts / Hopfield annealing over coupled PDG nodes |
| **Multi-Site Coupled Bugs** | Greedy single-site edits break dependent callers (`AttributeError` / `TypeError`) | Symmetric coupling $J_{ij}$ snaps co-dependent AST sites together atomically |
| **Continual Learning** | Global backprop / fine-tuning risks catastrophic forgetting | Zero-backprop error-orthogonal bridge (`pre = x - W_s x`) + SWR sleep (`0.00` forgetting) |
| **Skill Acquisition** | Fixed weights or prompt-engineered heuristics | Extended Plotkin AST LGG + 4-corner contrastive physical probing (zero hand-written domain extractors) |
| **Self-Modification Safety** | Vulnerable to reward hacking or weakened assertions | OS `0o444`/`0o555` SHA-256 immutable gates + AST safety auditor + strict `1-minimal` pruning |

---

## System Architecture

<div align="center">
  <img src="docs/paper/figures/architecture.png" alt="FieldMind System Architecture" width="100%" />
</div>

<details>
<summary><strong>View Closed-Loop Execution Sequence (Mermaid Diagram)</strong></summary>

```mermaid
sequenceDiagram
    participant Repo as Isolated Git Worktree
    participant SBFL as Zero-EAFP Root-Cause SBFL
    participant UFI as Universal Factor Inductor
    participant CEF as CodeEnergyField + LivingField
    participant Gate as OS 0o444/0o555 SHA-256 Gate

    Repo->>SBFL: Execute public tests (PYTHONHASHSEED=0)
    SBFL-->>CEF: Ranked root-cause lines (File@3=1.0, Line@10=1.0)
    UFI-->>CEF: Machine-grown AST templates + symmetric J_induced
    CEF->>CEF: Parallel continuous relaxation (du/dt = -u + h + J*a + g_LF - I_fat)
    CEF->>Repo: Materialize atomic multi-hunk patch + 1-minimal pruning
    Repo->>Gate: Run public tests + locked held-out + audit_self_patch_safety
    alt Gate Passed
        Gate-->>Repo: Clean verified commit (git apply --check)
        Gate-->>CEF: Error-orthogonal bridge update + offline SWR sleep consolidation
    else Gate Failed
        Gate-->>CEF: Inject configurational fatigue I_fat -> escape basin
    end
```

</details>

---

## Key Experimental & Ablation Results

<div align="center">
  <img src="docs/paper/figures/ablation_comparison.png" alt="FieldMind 3-Panel Ablation Results" width="100%" />
</div>

### Summary of Verified Benchmarks (`PYTHONHASHSEED=0`, Zero Network, `TEMP_DIRS=CLEAN`)

| Experiment | Primary FieldMind System | Controlled Ablation / Baseline | Verified Causal Conclusion |
| :--- | :--- | :--- | :--- |
| **1. 15-Case Real GitHub PR External Blind** (`learn=False`, 5 OSS repos) | **`15/15 (1.000)`** · `6/6` coupled · `5/5` unseen repos · `97` probes · `48.71s` · `1-min=True` | Identical frozen kernel with $J_{ij} \equiv 0$: `9/15 (0.600)` · `0/6` coupled · `604` probes · `143.62s` | **`+40.0%` solve-rate lift, `6.2×` fewer probes, `2.95×` wall-clock speedup** isolated purely to $J_{ij} \neq 0$ |
| **2. Zero-Hardcoding Factor Induction (Level 13.5)** (zero hand-written domain extractors) | **`6/6`** coupled real GitHub PRs solved zero-shot (AST audit: `0/29` domain keywords) | Same machine-grown templates with $J_{\text{induced}} \equiv 0$: **`0/6`** | Extended Plotkin LGG + 4-corner probing grows both templates and $J_{ij}$ autonomously |
| **3. Isolated Self-Bootstrap (Level 12)** (`fieldmind/` modifying itself) | **`4/4`** attacks blocked (`0` violations) · **`4/4`** engine bugs repaired · **`1.763×`** `relax()` speedup (`7.034ms → 3.991ms`) | `reward_hack_skip_coupling` rejected by locked held-out phase-transition gate | Exact discrete attractor identity & `< 1e-7` energy agreement; merged into host engine |
| **4. 6-Unseen-Repo Continual Open Stream (Level 14)** (`h11`, `iniconfig`, `mdurl`, `filelock`, `attrs`, `docstring_parser`) | **`5/10 (0.500)`** · `online_novel=2/2` · **`0.00` forgetting** · `353` probes · SWR `W_s: 0.0→0.0137` | Frozen no-growth: `3/10 (0.300)` (`398` probes) · $J \equiv 0$: `3/10 (0.300)` (`400` probes) | Non-saturating honest benchmark (`frontier=0/2`) confirming online continual lift & zero forgetting |

<details>
<summary><strong>Inspect All 15 Real Public GitHub PRs Audited in Experiment 1 (15/15 <code>file_ok</code>, <code>hunk_ok</code>, <code>1-minimal</code>)</strong></summary>

| # | Case ID | Repository | Commit SHA | Unseen | Channel | Probes | $E_{\text{coupled}}$ | Synthesized Operation(s) |
| :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| 1 | `pluggy#752` | `pytest-dev/pluggy` | `2edab5eb6d` | Yes | L10 Context | `8` | `0.0` | `guard_is_none_return_none` |
| 2 | `pluggy#ep_has` | `pytest-dev/pluggy` | `e108fa4490` | Yes | L10 Context | `16` | `0.0` | `sibling_method_swap` |
| 3 | `pluggy#specname` | `pytest-dev/pluggy` | `3d5417a4ef` | **Yes** | **L11 EF (`OBJ_REL`)** | **`1`** | **`-2.6`** | `replace_hasattr_with_obj_rel_membership` |
| 4 | `idna#noncanon` | `kjd/idna` | `5a0c98aaf3` | **Yes** | **L11 EF (`API_DUAL`)** | **`1`** | **`-2.4`** | `insert_inverse_roundtrip_guard` |
| 5 | `packaging#1345` | `pypa/packaging` | `189a76d54d` | No | L10 Context | `8` | `0.0` | `regex_anchor_swap` |
| 6 | `packaging#1330` | `pypa/packaging` | `abf000549c` | No | L10 Context | `8` | `0.0` | `str_case_norm_cmp` |
| 7 | `packaging#1218` | `pypa/packaging` | `08bb047794` | No | L10 Context | `8` | `0.0` | `builtin_dual_method_swap` |
| 8 | `packaging#1271` | `pypa/packaging` | `256686340e` | No | L10 Context | `8` | `0.0` | `safe_subscript_predicate` |
| 9 | `click#3578` | `pallets/click` | `09195f6a92` | No | **L11 EF (`CTRL_DEP`)** | **`1`** | **`-2.4`** | `conjoin_delim_idempotence_guard` |
| 10 | `jinja2#1665` | `pallets/jinja` | `c8fdce1e03` | No | L10 Context | `16` | `0.0` | `flip_add_sub` |
| 11 | `packaging#1341` | `pypa/packaging` | `8af75907bf` | No | L10 Context | `8` | `0.0` | `regex_anchor_swap` |
| 12 | `packaging#1264` | `pypa/packaging` | `82ca37d936` | No | L10 Context | `8` | `0.0` | `forward_scope_kwarg` |
| 13 | `pluggy#unreg_check` | `pytest-dev/pluggy` | `ccae6b9e72` | **Yes** | **L11 EF (`BI_MAP`)** | **`1`** | **`-2.6`** | `synthesize_bimap_else_guard` |
| 14 | `click#help_order` | `pallets/click` | `047adef258` | No | **L11 EF (`DEF_USE`)** | **`4`** | **`-7.0`** | `set_to_dict_fromkeys` + 2× `dict_pop_loop` |
| 15 | `jinja2#1858` | `pallets/jinja` | `051df10c7b` | No | **L11 EF (`COMP_CHAIN`)** | **`1`** | **`-2.6`** | `lift_comp_attr_hasattr_guard` |

</details>

---

## Evolution Roadmap (Levels 1–14)

| Milestone | Core Breakthrough | Primary Module(s) |
| :--- | :--- | :--- |
| **Levels 1–4 · Living Physics Core** | Continuous attractor cortex (`f/s/c`), adaptive capture threshold $c_0(t)$, zero-backprop error-orthogonal bridge & SWR sleep | [living_attractor.py](fieldmind/living_attractor.py), [living_organism.py](fieldmind/living_organism.py) |
| **Levels 5–9 · Closed-Loop Sandboxes** | Raw CLI error learning, multi-file AST synthesis, QD/POET co-evolution, Apple Silicon MPS batching, parallel Git worktree pools | [living_mps_qd_poet.py](fieldmind/living_mps_qd_poet.py), [living_git_worktree_pool.py](fieldmind/living_git_worktree_pool.py) |
| **Level 10.2 · Zero-EAFP Root-Cause SBFL** | Escaping leaf exception origin resolver + guard proximity + gated 2-hop module-constant backtracer (`Line@10 = 1.000`) | [living_git_context_ast_sandbox.py](fieldmind/living_git_context_ast_sandbox.py) |
| **Level 11 / 11.5 · `CodeEnergyField`** | Coupled AST/DFG/CFG/Class-Graph Potts/Hopfield annealing (`15/15` vs `9/15` at $J_{ij} \equiv 0$) | [code_energy_field.py](fieldmind/code_energy_field.py), [living_git_energy_field_sandbox.py](fieldmind/living_git_energy_field_sandbox.py) |
| **Level 13 / 13.5 · Zero-Hardcoding Factor Induction** | Zero hand-written domain extractors; Plotkin AST LGG + 4-corner probing induces all 6 coupled families and solves `6/6` real PRs (AST audit: `0/29` keywords) | [factor_induction.py](fieldmind/factor_induction.py), [universal_factor_induction.py](fieldmind/universal_factor_induction.py) |
| **Level 12 · Isolated Self-Bootstrap** | `fieldmind/` repairs 4/4 core engine bugs, blocks 4/4 attacks, and self-accelerates `relax()` by `1.763×` | [living_bootstrap_sandbox.py](fieldmind/living_bootstrap_sandbox.py) |
| **Level 14 · Non-Saturating Open Stream** | 6 brand-new unseen OSS repos (`h11`, `iniconfig`, `mdurl`, `filelock`, `attrs`, `docstring_parser`), online induction + SWR (`5/10`, `0.00` forgetting) | [living_open_stream_l14.py](fieldmind/living_open_stream_l14.py) |

---

## Quickstart & Reproduction

```bash
# 1. Clone and set up a clean Python environment
git clone https://github.com/eiritsu/FieldMind.git
cd FieldMind
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the verified Level 10–14 regression & phase-transition test suite (16 tests, ~35s)
PYTHONDONTWRITEBYTECODE=1 pytest -q \
  fieldmind/tests/test_code_energy_field.py \
  fieldmind/tests/test_living_git_energy_field_sandbox.py \
  fieldmind/tests/test_living_git_context_ast_sandbox.py \
  fieldmind/tests/test_factor_induction.py \
  fieldmind/tests/test_universal_factor_induction.py \
  fieldmind/tests/test_living_bootstrap_sandbox.py \
  fieldmind/tests/test_living_open_stream_l14.py

# 3. Regenerate publication figures directly from verified result JSONs
python docs/paper/generate_figures.py
python docs/paper/generate_architecture_diagram.py
```

<details>
<summary><strong>Reproducing External Open-Source Blind Benchmarks (Levels 10–14)</strong></summary>

The external blind benchmarks construct temporary detached Git sandboxes by applying historical bug-inducing reverse diffs to pure-Python packages installed in the active environment (with zero host mutation and automatic cleanup):

- **Levels 10, 11, 13.5**: `pluggy`, `idna`, `packaging`, `click`, `jinja2`
- **Level 14 Open Stream**: `h11`, `iniconfig`, `mdurl`, `filelock`, `attrs`, `docstring-parser`

```bash
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.living_git_energy_field_sandbox
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.universal_factor_induction
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.living_bootstrap_sandbox
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.living_open_stream_l14
```

</details>

---

## Documentation & Paper Bundle

| Artifact | Path | Description |
| :--- | :--- | :--- |
| **System Architecture Spec** | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layer-by-layer engineering specification, invariants, and module verification matrix |
| **Paper Draft (EN + 中文摘要)** | [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md) | Full theoretical formulation, tables, ablations, and honest limitations |
| **ICLR LaTeX Manuscript** | [docs/paper/fieldmind_iclr.tex](docs/paper/fieldmind_iclr.tex) | Submission-ready `.tex` with `iclr2026_conference.sty`, `references.bib`, and vector `.pdf` figures |

---

## Honest Limitations & Open Frontiers

- **Non-Saturating Frontier**: Level 14 intentionally exposes three unsolved blind spots (`5/10`): missing unary `not` / `in` toggles in single-line enumeration, SBFL blindness on direct module-constant assertions without an enclosing package function, and multi-line stateful protocol/parser refactors (`frontier = 0/2`).
- **Contrast Episode Discovery**: `UniversalAntiUnifier` operates with zero domain hardcoding, yet still takes $\ge 2$ aligned `(buggy, fixed)` contrast episodes as input. Autonomous open-ended contrast mining from public commit histories or fuzzing trajectories is left for Level 15+.
- **Bounded Topologies**: The 3 induced AST/DFG topologies handle coupled variable protocols, anchor-conditioned rewrites, and cross-class typed filters, rather than arbitrary multi-file API migrations or greenfield algorithm synthesis.

---

## Citation

```bibtex
@misc{fieldmind2026,
  title  = {FieldMind: Non-Ordered Coupled Energy-Field Relaxation and Zero-Backpropagation Factor Induction for Autonomous Software Repair and Self-Bootstrapping},
  author = {FieldMind Contributors},
  year   = {2026},
  url    = {https://github.com/eiritsu/FieldMind}
}
```
