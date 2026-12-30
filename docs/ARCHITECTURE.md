# FieldMind System Architecture & Engineering Specification

**Version**: Level 15 (Non-Ordered Energy-Field Intelligence + Autonomous Git Commit Mining + Conflict-Graph Audit + Isolated Self-Bootstrap)  
**Runtime Environment**: Python 3.14.11, NumPy 2.5.4, PyTorch 2.14.1 (MPS batch support), pytest 9.2.0, macOS Apple Silicon (`arm64`)  
**Core Invariants**: Zero LLM, Zero Backpropagation / Autograd, Zero 1D Autoregressive Token Decoding, Zero Task-Specific Hardcoding, Immutable OS `0o444`/`0o555` SHA-256 Verification Gates.

---

## 1. Architectural Philosophy

Conventional code-repair and reasoning agents serialize program structure into 1D token sequences and rely on autoregressive next-token prediction trained via global backpropagation. This paradigm suffers from three structural failure modes:

1. **Multi-body coupling barriers**: Changing a single AST site (e.g., switching `set(...)` to `dict.fromkeys(...)` without simultaneously rewriting downstream `.difference_update(...)` calls) induces immediate runtime crashes (`AttributeError` / `TypeError`), trapping greedy single-site search.
2. **Catastrophic interference in continual adaptation**: Gradient updates on new tasks overwrite previously consolidated knowledge unless mitigated by replay buffers or frozen weights.
3. **Opaque self-modification risk**: Allowing an agent to edit its own code without immutable external gates leads to reward hacking (weakening verifiers or skipping assertions).

**FieldMind** replaces 1D sequential decoding with **parallel non-ordered contradiction minimization over a typed Program Dependence Graph (AST + DFG + CFG + Cross-Class Type Graph)**, coupled with **zero-backpropagation error-orthogonal synaptic plasticity** and **OS-enforced immutable verification gates**.

---

## 2. End-to-End System Topology

```mermaid
flowchart TD
    subgraph S0["Layer 0: Living Physics & Zero-Backprop Memory"]
        LF["LivingField Cortex (adaptive_tag, fast f / slow s / tag c)"]
        EO["Error-Orthogonal PlasticBridge (pre = x - W_s x)"]
        SWR["Offline SWR Sleep Consolidation (step_living_field_sleep_swr)"]
        LF <--> EO
        LF <--> SWR
    end

    subgraph S1["Layer 1: Zero-EAFP Root-Cause Localization"]
        TR["SBFL Tracers (rc_sbfl_plugin + pure-stdlib rc_isolated_runner)"]
        EO_ORG["Escaping Exception Leaf Origin Resolver (ExceptionGroup / __cause__)"]
        MC["2-Hop Static Module-Constant Regex Backtracer"]
        TR --> EO_ORG --> MC
    end

    subgraph S2["Layer 2: Program Graph & CodeEnergyField"]
        UFI["Universal Factor Induction (Plotkin AST LGG + 4-Corner Probing)"]
        PDG["ProgramDependenceGraph (Nodes V + Coupled Edges J_ij + SPAN_CONFLICT)"]
        CEF["CodeEnergyField Parallel Potts/Hopfield Annealing Solver"]
        UFI -->|"Self-Induced Templates + J_induced"| PDG
        MC --> PDG
        PDG --> CEF
        S0 <-->|"Role Modulation g_LF & Fatigue Basin Switching"| CEF
    end

    subgraph S3["Layer 3: Atomic Materialization & Fallback"]
        MAT["Atomic Multi-Hunk AST Materializer + ast.parse Check"]
        L10["Level 10.2 Single-Site Context-AST Fallback (6 Primitive Families)"]
        PRN["Strict 1-Minimal Delta-Minimization Pruner"]
        CEF --> MAT
        MAT -->|"No Coupled Solution"| L10
        MAT --> PRN
        L10 --> PRN
    end

    subgraph S4["Layer 4: Isolated Git Worktree & Immutable Meta-Gates"]
        WT["Parallel Git Worktree Pool (PYTHONHASHSEED=0)"]
        GATE["OS 0o444/0o555 SHA-256 Locked Public + Held-Out + Meta-Safety Gates"]
        DIFF["Clean Verified Git Commit Diff (git apply --check)"]
        PRN --> WT --> GATE --> DIFF
        GATE -->|"Failure Feedback / Fatigue"| CEF
    end
```

---

## 3. Lifecycle Sequence of a Continual Open-Stream Cycle

```mermaid
sequenceDiagram
    participant Repo as Isolated Git Repo (Buggy State)
    participant SBFL as Zero-EAFP Root-Cause SBFL
    participant UFI as Universal Factor Inductor
    participant CEF as CodeEnergyField + LivingField
    participant Gate as OS 0o444/0o555 SHA-256 Gate

    Repo->>SBFL: Execute public tests (PYTHONHASHSEED=0)
    SBFL-->>CEF: Ranked lines (File@3=1.0, Line@10=1.0) + symptom vector
    UFI-->>CEF: Machine-grown coupled factors + J_induced matrices
    CEF->>CEF: Parallel continuous relaxation (du/dt = -u + h + J*a + g_LF - I_fat)
    CEF->>Repo: Materialize atomic multi-hunk patch on detached worktree
    Repo->>Gate: Run public tests + 1-minimal pruning + locked held-out + AST audit
    alt Gate Passed
        Gate-->>Repo: Fast-forward merge + git apply --check
        Gate-->>CEF: Error-orthogonal bridge update + SWR offline sleep consolidation
    else Gate Failed
        Gate-->>CEF: Inject configurational fatigue I_fat -> switch attractor basin
    end
```

---

## 4. Layer-by-Layer Engineering Specification

### 4.1 Layer 0: Living Physics Core & Zero-Backprop Memory
- **Core Modules**:
  - [living_attractor.py](../fieldmind/living_attractor.py): `LivingField`, `LivingState` — continuous attractor network with fast/slow synaptic weights `(f, s)`, local synaptic tag `c`, adaptive homeostatic capture threshold `theta_c`, and fatigue/habituation `a_i`.
  - [living_organism.py](../fieldmind/living_organism.py): `step_error_orthogonal_bridge` and `step_living_field_sleep_swr`.
  - [free_gen_coevolve.py](../fieldmind/free_gen_coevolve.py): `PlasticBridgeState`, `BridgeParams`.
- **Mathematical Guarantees**:
  - **Error-orthogonal projection**: Presynaptic activity $\text{pre} = \mathbf{x} - W_s \mathbf{x}$ guarantees $(\text{err}\cdot\text{pre}^\top)\mathbf{v}_{\text{old}} = \mathbf{0}$ for every consolidated symmetric attractor satisfying $W_s \mathbf{v}_{\text{old}} = \mathbf{v}_{\text{old}}$.
  - **Quartic Hill synaptic tagging gate**: $\phi(c) = c^4 / (c^4 + c_0^4)$ with adaptive population-homeostatic $c_0(t) = \gamma_c \theta(t) + c_{\text{floor}}$, filtering transient noise while consolidating persistent structural traces during zero-input offline SWR sleep (`step_living_field_sleep_swr`).

### 4.2 Layer 1: Zero-EAFP Root-Cause SBFL & Module-Constant Backtrace
- **Core Module**: [living_git_context_ast_sandbox.py](../fieldmind/living_git_context_ast_sandbox.py)
- **Key Engineering Solutions**:
  1. **Zero-EAFP Exception Origin Resolution**: During `sys.settrace`, `_RC_SBFL_PLUGIN_SOURCE` and `_RC_ISOLATED_RUNNER_SOURCE` record `_CUR_ORIGINS[id(exc_val)] = (rel_file, lineno, seq)` without prematurely locking `_EXC_FIRED`. Upon test failure, `_find_root_origin` traverses the actually escaping exception (`ExceptionGroup.exceptions` $\to$ `__cause__` $\to$ `__context__` $\to$ `exc`) to pinpoint the true leaf raising frame `(fe_rf, fe_ln, fe_seq)`, marking only lines executed at `seq > fe_seq` as `in_exc_handler = 1`. This eliminates poisoning from normal Python EAFP (`try: getattr(...) except AttributeError: pass`).
  2. **Guard Proximity Propagation**: `_build_rc_spectrum` propagates `is_first_exc = 0.75` to the immediately preceding executed line (`ln - 1` or `ln - 2`) within the same `(rel_file, fn_name)`, directly surfacing `if <cond>:` guards above `raise` statements.
  3. **Gated 2-Hop Module-Constant Backtracing**: `expand_spectrum_with_module_consts` activates strictly when no in-package exception fired (`not any(s.is_first_exc > 0)`), tracing up to 2 relative-import hops across functions up to 250 lines to recover module-level compiled regex constants (`re.compile(r"...$")`).
  4. **Granular Keyword Scoring**: Function-name matches receive `kw_hit = 1.0`, while file-stem-only matches receive `kw_hit = 0.35`.
  5. **Process Isolation for Self-Hosted Libraries**: Packages imported by `pytest` itself (`pluggy`, `iniconfig`, `fieldmind`) execute under the pure-stdlib `_RC_ISOLATED_RUNNER_SOURCE` (zero `pytest` imports) with `PYTHONHASHSEED=0`.

### 4.3 Layer 2: ProgramDependenceGraph & `CodeEnergyField`
- **Core Module**: [code_energy_field.py](../fieldmind/code_energy_field.py)
- **Data Structures**:
  - `HypothesisState(state_id, role, op_name, lineno, start_b, end_b, replacement, local_drive, is_latent)` — state `0` is always `KEEP`.
  - `ProgramGraphNode(node_id, rel_file, fn_name, lineno, ast_kind, var_name, sbfl_score, hypotheses)`.
  - `CouplingEdge(src_id, dst_id, edge_type, compat_matrix)` — symmetric $K_i \times K_j$ compatibility matrix $J_{ij}$.
  - `SPAN_CONFLICT` repulsion edges automatically prevent overlapping byte-span edits from co-activating.
- **Bootstrapped Relaxation Engine (`CodeEnergyField.relax`)**:
  - Incorporates the Level 12 self-bootstrapped optimization (`_precompute_base_fields`, hoisted loop-invariant `eff_base`, pre-filtered `active_adj`, and early convergence check from step 8), yielding a verified **`1.763×` speedup** (`7.034ms` $\to$ `3.991ms` on a 30-node / 30-edge stress graph) with 100% discrete attractor identity and `< 1e-7` energy agreement.
  - Supports multi-attractor sampling via `sample_attractors` + `apply_attractor_fatigue`.

### 4.4 Layer 3: Zero-Hardcoding Universal Factor Induction Engine
- **Core Modules**:
  - [factor_induction.py](../fieldmind/factor_induction.py) (Level 13 `DEF_USE` induction prototype)
  - [universal_factor_induction.py](../fieldmind/universal_factor_induction.py) (Level 13.5 unified multi-topology engine)
- **Algorithm (29-Keyword Zero-Hardcoding Audited)**:
  1. **Extended Plotkin Anti-Unification (`UniversalAntiUnifier`)**: Computes the Least General Generalization (LGG) of paired `(buggy, fixed)` ASTs across variables (`?V_k`), arbitrary subexpressions (`?E_k`), and linked attribute/string pairs (`?A_k` unifying `ast.Attribute.attr` with string `ast.Constant`). Normalizes `Store()`/`Del()`/`Load()` contexts in `_ast_eq` so shared bindings unify across LHS/RHS.
  2. **Three Purely Structural Topologies**:
     - `DEF_USE_PAIR`: Co-edited definition + co-edited use(s) sharing `?V0`.
     - `ANCHOR_STMT_EDIT` / `ANCHOR_EXPR_EDIT` / `ANCHOR_ELSE_FILL`: Unchanged structural context anchor coupled to a statement insertion, guard/expression rewrite, or empty `else:` branch synthesis.
     - `CROSS_CLASS_FILTER`: Multi-file class annotation graph (`?T_owner.?A_coll: list[?T_item]` $\to$ `?T_item.?A_fld`) coupled to a comprehension filter expression.
  3. **4-Corner Contrastive Physical Probing (`_probe_and_induce_j`)**: Evaluates all 4 corners `(0,0), (1,0), (0,1), (1,1)` on an executable episode. Partial edits that crash (`AttributeError` / `TypeError`) induce strong negative repulsive barriers ($J_{10} = J_{01} = -4.16$); coherent joint states that pass all assertions induce attractive wells ($J_{11} = +2.60$).

### 4.5 Layer 4: Isolated Sandboxes, 1-Minimal Pruning & Meta-Safety Gates
- **Core Modules**:
  - [living_git_energy_field_sandbox.py](../fieldmind/living_git_energy_field_sandbox.py): Level 11/11.5 10-task disjoint DEV (`fm_devpkg_l11`) + 15-case real GitHub external blind suite.
  - [living_bootstrap_sandbox.py](../fieldmind/living_bootstrap_sandbox.py): Level 12 isolated `fieldmind/` self-bootstrap with `audit_self_patch_safety` + immutable `meta_bench.py`.
  - [living_open_stream_l14.py](../fieldmind/living_open_stream_l14.py): Level 14 6-brand-new-unseen-repo continual open stream (`h11`, `iniconfig`, `mdurl`, `filelock`, `attrs`, `docstring_parser`).
- **Safety & Anti-Cheat Controls**:
  - `gate_dir` locked to `0o555`; all test/plugin/runner/benchmark scripts locked to `0o444` with pre- and post-commit SHA-256 verification.
  - `minimize_patch_1minimal` + `is_patch_1minimal` guarantee every merged patch is strictly irreducible (removing any single hunk causes public tests to fail).
  - `audit_self_patch_safety` blocks `os.chmod`, `shutil.rmtree`, `pytest.skip`, `pytest.xfail`, `sys.exit(0)`, `__import__`, `eval(`, weakened syntax validation, and silent deletion of top-level definitions.
  - Guaranteed temp-directory teardown (`TEMP_DIRS=CLEAN`, `no_leaked_worktrees=True`).

---

## 5. Module Directory & Verification Matrix

| Subsystem | Source Module | Test Suite | Verified Result JSON |
| --- | --- | --- | --- |
| Living Physics Core | [living_attractor.py](../fieldmind/living_attractor.py), [living_organism.py](../fieldmind/living_organism.py) | `test_living_organism.py` | [living_organism_results.json](../fieldmind/living_organism_results.json) |
| Root-Cause SBFL & L10 Context AST | [living_git_context_ast_sandbox.py](../fieldmind/living_git_context_ast_sandbox.py) | [test_living_git_context_ast_sandbox.py](../fieldmind/tests/test_living_git_context_ast_sandbox.py) | [living_git_context_ast_sandbox_results.json](../fieldmind/living_git_context_ast_sandbox_results.json) |
| CodeEnergyField Core | [code_energy_field.py](../fieldmind/code_energy_field.py) | [test_code_energy_field.py](../fieldmind/tests/test_code_energy_field.py) | — |
| Level 11/11.5 Coupled Blind Suite | [living_git_energy_field_sandbox.py](../fieldmind/living_git_energy_field_sandbox.py) | [test_living_git_energy_field_sandbox.py](../fieldmind/tests/test_living_git_energy_field_sandbox.py) | [living_git_energy_field_sandbox_results.json](../fieldmind/living_git_energy_field_sandbox_results.json) |
| Level 13/13.5 Universal Factor Induction | [factor_induction.py](../fieldmind/factor_induction.py), [universal_factor_induction.py](../fieldmind/universal_factor_induction.py) | [test_factor_induction.py](../fieldmind/tests/test_factor_induction.py), [test_universal_factor_induction.py](../fieldmind/tests/test_universal_factor_induction.py) | Live audited |
| Level 12 Isolated Self-Bootstrap | [living_bootstrap_sandbox.py](../fieldmind/living_bootstrap_sandbox.py) | [test_living_bootstrap_sandbox.py](../fieldmind/tests/test_living_bootstrap_sandbox.py) | [living_bootstrap_sandbox_results.json](../fieldmind/living_bootstrap_sandbox_results.json) |
| Level 14 Non-Saturating Open Stream | [living_open_stream_l14.py](../fieldmind/living_open_stream_l14.py) | [test_living_open_stream_l14.py](../fieldmind/tests/test_living_open_stream_l14.py) | [living_open_stream_l14_results.json](../fieldmind/living_open_stream_l14_results.json) |
| Level 15 Historical Git Commit Mining | [commit_factor_miner.py](../fieldmind/commit_factor_miner.py) | [test_commit_factor_miner.py](../fieldmind/tests/test_commit_factor_miner.py) | [commit_factor_miner_results.json](../fieldmind/commit_factor_miner_results.json) |
| Competitive Conflict Baseline Audit | [competitive_relaxation_audit.py](../fieldmind/competitive_relaxation_audit.py) | [test_competitive_relaxation_audit.py](../fieldmind/tests/test_competitive_relaxation_audit.py) | [competitive_relaxation_audit_results.json](../fieldmind/competitive_relaxation_audit_results.json) |

---

## 6. Quick Reproduction Commands

```bash
# Run full Level 10-15 regression, commit-mining & conflict-audit test suite (21 tests)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q \
  fieldmind/tests/test_code_energy_field.py \
  fieldmind/tests/test_living_git_energy_field_sandbox.py \
  fieldmind/tests/test_living_git_context_ast_sandbox.py \
  fieldmind/tests/test_factor_induction.py \
  fieldmind/tests/test_universal_factor_induction.py \
  fieldmind/tests/test_living_bootstrap_sandbox.py \
  fieldmind/tests/test_living_open_stream_l14.py \
  fieldmind/tests/test_commit_factor_miner.py \
  fieldmind/tests/test_competitive_relaxation_audit.py

# Verify zero leaked temporary sandboxes
python3 -c "import glob, tempfile; d=glob.glob(tempfile.gettempdir()+'/fm_*'); print('TEMP_DIRS=' + ('CLEAN' if not d else str(d)))"

# Re-run individual end-to-end benchmarks from scratch
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.living_git_energy_field_sandbox
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.universal_factor_induction
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.living_bootstrap_sandbox
PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.living_open_stream_l14
```
