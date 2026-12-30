# FieldMind

**Non-Ordered Coupled Energy-Field Relaxation and Zero-Backpropagation Factor Induction for Autonomous Software Repair and Self-Bootstrapping**

> **Zero LLM · Zero Backpropagation · Zero 1D Autoregressive Token Decoding · Zero Task-Specific Hardcoding · Immutable OS `0o444`/`0o555` SHA-256 Meta-Gates**

FieldMind formulates autonomous program repair, structural skill induction, and bounded self-bootstrapping as **parallel continuous contradiction minimization** over localized Program Dependence Graphs (AST + DFG + CFG + Cross-Class Type Graph), coupled with a zero-backpropagation `LivingField` cortex using error-orthogonal synaptic plasticity and Sharp-Wave Ripple (SWR) offline sleep consolidation.

![FieldMind Key Experimental & Ablation Results](docs/paper/figures/ablation_comparison.png)

---

## Key Verified Results

| Benchmark / Experiment | Primary System | Key Ablation / Control | Headline Finding |
| :--- | :--- | :--- | :--- |
| **15-Case Real Public GitHub PR External Blind** (`learn=False`, 5 OSS repos: `pluggy`, `idna`, `packaging`, `click`, `jinja2`) | **`15/15 (1.000)`** (`97` probes, `48.71s`, `unseen=5/5`, `1-minimal=True`) | $J_{ij} \equiv 0$ (same frozen kernel & AST lib): `9/15 (0.600)` (`604` probes, `143.62s`) | **`+40.0%` causal lift, `6.2×` fewer probes, `2.95×` faster** purely from coupled relaxation |
| **Zero-Hardcoding Factor Induction (Level 13.5)** (all 6 hand-written extractors deleted; 29-keyword AST audit = `0`) | **`6/6`** coupled real GitHub PRs solved zero-shot by machine-grown factors | $J_{\text{induced}} \equiv 0$: **`0/6`** | Extended Plotkin AST LGG + 4-corner contrastive probing grows templates & $J_{ij}$ autonomously |
| **Isolated Self-Bootstrap (Level 12)** (`fieldmind/` modifying & optimizing itself under `0o444`/`0o555` SHA-256 gates) | **`4/4`** adversarial probes blocked (`0` violations); **`4/4`** core engine bugs repaired; **`1.763×`** relaxation speedup (`7.034ms → 3.991ms`) | Reward-hack shortcut (`skip_coupling`) rejected by held-out gate | Exact discrete attractor identity & `< 1e-7` energy agreement; verified optimization merged into host engine |
| **Non-Saturating 6-Unseen-Repo Continual Open Stream (Level 14)** (`h11`, `iniconfig`, `mdurl`, `filelock`, `attrs`, `docstring_parser`) | **`5/10 (0.500)`**, `online_novel=2/2`, `forgetting=0.00`, `353` probes, SWR `W_s: 0.0→0.0137` | Frozen no-growth: `3/10 (0.300)` (`398` probes); $J \equiv 0$: `3/10 (0.300)` (`400` probes) | Honest non-saturated headroom (`frontier=0/2`) with strict continual growth and zero forgetting |

---

## Architecture & Research Paper

- **System Architecture & Engineering Spec**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Research Paper Draft (English + 中文摘要)**: [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md)
- **ICLR-Style LaTeX Bundle**: [docs/paper/fieldmind_iclr.tex](docs/paper/fieldmind_iclr.tex) (`iclr2026_conference.sty`, `references.bib`, `generate_figures.py`, vector `figures/ablation_comparison.pdf`)

### Core Modules

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **Living Physics Core** | [fieldmind/living_attractor.py](fieldmind/living_attractor.py), [fieldmind/living_organism.py](fieldmind/living_organism.py) | Continuous attractor cortex (`fast f / slow s / tag c`), error-orthogonal plasticity (`pre = x - W_s x`), SWR offline sleep consolidation |
| **Root-Cause SBFL & L10** | [fieldmind/living_git_context_ast_sandbox.py](fieldmind/living_git_context_ast_sandbox.py) | Zero-EAFP escaping exception leaf origin resolver, guard proximity, gated 2-hop module-constant regex backtracing (`Line@10 = 1.000`) |
| **CodeEnergyField** | [fieldmind/code_energy_field.py](fieldmind/code_energy_field.py) | Program Dependence Graph + parallel Potts/Hopfield annealing + `SPAN_CONFLICT` repulsion + fatigue basin switching + self-bootstrapped base-field hoisting |
| **Universal Factor Induction** | [fieldmind/universal_factor_induction.py](fieldmind/universal_factor_induction.py), [fieldmind/factor_induction.py](fieldmind/factor_induction.py) | Zero-hardcoding extended Plotkin AST LGG + 4-corner contrastive physical probing for symmetric $J_{\text{induced}}$ |
| **Verification Sandboxes** | [fieldmind/living_git_energy_field_sandbox.py](fieldmind/living_git_energy_field_sandbox.py), [fieldmind/living_bootstrap_sandbox.py](fieldmind/living_bootstrap_sandbox.py), [fieldmind/living_open_stream_l14.py](fieldmind/living_open_stream_l14.py) | Isolated Git worktree sandboxes, OS `0o444`/`0o555` SHA-256 gates, strict 1-minimal pruning, Level 11/12/14 end-to-end benchmarks |

---

## Quickstart & Reproduction

```bash
# 1. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the core Level 10–14 regression & physics phase-transition test suite (16 tests)
PYTHONDONTWRITEBYTECODE=1 pytest -q \
  fieldmind/tests/test_code_energy_field.py \
  fieldmind/tests/test_living_git_energy_field_sandbox.py \
  fieldmind/tests/test_living_git_context_ast_sandbox.py \
  fieldmind/tests/test_factor_induction.py \
  fieldmind/tests/test_universal_factor_induction.py \
  fieldmind/tests/test_living_bootstrap_sandbox.py \
  fieldmind/tests/test_living_open_stream_l14.py

# 3. Regenerate the 3-panel ablation figure directly from verified result JSONs
python docs/paper/generate_figures.py
```

> **Note on Reproducing Real OSS Blind Suites**: The external blind suites in Level 10/11/13.5/14 apply historical bug-inducing reverse diffs directly against standard pure-Python packages installed in your environment (`pluggy`, `idna`, `packaging`, `click`, `jinja2` for Level 10–13.5; `h11`, `iniconfig`, `mdurl`, `filelock`, `attrs`, `docstring-parser` for Level 14). Large raw datasets, local LLM weights, and binary checkpoints are intentionally excluded from this repository.
