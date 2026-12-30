"""Generate a crisp publication-grade SVG + PNG system architecture diagram for FieldMind.

Outputs:
  - docs/paper/figures/architecture.svg
  - docs/paper/figures/architecture.png (2x high-DPI via rsvg-convert)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_architecture_svg() -> str:
    W, H = 1280, 680

    # Academic Okabe-Ito inspired palette (high contrast on light card, clean on GitHub dark mode)
    BG = "#FFFFFF"
    BORDER = "#DCE3EC"
    TEXT = "#182230"
    MUTED = "#526071"

    BLUE = "#1D5B9B"
    BLUE_BG = "#EFF5FC"
    BLUE_BD = "#9DC0E6"

    TEAL = "#1F8A7C"
    TEAL_BG = "#EDF8F6"
    TEAL_BD = "#8FD3C8"

    AMBER = "#C96A14"
    AMBER_BG = "#FDF5EC"
    AMBER_BD = "#ECC092"

    RED = "#B8332A"
    RED_BG = "#FDF0EF"
    RED_BD = "#E8A7A2"

    SLATE = "#36455A"
    SLATE_BG = "#F3F6FA"
    SLATE_BD = "#B8C5D6"

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{SLATE}"/>',
        "  </marker>",
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{TEAL}"/>',
        "  </marker>",
        '  <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{AMBER}"/>',
        "  </marker>",
        '  <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{RED}"/>',
        "  </marker>",
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{BLUE}"/>',
        "  </marker>",
        '  <filter id="shadow" x="-4%" y="-4%" width="108%" height="112%">',
        '    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>',
        "  </filter>",
        "</defs>",
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; }",
        "  .mono { font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace; }",
        "</style>",
        # Outer white rounded card so it renders sharply in both GitHub Light and Dark modes
        f'<rect x="2" y="2" width="{W-4}" height="{H-4}" rx="16" fill="{BG}" stroke="{BORDER}" stroke-width="1.5"/>',
    ]

    # Header bar
    out.append(f'<rect x="2" y="2" width="{W-4}" height="74" rx="16" fill="#F8FAFD"/>')
    out.append(f'<rect x="2" y="56" width="{W-4}" height="20" fill="#F8FAFD"/>')
    out.append(f'<line x1="2" y1="76" x2="{W-2}" y2="76" stroke="{BORDER}" stroke-width="1.2"/>')
    out.append(
        f'<text x="32" y="37" font-size="20" font-weight="800" fill="{TEXT}">'
        'FieldMind System Architecture</text>'
    )
    out.append(
        f'<text x="32" y="59" font-size="12.5" font-weight="500" fill="{MUTED}">'
        'Non-Ordered Coupled Energy-Field Relaxation over Program Dependence Graphs · Zero LLM · Zero Backprop · Immutable OS Meta-Gates</text>'
    )

    # Top-right summary pills in header
    header_pills = [
        (900, "15/15 Real GitHub PRs", BLUE, BLUE_BG, BLUE_BD, 152),
        (1062, "1.763× Self-Bootstrapped", TEAL, TEAL_BG, TEAL_BD, 186),
    ]
    for px, label, fg, bg, bd, pw in header_pills:
        out.append(f'<rect x="{px}" y="23" width="{pw}" height="30" rx="15" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        out.append(f'<text x="{px + pw/2}" y="42.5" text-anchor="middle" font-size="12" font-weight="700" fill="{fg}">{_esc(label)}</text>')

    def panel(x: float, y: float, w: float, h: float, title: str, fg: str, bg: str, bd: str, pill: str | None = None) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{bg}" stroke="{bd}" stroke-width="1.5" filter="url(#shadow)"/>')
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="30" rx="12" fill="{fg}"/>')
        out.append(f'<rect x="{x}" y="{y+18}" width="{w}" height="12" fill="{fg}"/>')
        out.append(f'<text x="{x+14}" y="{y+20}" font-size="12.5" font-weight="700" fill="#FFFFFF">{_esc(title)}</text>')
        if pill:
            pw = max(78, len(pill) * 6.2 + 16)
            px = x + w - pw - 8
            py = y + 5
            out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="20" rx="10" fill="rgba(255,255,255,0.20)" stroke="rgba(255,255,255,0.55)" stroke-width="0.9"/>')
            out.append(f'<text x="{px+pw/2}" y="{py+13.5}" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">{_esc(pill)}</text>')

    def subcard(x: float, y: float, w: float, h: float, title: str, lines: list[str], accent: str, pill: str | None = None) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1.2"/>')
        out.append(f'<rect x="{x}" y="{y}" width="4.5" height="{h}" rx="2" fill="{accent}"/>')
        out.append(f'<text x="{x+14}" y="{y+21}" font-size="12.5" font-weight="700" fill="{TEXT}">{_esc(title)}</text>')
        for idx, line in enumerate(lines):
            cls = ' class="mono"' if line.startswith("$") else ""
            txt = line[1:] if line.startswith("$") else line
            fsize = "10" if cls else "11"
            color = accent if cls else MUTED
            out.append(f'<text x="{x+14}" y="{y+39 + idx*16}" font-size="{fsize}"{cls} fill="{color}">{_esc(txt)}</text>')
        if pill:
            pw = max(72, len(pill) * 6.2 + 16)
            px = x + w - pw - 10
            py = y + 7
            out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="20" rx="10" fill="{bg_for(accent)}" stroke="{accent}" stroke-width="0.9"/>')
            out.append(f'<text x="{px+pw/2}" y="{py+13.5}" text-anchor="middle" font-size="10" font-weight="700" fill="{accent}">{_esc(pill)}</text>')

    def bg_for(accent: str) -> str:
        return {
            BLUE: BLUE_BG,
            TEAL: TEAL_BG,
            AMBER: AMBER_BG,
            RED: RED_BG,
            SLATE: SLATE_BG,
        }.get(accent, SLATE_BG)

    # =========================================================================
    # COLUMN 1: LAYER 0 — LIVING PHYSICS CORTEX (x=28..304, y=96..534)
    # =========================================================================
    panel(28, 96, 276, 438, "Layer 0 · Living Physics Cortex", TEAL, TEAL_BG, TEAL_BD)

    subcard(
        42, 140, 248, 108,
        "LivingField Attractor Core",
        [
            "Fast (f) / Slow (s) / Tag (c) synapses",
            "Quartic Hill gate with adaptive c0(t)",
            "$phi(c) = c^4 / (c^4 + c_0(t)^4)",
            "Role neuromodulation & fatigue",
        ],
        TEAL,
    )
    subcard(
        42, 266, 248, 108,
        "Error-Orthogonal PlasticBridge",
        [
            "Zero-backprop local plasticity rule",
            "$pre = x - W_s x  (W_s v_old = v_old)",
            "Orthogonal updates protect old attractors",
            "Zero replay buffer required",
        ],
        TEAL,
    )
    subcard(
        42, 392, 248, 126,
        "Offline SWR Sleep",
        [
            "Zero-input Sharp-Wave Ripple replay",
            "Mass-conserving F -> S consolidation",
            "$W_s: 0->0.014 | br_s: 1.46->2.17",
            "Level 14 continual forgetting = 0.00",
        ],
        TEAL,
        pill="0.00 Forget",
    )

    # =========================================================================
    # COLUMN 2: LAYERS 1, 2, 3 — GRAPH & ENERGY FIELD (x=344..904, y=96..534)
    # =========================================================================
    # Layer 1: Zero-EAFP Root-Cause SBFL (top)
    panel(
        344, 96, 560, 108,
        "Layer 1 · Zero-EAFP Root-Cause Localization (SBFL)",
        SLATE, SLATE_BG, SLATE_BD,
        pill="File@3=1.0 · Line@10=1.0",
    )
    subcard(
        358, 136, 532, 56,
        "Escaping Leaf Exception Origin + Guard Proximity + 2-Hop Const Backtracer",
        [
            "Traces ExceptionGroup / __cause__ without EAFP poisoning · Pure-stdlib isolated runner",
        ],
        SLATE,
    )

    # Layer 3: Universal Factor Induction (mid-left)
    panel(
        344, 224, 266, 152,
        "Layer 3 · Factor LGG",
        AMBER, AMBER_BG, AMBER_BD,
        pill="0/29 kw",
    )
    subcard(
        356, 264, 242, 100,
        "Plotkin LGG + 4-Corner Probing",
        [
            "AST anti-unification (?V, ?E, ?A)",
            "Probes (0,0),(1,0),(0,1),(1,1) crashes",
            "$J_10 = J_01 = -4.16, J_11 = +2.60",
            "6/6 real PRs zero-shot (J==0 -> 0/6)",
        ],
        AMBER,
    )

    # Layer 2a: Program Dependence Graph (mid-right)
    panel(638, 224, 266, 152, "Layer 2 · Program Dependence Graph", BLUE, BLUE_BG, BLUE_BD)
    subcard(
        650, 264, 242, 100,
        "Typed Multi-File Code Graph",
        [
            "AST + Def-Use DFG + CFG + Class Graph",
            "Nodes V: hypothesis simplex a_i",
            "Edges E: symmetric coupling J_ij",
            "SPAN_CONFLICT byte-overlap barriers",
        ],
        BLUE,
    )

    # Layer 2b: CodeEnergyField Parallel Solver (bottom center)
    panel(344, 396, 560, 138, "CodeEnergyField · Parallel Potts / Hopfield Annealing Solver", BLUE, BLUE_BG, BLUE_BD)
    out.append(f'<rect x="358" y="436" width="532" height="32" rx="7" fill="#FFFFFF" stroke="{BLUE_BD}" stroke-width="1.2"/>')
    out.append(
        f'<text x="624" y="456.5" text-anchor="middle" font-size="12" font-weight="700" class="mono" fill="{BLUE}">'
        'E(a) = -h·a  -  1/2 a^T J a  +  lambda_par (1 - a_0)  +  E_conflict</text>'
    )
    out.append(f'<rect x="358" y="476" width="260" height="46" rx="7" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1.1"/>')
    out.append(f'<text x="370" y="495" font-size="11.5" font-weight="700" fill="{TEXT}">Parallel Mean-Field Dynamics</text>')
    out.append(f'<text x="370" y="512" font-size="10.5" class="mono" fill="{MUTED}">a_i = softmax(beta(t) * u_i)</text>')

    out.append(f'<rect x="630" y="476" width="260" height="46" rx="7" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1.1"/>')
    out.append(f'<text x="642" y="495" font-size="11.5" font-weight="700" fill="{TEXT}">Bootstrapped Engine + Basin Escape</text>')
    out.append(f'<text x="642" y="512" font-size="10.5" fill="{MUTED}">Hoisted eff_base (1.763×) · Fatigue I_fat</text>')

    # =========================================================================
    # COLUMN 3: LAYER 4 — ATOMIC EXECUTION & META-GATES (x=944..1252, y=96..534)
    # =========================================================================
    panel(944, 96, 308, 438, "Layer 4 · Execution & OS Meta-Gates", RED, RED_BG, RED_BD)

    subcard(
        958, 140, 280, 82,
        "Atomic Multi-Hunk Materializer",
        [
            "Simultaneous AST byte-span patch",
            "ast.parse gate + L10 Context fallback",
        ],
        BLUE,
    )
    subcard(
        958, 236, 280, 82,
        "Strict 1-Minimal Pruner",
        [
            "Delta-minimization over candidate hunks",
            "Removing any single hunk fails tests",
        ],
        SLATE,
        pill="1-Minimal",
    )
    subcard(
        958, 332, 280, 82,
        "Isolated Git Worktree Pool",
        [
            "Detached worktrees · PYTHONHASHSEED=0",
            "Zero host mutation · TEMP_DIRS=CLEAN",
        ],
        SLATE,
    )
    subcard(
        958, 428, 280, 92,
        "OS 0o444 / 0o555 Gate",
        [
            "Immutable Public + Held-Out + Meta Bench",
            "audit_self_patch_safety (4/4 blocked)",
            "git apply --check -> Clean Commit",
        ],
        RED,
        pill="SHA-256",
    )

    # =========================================================================
    # ARROWS BETWEEN LAYERS
    # =========================================================================
    # Layer 1 (SBFL) -> Layer 2 (PDG)
    out.append(f'<path d="M 771 204 L 771 220" stroke="{SLATE}" stroke-width="2" fill="none" marker-end="url(#arr-slate)"/>')
    # Layer 3 (Factor Induction) -> Layer 2 (PDG)
    out.append(f'<path d="M 610 300 L 634 300" stroke="{AMBER}" stroke-width="2" fill="none" marker-end="url(#arr-amber)"/>')
    out.append(f'<text x="622" y="290" text-anchor="middle" font-size="9.5" font-weight="700" fill="{AMBER}">J_ij</text>')
    # Layer 2 (PDG) -> CodeEnergyField
    out.append(f'<path d="M 771 376 L 771 392" stroke="{BLUE}" stroke-width="2" fill="none" marker-end="url(#arr-blue)"/>')
    # Layer 0 (LivingField) <-> CodeEnergyField
    out.append(f'<path d="M 304 465 L 340 465" stroke="{TEAL}" stroke-width="2" fill="none" marker-start="url(#arr-teal)" marker-end="url(#arr-teal)"/>')
    out.append(f'<text x="322" y="454" text-anchor="middle" font-size="9.5" font-weight="700" fill="{TEAL}">g_LF</text>')
    # CodeEnergyField -> Layer 4 (Materializer)
    out.append(f'<path d="M 904 465 L 924 465 L 924 181 L 940 181" stroke="{BLUE}" stroke-width="2" fill="none" marker-end="url(#arr-blue)"/>')
    # Internal vertical flow inside Layer 4
    for y_start, y_end in [(222, 234), (318, 330), (414, 426)]:
        out.append(f'<path d="M 1098 {y_start} L 1098 {y_end}" stroke="{SLATE}" stroke-width="1.8" fill="none" marker-end="url(#arr-slate)"/>')

    # =========================================================================
    # BOTTOM CLOSED-LOOP FEEDBACK STRIP (y=556..654)
    # =========================================================================
    out.append(f'<rect x="28" y="556" width="1224" height="98" rx="12" fill="#F8FAFD" stroke="{BORDER}" stroke-width="1.3"/>')
    out.append(f'<text x="46" y="578" font-size="11.5" font-weight="800" fill="{SLATE}">CLOSED-LOOP FEEDBACK</text>')

    # Failure -> Fatigue Basin Switching loop (y=595)
    out.append(f'<path d="M 1030 534 L 1030 598 L 624 598 L 624 538" stroke="{RED}" stroke-width="2.1" stroke-dasharray="6,4" fill="none" marker-end="url(#arr-red)"/>')
    out.append(f'<rect x="690" y="585" width="302" height="24" rx="12" fill="{RED_BG}" stroke="{RED_BD}" stroke-width="1"/>')
    out.append(
        f'<text x="841" y="601" text-anchor="middle" font-size="11" font-weight="700" fill="{RED}">'
        'Gate Rejected -> Inject Fatigue I_fat (Switch Basin)</text>'
    )

    # Pass -> Error-Orthogonal Plasticity + SWR Sleep loop (y=632)
    out.append(f'<path d="M 1150 534 L 1150 634 L 268 634 L 268 538" stroke="{TEAL}" stroke-width="2.2" fill="none" marker-end="url(#arr-teal)"/>')
    out.append(f'<rect x="356" y="621" width="520" height="24" rx="12" fill="{TEAL_BG}" stroke="{TEAL_BD}" stroke-width="1"/>')
    out.append(
        f'<text x="616" y="637" text-anchor="middle" font-size="11" font-weight="700" fill="{TEAL}">'
        'Gate Passed -> Verified Commit + Error-Orthogonal Bridge Update + SWR Sleep Consolidation</text>'
    )

    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    svg_path = OUT_DIR / "architecture.svg"
    png_path = OUT_DIR / "architecture.png"
    svg_path.write_text(build_architecture_svg(), encoding="utf-8")
    subprocess.run(
        ["/opt/homebrew/bin/rsvg-convert", "-z", "2.0", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    print(f"Generated:\n  {svg_path}\n  {png_path}")


if __name__ == "__main__":
    main()
