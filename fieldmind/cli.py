"""Minimal terminal CLI for FieldMind Native EBM (real PyTorch MPS autograd Langevin field)."""

from __future__ import annotations

import argparse

from fieldmind.data import FRUSTRATION_AHA_SCENARIOS
from fieldmind.dynamics import EBMRuntime, HopfieldFastMemory, NativeEnergyField
from fieldmind.ebm import DEFAULT_CHECKPOINT, load_native_ebm


def _print_trace(res) -> None:
    for r in res.trace:
        ev = f" [{','.join(r.events)}]" if r.events else ""
        mem = (r.nearest_memory[:18] + "…") if r.nearest_memory and len(r.nearest_memory) > 18 else (r.nearest_memory or "—")
        print(
            f"  t={r.step:02d} E={r.energy_conflict:.2f} |∇z|={r.grad_norm:.2f} T={r.temperature:.2f} "
            f"F={r.emotions['frustration']:.2f} hills={r.fatigue_hills} sim={r.nearest_sim:.2f} ({mem}){ev}"
        )
    for line in res.readout:
        print(f"=> {line}")


def run_demo(field: NativeEnergyField) -> None:
    sc = FRUSTRATION_AHA_SCENARIOS[0]
    print(f"\n=== Demo: {sc.title} ({sc.domain}) ===")
    field.reset_workspace()
    for o in sc.observations:
        print(f"  + 前提: {o}")
        field.inject_premise(o)
    for m in sc.dormant_memories:
        field.add_memory(m)
    res = field.relax(max_steps=26)
    _print_trace(res)
    print(f"长期 Hopfield 快权重槽数: {len(field.memory.slots)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="FieldMind Native EBM CLI")
    parser.add_argument("--demo", action="store_true", help="Run built-in paradox demo and exit.")
    args = parser.parse_args()

    model, feat, metrics = load_native_ebm(DEFAULT_CHECKPOINT)
    rt = EBMRuntime(model, feat)
    mem = HopfieldFastMemory()
    field = NativeEnergyField(
        runtime=rt,
        memory=mem,
        contra_threshold=float(metrics.get("contra_threshold", 0.65)),
        bridge_threshold=float(metrics.get("bridge_threshold", -0.10)),
        max_steps=26,
    )
    print(f"FieldMind Native EBM ready on {rt.device} ({metrics.get('param_count', 0):,} params)")
    if args.demo:
        run_demo(field)
        return

    print("Commands: 直接输入中文=注入前提 | /mem 文本 | /think | /interrupt 反例 | /reset | /demo | /quit")
    while True:
        try:
            raw = input("field> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw:
            continue
        if raw in ("/quit", "/exit"):
            break
        if raw == "/demo":
            run_demo(field)
        elif raw == "/reset":
            field.reset_workspace()
            print(f"工作区已清空，保留 {len(mem.anchors)} 个锚点 / {len(mem.slots)} 个 Hopfield 快权重槽。")
        elif raw == "/think":
            _print_trace(field.relax(max_steps=26))
        elif raw.startswith("/mem "):
            field.add_memory(raw[5:].strip())
            print(f"已加入背景记忆（共 {len(field.memories)} 条）。")
        elif raw.startswith("/interrupt "):
            ir = field.relax_with_async_interrupt(raw[11:].strip(), pre_steps=2)
            print(f"interrupted={ir.interrupted} step={ir.interrupt_step} E: {ir.pre_conflict:.2f} -> {ir.spike_conflict:.2f}")
            for line in ir.reframed_readout:
                print(f"=> {line}")
        else:
            field.inject_premise(raw)
            print(f"已注入前提（共 {len(field.premises)} 条）。")


if __name__ == "__main__":
    main()
