# Editor execution checks — 2026-11-18

The trained priors, selected weights, domains, BP iterations, local search
budgets, dual decomposition, MILP blocks and transport stage are unchanged.
This update changes where candidate move gains are computed.

## Matched runs

Windows, RTX 3090 (24 GiB), PyTorch 2.13.0+cu126, float64 gain arithmetic,
one CPU torch thread. Runs were serial and unprofiled; feature loading and
pose registration were outside the timed `solve`. Both implementations used
the same fitted resources, input arrays, fixed pose and constraints.

| Recording | ROIs | Original | CUDA move gains | Speed ratio |
|---|---:|---:|---:|---:|
| W3 frozen interactive query | 136 | 232.452 s | 38.392 s | 6.05× |
| W5 frozen query plus two constraints | 125 | 190.157 s | 33.592 s | 5.66× |

For both runs, predictions, state indices, full rankings, labels, BP beliefs,
final fields, XYZ and every returned confidence-feature array matched exactly.
W5's two constraints use previous predicted names for an execution regression;
they are not new manual biological truth. No held-out accuracy was re-estimated.
Exact identity equality preserves any fixed-label Top1/Top2/Top5 comparison for
these inputs. It does not prove all future inputs or hardware will be bitwise
identical. Wall-clock-limited MILP can also vary independently of this kernel.

An initial cProfile W3 run took 233.775 s and identified CPU move gains as
the main cost. The speed ratios above use the later unprofiled original run.

## Preserved arithmetic and search

- Reuse the complete lexicographic pair/triple candidate arrays.
- Keep canonical factors in their original float32 storage.
- Convert gathered factors to float64 **before** subtraction.
- Accumulate each correction in the same left-to-right order as NumPy.
- Retain hard domains, CPU `argmax` tie-breaking and CPU full-energy checks.
- On insufficient memory, evaluate the entire candidate array on the original
  CPU path; candidates and search budgets are never trimmed.

The standalone kernel audit checked 242,550 moves across six sparse problems,
including both three-cycle directions, forbidden domains and absent edges:
all gain arrays matched the original method bitwise. Independent full-energy
differences were also checked. Portable tests cover cache order/immutability,
CPU operation, CUDA equality and simulated memory fallback.

## Interactive state

Draft edits do not run a solver. A successful batch runs the existing pipeline
once and commits once. Tests cover duplicates/anchor conflicts, atomic name
swaps, stale tabs, failed inference, draft discard, save/restore and applied
Query anchors. Native ROI joins and fluorescence values remain unchanged.

The desktop page fixes both plots in the viewport, scrolls the sidebar
independently and retains batch actions at its bottom. At narrow mobile
widths it deliberately returns to a vertical layout. Knowledge cards remain
display-only.
