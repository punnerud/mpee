# Where local search ends and CP-SAT begins

brooom improves plans by small changes. That works as long as small changes
lead somewhere. Two kinds of problem are different.

## Tight, but ordinary: solved here

Narrow time windows, vehicles filled to the last unit, skills: nearly every
small change breaks a rule. An earlier version of this page called that out of
reach. It isn't any more. When the first plan leaves stops out, brooom runs an
*ejection search* (Nagata and Bräysy, 2009; `src/ejection.rs`): a stop that fits
nowhere is put in anyway, one or two others are thrown out to make room, and
those that keep being hard to place gain weight until the easy ones move. No
rule is bent on the way.

Measured with [`tools/cpsat_bridge/compare.py`](../../../tools/cpsat_bridge/compare.py):
problems cut round a hidden plan, so that a plan serving everyone is known to
exist. Every vehicle is exactly full in it and half of the stops need a skill.
Four problems per line, five seconds each; both programs found a plan that
serves everyone and breaks no rule in every one of the 60 problems run.

| Vehicles | Stops | Windows | brooom, time | CP-SAT, time | brooom's cost against CP-SAT's |
|--:|--:|--:|--:|--:|--:|
| 1 | 10 | 1 min | 0.4 s | 1.6 s | +0.1 % |
| 1 | 10 | 120 min | 0.5 s | 1.4 s | +0.1 % |
| 1 | 40 | 1 min | 4.7 s | 1.5 s | +0.1 % |
| 1 | 40 | 120 min | 4.8 s | 6.2 s | −0.2 % |
| 2 | 20 | 1 min | 0.8 s | 1.4 s | +0.1 % |
| 2 | 20 | 120 min | 1.9 s | 5.9 s | +0.1 % |
| 4 | 20 | 1 min | 2.7 s | 1.4 s | +0.1 % |
| 4 | 20 | 120 min | 2.3 s | 5.9 s | +0.0 % |
| 4 | 40 | 1 min | 3.6 s | 1.1 s | +0.1 % |
| 4 | 40 | 30 min | 3.8 s | 5.9 s | −1.6 % |
| 4 | 40 | 120 min | 4.9 s | 6.2 s | −24.9 % |

The steady 0.1 % is rounding: the two count fractions of seconds differently.
With wide windows CP-SAT runs out of time; given longer it gets further.
Self-reported, on a busy laptop.

It is used up to 500 stops, for problems without shipments, optional stops,
multiple trips or rules across routes.

Before the search, `crate::propagate` also draws the simple conclusions: windows
narrowed by the way from the depot, precedence through several stops, stops no
vehicle can serve. See `benchmarks/results/propagation.md`.

## Rules of any kind: CP-SAT

What brooom does not have is deduction over *arbitrary* rules. A constraint
written in code answers yes or no to a finished route; nothing can be concluded
from it beforehand. It also proves nothing: it can't tell a problem without a
solution from one it hasn't solved, nor say how far from the best a plan is.
For that, use a constraint solver.

[`tools/cpsat_bridge`](../../../tools/cpsat_bridge/) writes an OR-Tools CP-SAT
model for a brooom problem, and brooom can start from its answer
(`--warm-start`). It covers several depots, capacity in several dimensions,
skills, several windows per stop, shipments, priority and groups, and refuses
everything else out loud. It is a tool beside the solver, not a part of it.
