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
Four problems per line, five seconds each. The script checks every plan from
both programs against the rules itself, trusting neither.

| Vehicles | Stops | Windows | brooom: solved | time | CP-SAT: solved | time | brooom's cost against CP-SAT's |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 10 | 1 min | 4 of 4 | 0.2 s | 4 of 4 | 0.8 s | +0.1 % |
| 1 | 10 | 120 min | 4 of 4 | 0.3 s | 4 of 4 | 0.7 s | +0.6 % |
| 1 | 40 | 1 min | 4 of 4 | 3.4 s | 4 of 4 | 0.6 s | +0.1 % |
| 1 | 40 | 120 min | 4 of 4 | 3.8 s | 4 of 4 | 5.5 s | −1.7 % |
| 2 | 20 | 1 min | 4 of 4 | 0.5 s | 4 of 4 | 0.6 s | +0.1 % |
| 2 | 20 | 120 min | 4 of 4 | 1.2 s | 4 of 4 | 4.9 s | −0.1 % |
| 4 | 20 | 1 min | 4 of 4 | 2.5 s | 4 of 4 | 0.8 s | +0.1 % |
| 4 | 20 | 120 min | 4 of 4 | 1.6 s | 4 of 4 | 5.5 s | −0.9 % |
| 4 | 40 | 1 min | 4 of 4 | 3.4 s | 4 of 4 | 1.1 s | +0.1 % |
| 4 | 40 | 30 min | 4 of 4 | 3.7 s | 4 of 4 | 5.7 s | −8.9 % |
| 4 | 40 | 120 min | 4 of 4 | 4.8 s | 3 of 4 | 5.7 s | −32.9 % |

With shipments (`--shipments`): half of the stops are places where something is
picked up and later delivered by the same vehicle, which is never fuller than
in the hidden plan.

| Vehicles | Stops | Windows | brooom: solved | time | CP-SAT: solved | time | brooom's cost against CP-SAT's |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 10 | 1 min | 4 of 4 | 0.2 s | 4 of 4 | 1.0 s | +0.1 % |
| 1 | 10 | 120 min | 4 of 4 | 0.2 s | 4 of 4 | 0.9 s | +0.1 % |
| 1 | 40 | 1 min | 4 of 4 | 3.8 s | 4 of 4 | 1.0 s | +0.1 % |
| 1 | 40 | 120 min | 4 of 4 | 5.0 s | 4 of 4 | 5.9 s | −1.8 % |
| 2 | 20 | 1 min | 4 of 4 | 2.6 s | 4 of 4 | 1.2 s | +0.1 % |
| 2 | 20 | 120 min | 4 of 4 | 2.5 s | 4 of 4 | 5.8 s | −0.3 % |
| 4 | 20 | 1 min | 4 of 4 | 2.8 s | 4 of 4 | 1.1 s | +0.1 % |
| 4 | 20 | 120 min | 4 of 4 | 2.3 s | 4 of 4 | 6.1 s | −8.2 % |
| 4 | 40 | 1 min | 4 of 4 | 4.9 s | 3 of 4 | 6.2 s | −1.1 % |
| 4 | 40 | 30 min | 4 of 4 | 4.2 s | 0 of 4 | 7.9 s | – |
| 4 | 40 | 120 min | 4 of 4 | 5.0 s | 0 of 4 | 6.3 s | – |

The steady 0.1 % is rounding: the two count fractions of seconds differently.
Where windows are a minute wide CP-SAT is often the faster one, and it knows
when it has the best plan; with wide windows it runs out of time, and given
longer it gets further. The CP-SAT model is the one our exporter writes; an
expert may write a better one. Self-reported, on a busy laptop.

It is used up to 500 stops, for problems without optional stops, multiple trips
or rules across routes. Larger problems of the same kind, with shipments, 100 to
400 stops, 5 to 16 vehicles and windows of 30 and 240 minutes: everyone was
served, on time, in all 12 problems (10 s, 4 threads), against 6 of 12 before
the search knew shipments. They were not run with CP-SAT.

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
