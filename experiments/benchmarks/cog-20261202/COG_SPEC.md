# COG benchmark (COG-01..COG-16) : specification

Generator: `scripts/cog_gen.py`. Independent of ARC-AGI-3 and of `arc3_gen.py` (no shared code or mechanisms). Purpose: test the
acquisition of abstract relational schemas from experience, and their reuse with new objects, colours, shapes, sizes and positions.

## Interface
- Run: `python3 scripts/cog_gen.py cog-<task 01..16>-<index 0..11>`. Line protocol identical to `arc3_gen.py`: stdin `R` (restart
  current level), `A k` (ACTIONk), `C x y` (accepted, ignored: no click action), `Q`; stdout one JSON observation per command:
  `{state, levels, win, actions, h, w, grid}`, 64x64 grid, hex colour indices 0..15, `state` in NOT_FINISHED / GAME_OVER / WIN.
  `actions` is always `[1,2,3,4]` (avatar up/down/left/right). As in `arc3_gen2.py`, the field `penult` (frame of the completed
  level, rendered before the next level starts) is added when an action completes a level that is not the last.
- Levels advance when solved; `levels` counts solved levels; `win` = number of levels (5; 10 for COG-12). GAME_OVER: step limit
  `max(60, 4*opt+20)` per level, or the budget gauge reaching 0; `R` restarts the current level.
- `COG_ORACLE=1` prints `{"oracle": id, "optimal": [len per level]}` on stderr only, once at start. Never in the observation.
- Seeds: `sha256(id)` (episode palette), `sha256(id|plan)` (family/attribute choices), `sha256(id|L|level|attempt)` (layout).
  Fully deterministic.
- Splits by index: 0-5 dev, 6-8 val, 9-11 test (`cog-NN-i`). 192 environments in total.

## Engine
Every level is a small grid world (6..10 cells per side, cell 5/6/7 px) with rooms separated by wall lines whose door cells are
owned by "gating" modules. A level is a composition of mechanism modules (`Mod`) acting on a common avatar. Hooks: `tick` (per action),
`blocked`/`bump` (move into a cell), `enter` (move onto a cell), `done`, `dead`. State = (x, y, tuple of module states) so that
the BFS is exact. Per level the generator draws up to 150 candidate layouts, keeps the first one that is solvable by BFS and has an
optimal length in the target range [lo, lo+30] with lo = 4,6,8,10,12 (constant 8 for COG-12), else the closest. The optimal solution
is stored internally (`Level.path`), replayed by the selftest through the real protocol, and never revealed.

## Mechanism families (modules)
| Family | Mechanism | Concept to acquire | Split |
|---|---|---|---|
| KEY | touching key A (consumed) then bumping gate B opens it; the key/gate relation is carried by an attribute (colour or shape) | enabling relation + pairing by an abstract attribute | DEV |
| SWITCH | stepping on switch A toggles bridge B at a distance (reversible, no inventory) | action at a distance, state toggle | DEV |
| BUDGET | every action costs one unit of a visible gauge; refuel items add units; 0 = GAME_OVER | counter/resource | DEV |
| PAIR | touching two items with equal value of an attribute removes both; mismatches only re-select; clear all | pairing/matching by shape or colour | DEV |
| EXCH | pads swap their colour with the avatar's (conservation); a gate lets pass only the avatar currently of the gate's colour | exchange of a property + conditional effect | VAL |
| ORDER | items must be touched in order of mass (ascending or descending); a wrong touch resets progress | ordering by a hidden magnitude | VAL |
| CARRY | pick items (one at a time, swap on contact) and deliver each to the matching container | containment/transport + matching | TEST |
| COUNT | plates toggle; the door, showing k pips, is open iff exactly k plates are lit | counting relation | TEST |
| GOAL reach / all / minority | stand on the goal tile / collect all items / collect only items of the minority colour | goal to be inferred (COG-07) | all |
| DECOY | inert objects correlated with the mechanism: one lit when the gate is open (effect of the cause), one lit when the avatar is within 2 cells of the real trigger | correlation without causation (COG-10) | all |

Depth-2 chains (two enablers in series: key1 opens the door to key2 which opens the door to the goal) are two gating modules of the
same family on two wall lines (e.g. `KEY,KEY`, `SWITCH,SWITCH`, `KEY,SWITCH`).

## Avoiding concept leakage
- Per episode the 16 colours are shuffled over the roles (background, floor, wall, avatar, goal, UI, highlight, 6 object colours);
  floor equals background in half of the episodes; avatar sprite, goal sprite, cell size (5/6/7 px) and room orientation vary.
  No colour or shape has a fixed role across games (selftest prints the number of distinct (avatar, background) pairs per task).
- Objects use 8 shapes drawn from a pool of 12 (5x5 sprites, optional random rotations); object colours/shapes are reshuffled
  per level (skin `objects`) or the whole palette, geometry and orientation are (skin `full`).
- Relations are always carried by an attribute chosen at random per episode (colour or shape); the other attribute is
  `disjoint` (no key/gate ever shares it), `agree` (both attributes give the same pairing) or `conflict` (it gives a different
  pairing: a lure). Key/gate pairing therefore cannot be read from a fixed visual convention.
- No text, no legend, no explicit goal marker apart from a goal tile whose look is random. The generator never exposes the
  solution, the optimal length, the mechanism family, the active attribute or the split.
- Known residual hints: the gauge of BUDGET and the pips of COUNT are visible state; the first level of every episode is
  the shortest and easiest one.

## Held-out structure split
Families are partitioned: DEV = {KEY, SWITCH, BUDGET, PAIR}, VAL = {EXCH, ORDER}, TEST = {CARRY, COUNT} (plus depth-2 chains
of dev families in val/test). Per task the menus (`ENAB`, `NOVEL`, `PAIRF`, `COMBOS`, in `plan()`) select the family by split, so a
test environment normally contains a structure never present in dev. COG-03 and COG-11 compose mechanisms:
- COG-03 combinations (A then B alone, then A+B composed on levels 3-5): dev KEY+BUDGET, SWITCH+PAIR, KEY+PAIR; val EXCH+BUDGET,
  ORDER+SWITCH, ORDER+KEY; test SWITCH+BUDGET, KEY+SWITCH, PAIR+BUDGET (each test pair is a composition of dev mechanisms that is
  absent from dev).
- COG-11 uses different surfaces of one "enabling" schema per level (dev: key, switch, chain; val: adds EXCH; test: adds COUNT).

## Tasks
Each task has 12 environments (`cog-NN-0..11`), 5 levels unless stated. Optimal length per level is in the selftest output.
| Id | Capability | Design |
|---|---|---|
| 01 | discovery of an abstract relation | single enabling family (dev KEY/SWITCH, val KEY chain/EXCH, test COUNT/SWITCH chain), 1-2 pairs, no hint |
| 02 | recognition under perceptual transformations | as 01 but the whole skin (palette, shapes, cell size, orientation) changes each level and objects are randomly rotated |
| 03 | composition of acquired concepts | level 1 mechanism A alone, level 2 B alone, levels 3-5 A+B in the same level (see split) |
| 04 | prediction of an unseen interaction | pairs grow 1,2,3,3,3: later levels require pairing objects never touched before (dev KEY/SWITCH, val EXCH, test CARRY) |
| 05 | choosing a discriminating experiment | 2 pairs with `conflict` (colour and shape give opposite pairings) + tight BUDGET: one test bump discriminates; wrong guesses cost steps |
| 06 | revising a contradicted concept | after level 2 the rule changes with identical look: relation attribute swaps (dev/test CARRY), ORDER ascending->descending and EXCH shift 0->1 (val), COUNT lit->unlit (test) |
| 07 | goal inference in an unseen environment | no gating (dev, goal reach or collect-all by parity of index), val collect only the minority colour, test collect-all/minority behind a COUNT door |
| 08 | transfer across environments | same mechanism; levels 4-5 use a totally different skin, orientation, rotations |
| 09 | discovery of a novel causal mechanism | one non-enabler family per episode (dev BUDGET/PAIR, val EXCH/ORDER, test CARRY/COUNT) |
| 10 | correlation vs causation | enabling mechanism plus two decoys lit by the effect and by the proximity to the trigger; only the trigger matters |
| 11 | higher-level concept | enabling schema in different surfaces per level; last levels combine surfaces (test surfaces include COUNT) |
| 12 | exploration cost | same mechanism over 10 levels of constant size; the measure is actions per level over the sequence |
| 13 | misleading superficial analogy | each level looks like a key/gate level; colour (or shape) pairing is a lure, the true rule uses the other attribute, or is the cyclic "anti" pairing (odd idx//2) |
| 14 | several compatible hypotheses | levels 1-2 are ambiguous (colour and shape pair identically), levels 3-5 separate them (`conflict`) |
| 15 | functional recognition | any of 2-3 visually different keys/switches opens the one gate; lookalike hybrids are inert; objects must be classified by effect |
| 16 | negative transfer | levels 1-3 same-attribute pairing, levels 4-5 look identical but the pairing is the cyclic "anti" one and both attributes are now lures |

## Metrics (computed by the harness; the generator provides only `opt` via COG_ORACLE)
- Per level: actions used (`A` commands before the level is solved, reset commands excluded or counted separately), `opt`.
  Efficiency = opt / actions (0 if unsolved). Solved rate = levels / win.
- Exploration cost reduction (COG-12, and in general): slope of log(actions/opt) over levels; actions at the first vs last third.
- COG-03/11: efficiency on composed levels relative to efficiency on the single-concept levels of the same episode.
- COG-04/08/13/16: first-attempt success on the levels after the change (first level of the new skin, rule or pairing) and
  excess actions over `opt` in that level; COG-06/16 also the number of levels needed to recover the efficiency.
- COG-05/14: actions on the discriminating level minus `opt`; COG-10: actions that touched decoys (detectable from the replay of
  the action log).
- Report dev, val and test separately; only dev may be used to build the agent.
- Baseline: random agent (the selftest runs 300 random steps) and BFS-optimal give the floor and ceiling.

## Selftest
`python3 scripts/cog_gen.py --selftest` (`--quick` for indices 0, 6, 9 only): for each of 16 tasks x 12 indices checks determinism,
solvability by BFS, prints the optimal length per level, replays the internal shortest solution through the protocol (must give
WIN with `penult` on every non-final completion), runs a random agent for 300 steps (field and range checks) and tests the line
protocol with a subprocess, `COG_ORACLE=1` going to stderr only.

## Known limitations
- The thin variants: COG-05 uses a budget as the cost of wrong experiments, not a dedicated probe object; COG-13/16 use pairing
  inversions rather than genuinely different mechanisms; COG-15 exists only for key/switch chains.
- Several mechanisms share the avatar/bump interface: this is a deliberate common grounding, not a diversity of interfaces.
- Colour collisions across two modules of the same level are possible (6 object colours); within a module attributes are unique.
- The level difficulty target is the BFS optimum; it does not control the amount of required exploration, which depends on the agent.
- Level 1 of each episode can be solved by chance more easily than later levels (small layout).

## Click modality (`cogc-<task 01..16>-<index 0..11>`)
Same 16 tasks, same dev 0-5 / val 6-8 / test 9-11 split, same plans (`plan()` is shared: families, attributes, `conflict`/`agree`,
skins, rotations, decoys, 5 levels, 10 for 12), but the abstract mechanisms are played by **clicking objects** instead of moving an
avatar. 192 further environments. Seeds: `sha256(id)` with the `cogc-` prefix, so layouts and palettes differ from `cog-*`.

### Interface
- `python3 scripts/cog_gen.py cogc-NN-I`. Protocol as above, but `actions` is always `[6]` (no movement keys; no env mixes
  movement and clicks). `C x y` (pixel coordinates, 0..63) is the only effective command; `A k` is accepted and ignored; `R`, `Q` as before.
- Frame: plain background, a 7x6 grid of 8x8 px cells (x 4..59, y 5..52), progress squares on top, a hand slot (3x3 px, x 2, y 55, CARRY
  only) and the gauge (y 62-63, BUDGET only). An object is a solid shape: 3x3 pattern at size 1 (3x3 px) or size 2 (6x6 px), shapes
  sq/plus/ell/tee/tri/U/z (+ ring for unlit plates and the EXCH token), optionally rotated. All objects of a frame are separate
  4-connected single-colour segments (selftest: components == objects). A click hits an object when its pixel lies in the object's
  8x8 cell (generous hit box); clicking anywhere else changes nothing.
- Step limit per level `max(120, 8*opt+40)` clicks (all `C` commands count, including misses); BUDGET gauge at 0 also ends the game.
- `COG_ORACLE=1`: `{"oracle", "optimal"}` (number of clicks per level) on stderr only. The solution is a BFS over the full state
  (exact, actions = all object cells); levels are accepted when 4 <= opt <= 30 (observed 4..13), selftest replays the internal
  solution through `C x y` until WIN.
- Goal predicate: level solved when every module is done; for gating families the final predicate is "click the goal object while all
  gates/bridges/doors are open" (look random, role-free), analogue of reaching the goal tile. No pure "reach" level exists
  (task 07 dev `reach` becomes `all`).

### Mechanism analogues
| Family | Click version | Visible response |
|---|---|---|
| KEY | click key (becomes "used"), then the gate of the same pair opens when clicked; a gate clicked first does nothing; `any` (task 15): 2-3 different keys, 3 gates, hybrid lookalikes inert | key -> `off` colour, gate -> `on` colour |
| SWITCH | click switch toggles its bridge (reversible); `any`: the 3 different switches open the 3 bridges in order | switch framed, bridge `on`/own colour |
| BUDGET | every click on an object costs 1 gauge unit; 2 refuel objects add units; tight variant for task 05 | gauge length, refuel disappears |
| PAIR | click two items equal on `attr`: both vanish; mismatch moves a selection frame | frame / vanish |
| EXCH | click a pad: swaps its colour with the token (big ring); a gate opens when clicked while the token has the gate's colour (shift=1: other gate's colour) | token and pad recoloured, gate `on` |
| ORDER | click items in order of area (ascending / descending); a wrong click resets | frames appear / vanish |
| CARRY | click an item (moves to the hand slot, swap on another item), click the matching container | item vanishes / hand |
| COUNT | click plates (ring <-> square); the door shows k pips and is open iff exactly k plates are lit (inv: unlit); goal click only while open | plate shape, door hollow `on` |
| DECOY | `effect` decoy framed while the real mechanism is open; `echo` decoy changes colour whenever the real mechanism's state changes; clicking a decoy does nothing | as stated |

Roles: in every pair/relational family enabler and enabled objects always differ by size (which role is big is drawn per module and
per level), so a role is never carried by colour alone; the relation is carried by `attr` (colour or shape) with `disjoint`/`agree`/
`conflict` for the other attribute exactly as in the avatar worlds (`cpair`). Enabler/enabled/goal looks, colours and positions are
re-drawn per level; skin `full` re-draws the palette; object colours never coincide with the background, `on`, `off`, `acc`, `bar` or
goal colours. Selftest asserts that any click that changes the state changes at least one pixel (except the completing click), and
that clicks on the background or `A k` leave the frame identical.

### Leakage analysis (what the generator must not reveal)
- Never exposed: solution, `opt`, family, active attribute, split, which object is the goal, which objects are decoys, the pairing.
  Object order/position in the grid is uniform random (`CLay.alloc`), not correlated with roles.
- Hit boxes are the full cell: an agent cannot learn anything from the hit test beyond "object here" (a hit and a miss differ only
  through the response; an unresponsive object looks like a miss). Scanning all 42 cells costs 42 clicks of the step limit.
- No fixed colour or shape identifies a role across episodes. Residual episode-level conventions: `on`/`off`/`acc` colours keep one
  meaning inside an episode (opened / used / selected-or-lit), the token is the only ring-shaped big object and plates are the only
  small ring/square toggles, the goal colour is fixed per episode, door pips (COUNT) and the gauge (BUDGET) are visible state.
- Residual hints: size always separates the two roles of a pair inside one module (a hint "enabler vs enabled" once learned, within a
  level; the big/small assignment is re-drawn per level, so it is not transferable across levels); ORDER magnitude is the visible
  pixel area, so the criterion is observable; the first level of an episode is the shortest.
- Decoys: `effect` decoys are lit by the cause's effect and `echo` decoys flip with the real trigger clicks, so they are
  correlational lures that are perfectly informative about state; an agent that clicks them learns they are inert only by trying.

### Known limitations
- No env mixes movement and clicks (none is natural for these mechanisms); no spatial reasoning component (no walls, rooms or paths);
  the layout does not influence the BFS optimum, so difficulty varies only through the mechanism parameters, not geometry.
- BUDGET charges every object hit, including unresponsive ones: the single exception to "an unresponsive click changes nothing"
  (the gauge changes). Clicks on empty background are free but count against the step limit.
- Gating levels need an extra goal click (mild arbitrariness); SWITCH `any` opens bridges in order rather than being redundant;
  COUNT's door is a live predicate (closing a plate closes it).
- Colour collisions between two modules of the same level (6 object colours) remain possible; within a module attributes are unique.
- Thin analogues as in the avatar worlds (COG-05 budget as cost of wrong experiments; COG-13/16 pairing inversions).
- The selftest checks 12 states per level for the visible-response property (a sample, not an exhaustive proof).
