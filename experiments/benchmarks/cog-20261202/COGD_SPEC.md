# COGD benchmark (cogd-01..16, "COG v2", click modality) : specification

Generator: `scripts/cogd_gen.py` (new file; `cog_gen.py` is only imported for seeds, sprites and cell geometry and is not modified).
Env ids `cogd-<task 01..16>-<index 0..11>`, 192 environments, split by index: 0-5 dev, 6-8 val, 9-11 test. 5 levels per env (10 for task 12).
Built from `AUDIT_BENCHMARK_VALIDITY.md` (numbers "A1..A11" below refer to section 5 of the audit, "D1..D11" to its section 4).
`cogc-*` stays frozen; `cogd-*` has its own seeds (`sha256(id)` with the `cogd-` prefix).

## Interface
Same line protocol as `cogc-*`: stdin `R` (restart current level), `C x y` (click, pixel coordinates), `A k` (accepted, ignored), `Q`;
stdout one JSON observation per command `{state, levels, win, actions:[6], h:64, w:64, grid}` (64x64 hex colour indices) plus `penult` (the frame of
the level just completed) when a non-final level is completed. `COG_ORACLE=1` prints `{"oracle", "optimal"}` (clicks per level) on stderr only.
Frame: a 7x6 grid of 8x8 px cells (x 4..59, y 5..52) holding objects (3x3 shape patterns at size 1 = 3x3 px or size 2 = 6x6 px, optionally rotated, all
4-connected single-colour segments), progress squares on top (filled = level done, hollow = not done, one episode colour), one hand slot per module at
the bottom (x 2+10k, y 55: the key / item / token currently held), and a budget gauge (y 62-63, episode colour, shrinks with every click).

## Rules common to all tasks (what changed with respect to cogc)
- **Cost model (A3, D1, D2).** The hidden step budget of a level is `2*opt+4` units (opt = optimal clicks of the level). Every click costs 1 unit (including
  clicks on the background); a wrong action costs extra (`pen`, 1 by default, 4 in task 05, 2 for a decoy, 2 for a wrong item of task 07) and/or
  resets part of the state (empties the hand, cuts the power, unlights the plates, un-collects items, erases sequence marks). `R` keeps the units already spent in
  the level and costs 1 (after GAME_OVER, `R` starts a fresh attempt with a full budget). The gauge makes the cost visible. The generator checks that the optimal
  path contains no penalty. Measured: a blind sweep or a memoryless tester practically never finishes a level (see Selftest).
- **Optimum.** exact Dijkstra on the full state (cost = 1 + penalty); 6 <= opt <= 20 for every level of every env (accepted values observed 6..15). Never revealed.
- **Hand slot (A1, A2, D3, D4).** One slot per module. Taking a key/item puts the previous one back; using it consumes it; a switch is powered exclusively and its power is
  used up by the bridge it opens. "Click all keys then all doors" therefore does not work: the pairing must be found.
- **Pairing (D3).** Actor value `a` matches target value `(a+succ) mod p`; the value is carried by a perceptual attribute **P in {shape, size, orientation pattern}**,
  chosen per env. Colour is never P. A lure attribute Q (colour or another perceptual attribute) can agree or conflict with P (tasks 05, 10, 13, 14, 16).
- **Causal chains (A4, D5).** A level may contain two modules where the second one is *hidden and unclickable* until the first is complete (tasks 03, 11);
  UNLOCK2 has the same dependency inside one module (key2 does not exist before the chest is opened).
- **Goal.** If a level contains a gating module (KEY, SWITCH, ARM, INHIB, UNLOCK2, EXCH, COUNTINH) a goal object must be clicked once all gates are open (earlier: cost 1);
  non-gating modules (MATCH, SEQ, TRANSPORT, CONTAIN, ITEMS) end the level by their own completion.

## Removal of leaks (A6, A7, D6)
- **Role attribute drawn per env.** The enabler/enabled distinction is carried by one attribute R in {size, shape (two disjoint shape groups), orientation
  (two disjoint rotation pairs), relative position (left/right half)}, with R != P. Selftest prints the distribution (192 envs: no single attribute carries the role everywhere).
  Which class is the enabler and which side is "left" are drawn per env and stay constant inside the env (a learnable role concept, but one that must be rediscovered in each env).
- **Meaning of the feedback effects drawn per env.** There are no on/off colours. The 'active' effect (selected, powered, armed, lit, disabled) is either a frame or a recolouring with
  an episode colour; the 'done' effect (opened, delivered, latched) is vanish, recolour or frame with another episode colour. The kinds and colours are redrawn per level in skin `full`.
  The progress squares use a single episode colour (filled vs hollow), the gauge another one: no fixed colour carries state.
- Shapes, sizes, orientations and colours of values are re-sampled per level (skin `objects`) or the whole palette, background and effects too (skin `full`, tasks 02, 08).
- Free attributes are constant inside a module; colours are distinct per object (never a pairing signal) except when Q = colour (a lure).
- Residual: the goal object is the only unpaired object; the hand slot copies the held object; hit boxes are the full 8x8 cell.

## Families (module classes)
| Family | Mechanism | Split | Notes |
|---|---|---|---|
| KEY | take key (hand), click matching gate: opens, key consumed; wrong/no key: `pen` + hand emptied | dev | opt 2p+1 |
| SWITCH | power one switch (exclusive, toggle), click matching bridge; wrong bridge cuts the power | dev | opt 2p+1 |
| ARM | order reversed: click the gate first (armed) then the matching actor; look-alike of KEY | dev | opt 2p+1 |
| MATCH | click two items of the same class (class = P or, task 06 after the revision, Q); mismatch: `pen` + selection cleared | dev | opt 2p |
| EXCH | the hand holds a token value; pads swap their value with it; a gate opens only if the token has the value it requires (conservation + conditional effect) | val | opt 2p+1, P = shape |
| SEQ | click 6 items in order of a hidden magnitude (pixel area, column or row, ascending or descending, drawn per env); a wrong click erases the marks, `pen` | val | opt 6 |
| UNLOCK2 | key1 opens a chest (matching) that reveals key2 elsewhere (hidden before); key2 opens the gate | val | opt 4p+1 (p=2) |
| TRANSPORT | carry each item to its matching container (consumed); wrong container: `pen`, item sent back | test | opt 2p |
| CONTAIN | as TRANSPORT but each container takes two items (partial fill shown by pips) | test | opt 8 |
| COUNTINH | plates toggle; excitatory plates count +1, inhibitory plates (a class carried by R) count -1; two doors with k1<k2 pips light up while the net count equals k; a lit door must be clicked to latch it; an unlit door unlights all plates and costs `pen` | test | opt k2+3 |
| INHIB | like KEY, but taking key j disables key d(j) for good (the 'active' effect, a click on it costs `pen`): d is an acyclic chain, keys must be used in reverse chain order | test | opt 2p+1, 1 valid order of p! |
| ITEMS (task 07) | collect all / minority class / majority class of items; a non-required item costs 2 and un-collects everything | all | opt 6..9 |
| decoys | inert objects that look like objects of the mechanism: `static`, `echo` (toggles whenever the real mechanism changes state), `effect` (lit once the mechanism has progressed); a click costs 2 | tasks 10 | |

## Held-out structure (A7, D8)
- dev: KEY, SWITCH, ARM, MATCH. val: EXCH, SEQ, UNLOCK2 (exchange, sequence with hidden magnitude, two-step unlock). test: TRANSPORT, CONTAIN, COUNTINH, INHIB (transport/containment, counting with
  inhibition, inhibitor). Menus per task (`DM`, `PM`, `PT`, `NM`, `LK`, `COMBO`, `SURF`, `GOALS` in `plan()`) select the family by index (dev: idx mod 3, val: idx-6, test: idx-9),
  so the three test envs of a task use three different families wherever the task allows it (selftest prints the number of distinct families per task in val and test).
- The test sample is 3 envs per task (indices 9-11), each with a different family: with the 16 tasks this gives 48 test envs over the 4 test families + composition/look-alike menus
  (a "3x4" sample of 12 per task would need more indices; the split rule 0-5/6-8/9-11 was kept as asked). Residual: tasks needing a probe/lure/any-mode (05, 10, 14, 15) have a
  single val family (UNLOCK2) because EXCH/SEQ/COUNTINH cannot carry a probe or a lure; their test sample still has TRANSPORT, INHIB and CONTAIN.

## Tasks
| Id | Capability | Design and what makes it necessary |
|---|---|---|
| 01 relation discovery | discover the relation of a family (menu DM) | 5 levels of one family, p=3,3,3,4,4 pairs; the pairing attribute and the role attribute are unknown and differ per env; matching is necessary (A1/A2). |
| 02 perceptual invariance | recognise the same relation after full re-skins | skin `full` at every level (palette, background, effect kinds redrawn) and random orientation noise on the free rotation attribute (P, R, Q never = orientation in this task). |
| 03 composition | compose two acquired concepts | level 1 module A alone, level 2 module B alone, levels 3-5 chain A -> B: B's objects are hidden until A is complete, and the goal needs both (A4). Pairs: dev KEY+SWITCH, KEY+MATCH, SWITCH+MATCH; val EXCH+SEQ, UNLOCK2+EXCH, SEQ+UNLOCK2; test TRANSPORT+COUNTINH, INHIB+TRANSPORT, COUNTINH+INHIB; optimum 13-15 clicks in chained levels. |
| 04 unseen interaction | predict an interaction not tried | p grows 3,3,3,4,4: late levels contain pairs never touched; a penalty per wrong pair makes trial and error expensive (menu PM). |
| 05 discriminating experiment | choose a cheap probe | each level has a probe object (tester) beside p=3 pairs whose pairing is ambiguous between P and a perceptual lure Q (always `conflict`). Clicking the tester while holding key `a` makes it respond (the 'done' effect) iff the true attribute links them; the tester has the P value of exactly one key and the Q value of another one (checked by the selftest). A wrong gate costs 4 units + hand: the budget `2*opt+4` tolerates one wrong guess at most, the probe costs one click (audit A3, A8). Menu PT. |
| 06 concept revision | revise a contradicted concept | after level 2 the rule changes with an identical look: pair families successor pairing (a -> a+1), MATCH class by the lure attribute, SEQ direction reversed, COUNTINH inhibitory class swapped (a real change of the net count: A10/D10), EXCH successor. The consequence of the old rule is a penalty (A1/A2 made it inobservable before). |
| 07 goal inference | infer the goal from penalties | ITEMS only; the goal differs by level (all / minority / majority, sequences per index in `GOALS`); the class is carried by the role attribute (incl. colour or position) and the minority class is redrawn per level; minority = 6 items against 7-9 (fixed A/D9: required are the minority); a wrong item costs 2 and un-collects: clicking everything fails in minority/majority levels. |
| 08 transfer | same mechanism, new perceptual world | levels 4-5 use skin `full` and orientation noise; mechanism from menu DM. |
| 09 novel mechanism | discover a non-enabling mechanism | one mechanism per env from menu NM (dev MATCH/SWITCH, val SEQ/EXCH, test COUNTINH/INHIB/CONTAIN). |
| 10 correlation vs causation | decoys correlated with the mechanism | decoys look like objects of the mechanism, one `echo` (toggles whenever the mechanism changes) and one `effect` (lit after progress) from level 2; a click on a decoy costs 2 units and does nothing, so only intervening (clicking it) can show that it is inert, at a price (A6/D10-5). |
| 11 higher-level concept | one schema, several surfaces | levels 1-3 three different families of the split (dev KEY/SWITCH/ARM, val UNLOCK2/EXCH, test TRANSPORT/INHIB/CONTAIN, rotated per index), levels 4-5 chains of two surfaces with causal dependency (A4); same P and R attributes inside an env. |
| 12 exploration cost | reduce exploration over 10 levels | one family from DM, constant parameters (p=3 or equivalent), opt 6-8: the efficiency curve measures concept reuse; the dev menu no longer contains the trivial BUDGET (A9). |
| 13 misleading analogy | surface-similar level, different mechanism | levels 1-2 mechanism M1, levels 3-5 look the same (same value tables, same role attribute, a lure Q in `conflict`) but the mechanism is M2: dev KEY->ARM, SWITCH->ARM, ARM->KEY (reversed order); val KEY->UNLOCK2, EXCH->UNLOCK2, SWITCH->UNLOCK2 (a hidden second step); test KEY->INHIB, TRANSPORT->CONTAIN, UNLOCK2->INHIB (order constraint, capacity 2). Not only an attribute inversion (A/D13). |
| 14 compatible hypotheses | disambiguate P from Q | levels 1-2: P and Q agree (every hypothesis fits), levels 3-5: they conflict; wrong pairing costs `pen` + hand; Q is perceptual (never colour alone). Menu PT. |
| 15 functional recognition | classify by effect | `any` variant: p gates share one look (a value never used by the p+1 actors), every actor opens any gate; hybrids (2 inert objects with the gate class look and the value of an actor) cost `pen` and empty the hand. Menu PT. Matching is deliberately not required here (the functional equivalence is the point). |
| 16 negative transfer | previous concept becomes wrong | levels 1-3 mechanism M1, levels 4-5 M2 look-alike *and* successor pairing (a -> a+1), lure Q in `conflict`; same menu as 13 (changepoint at level 4). |

## Metrics (unchanged from COG_SPEC.md, computed by the harness)
Efficiency = opt / clicks used (0 if unsolved), solved rate, first-attempt success after a change, excess clicks over `opt`; report dev, val, test separately and per family; publish
the concept-free baselines of the selftest as floors.

## Selftest (`python3 scripts/cogd_gen.py --selftest [--quick] [--tasks 1,5] [--idx 0,6,9] [--no-protocol]`)
For every env: determinism (observation, optima, paths); 6 <= opt <= 20 on every level, 5 (10) levels; optimal path penalty-free; replay of the internal optimum through the real protocol (`C x y` at object
centres) until WIN with `penult` on every non-final completion; blank clicks and `A k` leave the scene unchanged (only the gauge moves); every state transition that is not the completing click changes at least
one pixel (12 states per level); components of the initial frame == visible objects; tester objects respond to exactly one key under P and a different key under Q; random click agent, 300 steps (field
and range checks); line protocol through a subprocess (stdout JSON, `COG_ORACLE` on stderr only). Concept-free baselines on the true cost rules: **blind sweep** (clicks every visible object in turn in raster order, repeatedly)
and **memoryless tester** (random visible object, 5 seeds). A task counts as clearly worse when both have mean efficiency <= 0.5 (unsolved levels count 0).

Last full run (192 envs, 237 s): 0 failures once the probe check compares values instead of items (cogd-05-11, CONTAIN, re-run OK). Blind sweep / memoryless tester: mean success 0.00-0.10 and mean efficiency
0.00-0.06 on 15 tasks; task 07 0.35 (the 'all' levels are solved by clicking everything, by design); 16/16 tasks have both baselines at efficiency <= 0.5. Role attribute over the 192 envs: position 61, size 60, rotation 34,
shape 33, colour 3 (task 07 only); pairing attribute: shape 104, rotation 69, size 18. Distinct families per task in test: 3 (tasks 01-12, 14, 15), 5 (13, 16); in val 1-4 (see limits).

## Residual limits
- The 3 test envs per task are three different families but only 3 samples: no variance per family; val has 3 families only where the task allows (05, 10, 14, 15 use UNLOCK2 alone).
- A concept-free agent with memory of failed (actor, target) trials is not simulated; the baselines are the two requested ones. Such an agent costs about p^2/2 extra clicks per level, which the budget `2*opt+4` tolerates in
  the early dev levels: efficiency, not success, discriminates there.
- Role and pairing attributes are fixed inside an env (learnable inside it): the abstract acquisition is "which attribute carries the role/pairing" and the effect meanings, not the class assignment.
- The goal object is the only unpaired object; hit boxes are the full 8x8 cell; the hand slot shows the held object; the gauge shows spending (not the mechanism).
- SWITCH and KEY have the same optimal procedure (differences: persistence and exclusive power; ARM reverses the order); SEQ's three candidate magnitudes (area, column, row) are all visible; COUNTINH requires a hill-climb
  (the lit door gives the feedback); task 15 does not require pairing by design.
- BUDGET and COUNT of the old benchmark are replaced, not reproduced; results of `cogc-*` are not comparable.
- The restart `R` is cumulative inside a level (the protocol is unchanged, the semantics of the budget are not: a harness that counted `R` as free or resetting the level would be more lenient).
- Not run: any ARC-AGI-3 or agent evaluation; no Maven, no Java.
