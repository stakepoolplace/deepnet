package fr.rcrn.arc;

import com.fasterxml.jackson.databind.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/** RCRN agent for ARC-AGI-3 (docs/ARC3_PREREGISTRATION_2026-11-29.md).
 * Perception (cells -> objects), object permanence (tracking), causal learning (action effects, controlled object,
 * blocking/deadly colours, click effects per object class), intentional inference (colours/classes associated with
 * level completion), then planning in the LEARNED model with novelty-driven exploration. The game engine is never
 * queried or cloned: the only interactions are executed actions.
 * Modes graph, graph-flat, graph-nomask: cognitive map with frontier-directed exploration (CognitiveMap,
 * docs/ARC3_GRAPH_PREREGISTRATION_2026-11-29.md).
 * Modes v4, v4-nogoal, v4-noimagine, v4-norefine, v4-nomomentum: docs/ARC3_V4_PREREGISTRATION_2026-11-29.md.
 * Modes v5, v5-notransfer, v5-fixedgoal, v5-nometa, v5-nonet: docs/ARC3_V5_PREREGISTRATION_2026-11-30.md (object-relative transferable
 * effect rules, goal grammar with Bayesian selection and falsification, surprise-driven EXP3 metacontrol, eligibility credit).
 * Usage: ArcAgent <python> <bridge.py> <workdir> <game> <budget> <seed> <mode> */
public final class ArcAgent {
    // ------------------------------------------------------------------ observation
    /** penult: next-to-last frame of the engine's frame list for the action (scripts/arc3_bridge2.py, arc3_gen2.py), or null. */
    record Obs(String state, int levels, int win, int[] actions, int h, int w, int[][] grid, int[][] penult) {}
    static int[][] hexGrid(String g, int h, int w) { int[][] grid = new int[h][w]; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) grid[y][x] = Character.digit(g.charAt(y * w + x), 16); return grid; }
    static Obs parse(JsonNode n) {
        int h = n.get("h").asInt(), w = n.get("w").asInt(); int[][] grid = hexGrid(n.get("grid").asText(), h, w);
        int[][] penult = n.has("penult") && n.get("penult").asText().length() == h * w ? hexGrid(n.get("penult").asText(), h, w) : null;
        int[] acts = new int[n.get("actions").size()]; for (int i = 0; i < acts.length; i++) acts[i] = n.get("actions").get(i).asInt();
        return new Obs(n.get("state").asText(), n.get("levels").asInt(), n.get("win").asInt(), acts, h, w, grid, penult);
    }
    // ------------------------------------------------------------------ perception
    static final class Obj { int id = -1, colour, size, minX, minY, maxX, maxY; double cx, cy; long shape; int[] cells; String cls() { return colour + ":" + shape; } }
    static int background(int[][] g) { int[] c = new int[16]; for (int[] r : g) for (int v : r) c[v]++; int b = 0; for (int i = 1; i < 16; i++) if (c[i] > c[b]) b = i; return b; }
    /** 4-connected same-colour components, background excluded; shape = translation-invariant hash of the cell set. */
    static List<Obj> segment(int[][] g, int bg) {
        int h = g.length, w = h == 0 ? 0 : g[0].length; boolean[] seen = new boolean[h * w]; List<Obj> out = new ArrayList<>(); int[] stack = new int[h * w];
        for (int s = 0; s < h * w; s++) { if (seen[s] || g[s / w][s % w] == bg) continue; int col = g[s / w][s % w]; int sp = 0; stack[sp++] = s; seen[s] = true; List<Integer> cells = new ArrayList<>();
            while (sp > 0) { int c = stack[--sp]; cells.add(c); int y = c / w, x = c % w;
                int[][] nb = {{x + 1, y}, {x - 1, y}, {x, y + 1}, {x, y - 1}};
                for (int[] q : nb) if (q[0] >= 0 && q[1] >= 0 && q[0] < w && q[1] < h) { int k = q[1] * w + q[0]; if (!seen[k] && g[q[1]][q[0]] == col) { seen[k] = true; stack[sp++] = k; } } }
            Obj o = new Obj(); o.colour = col; o.size = cells.size(); o.cells = cells.stream().mapToInt(i -> i).toArray(); o.minX = o.minY = Integer.MAX_VALUE; o.maxX = o.maxY = -1;
            for (int c : o.cells) { int y = c / w, x = c % w; o.minX = Math.min(o.minX, x); o.minY = Math.min(o.minY, y); o.maxX = Math.max(o.maxX, x); o.maxY = Math.max(o.maxY, y); o.cx += x; o.cy += y; }
            o.cx /= o.size; o.cy /= o.size; long hsh = 1469598103934665603L; int[] rel = new int[o.size];
            for (int i = 0; i < o.size; i++) { int c = o.cells[i]; rel[i] = (c / w - o.minY) * 128 + (c % w - o.minX); } Arrays.sort(rel);
            for (int r : rel) { hsh ^= r; hsh *= 1099511628211L; } o.shape = hsh; out.add(o); }
        return out;
    }
    // ------------------------------------------------------------------ object permanence
    int nextId = 0;
    /** Greedy matching: same class (colour+shape) by nearest centroid, then same colour by nearest centroid; else new identity. */
    void track(List<Obj> prev, List<Obj> cur) {
        boolean[] used = new boolean[prev.size()];
        for (int pass = 0; pass < 2; pass++) for (Obj o : cur) { if (o.id >= 0) continue; int best = -1; double bd = 1e18;
            for (int i = 0; i < prev.size(); i++) { if (used[i]) continue; Obj p = prev.get(i); if (p.colour != o.colour || (pass == 0 && p.shape != o.shape)) continue;
                double d = Math.hypot(p.cx - o.cx, p.cy - o.cy); if (d < bd && (pass == 0 || d < 12)) { bd = d; best = i; } }
            if (best >= 0) { used[best] = true; o.id = prev.get(best).id; } }
        for (Obj o : cur) if (o.id < 0) o.id = nextId++;
    }
    // ------------------------------------------------------------------ causal model (persists across levels)
    final Map<String,Map<Integer,Map<String,Integer>>> moveVotes = new HashMap<>(); // class -> action -> "dx,dy" -> count
    String controlled; final Map<Integer,int[]> vector = new HashMap<>();
    final Map<String,Integer> partVotes = new HashMap<>(); // common fate: classes moving rigidly with the controlled object
    final int[] blockVotes = new int[16], passVotes = new int[16], deadlyVotes = new int[16], goalVotes = new int[16];
    final Map<String,int[]> clickStats = new HashMap<>(); // class -> {tries, changed, levelUps}
    // Volatility: colours whose objects change at most steps regardless of the action (timers, energy bars).
    final int[] volatileChanges = new int[16]; int volatileSteps = 0;
    /** Conditional blocking: (scene signature, position, action) already attempted and refused. */
    final Set<Long> refused = new HashSet<>();
    long sceneNow = 0;
    boolean salient(int col, int[][] g) { int n = 0; for (int[] r : g) for (int v : r) if (v == col) n++; return n < 0.05 * g.length * g[0].length; }
    boolean isVolatile(int col) { return volatileSteps >= 8 && volatileChanges[col] > 0.5 * volatileSteps; }
    static Map<Integer,Set<String>> classesByColour(List<Obj> objs) { Map<Integer,Set<String>> m = new HashMap<>(); for (Obj o : objs) m.computeIfAbsent(o.colour, k -> new HashSet<>()).add(o.shape + "@" + o.minX + "," + o.minY); return m; }
    /** Configuration of the stable scene: objects outside the controlled body whose colour is not volatile. */
    long sceneSignature(List<Obj> objs, Set<Obj> bodyParts) { long h = 0; for (Obj o : objs) { if (bodyParts.contains(o) || isVolatile(o.colour)) continue;
            h += (o.colour * 1_000_003L + o.shape) * 31 + o.minX * 131L + o.minY * 7919L; } return h; }
    void learnMove(List<Obj> prev, List<Obj> cur, int action, int[][] before, boolean died) {
        Map<Integer,Obj> p = new HashMap<>(); for (Obj o : prev) p.put(o.id, o);
        for (Obj o : cur) { Obj q = p.get(o.id); if (q == null || q.shape != o.shape) continue; int dx = o.minX - q.minX, dy = o.minY - q.minY;
            moveVotes.computeIfAbsent(o.cls(), k -> new HashMap<>()).computeIfAbsent(action, k -> new HashMap<>()).merge(dx + "," + dy, 1, Integer::sum); }
        // Controlled class: the class whose displacement is most consistently non-zero under directional actions.
        String best = null; double bestScore = 0;
        for (var e : moveVotes.entrySet()) { double score = 0; for (var a : e.getValue().values()) { int nz = 0, tot = 0; String top = null; int topN = 0;
                for (var v : a.entrySet()) { tot += v.getValue(); if (!v.getKey().equals("0,0")) { nz += v.getValue(); if (v.getValue() > topN) { topN = v.getValue(); top = v.getKey(); } } }
                if (tot >= 2 && top != null) score += topN / (double) tot; }
            if (score > bestScore) { bestScore = score; best = e.getKey(); } }
        if (best != null && bestScore >= 1.0) { controlled = best; vector.clear();
            for (var a : moveVotes.get(best).entrySet()) { String top = null; int n = 0; for (var v : a.getValue().entrySet()) if (!v.getKey().equals("0,0") && v.getValue() > n) { n = v.getValue(); top = v.getKey(); }
                if (top != null) { String[] t = top.split(","); vector.put(a.getKey(), new int[]{Integer.parseInt(t[0]), Integer.parseInt(t[1])}); } } }
        // Blocking / passable / deadly colours from the controlled object's attempted move.
        if (controlled == null || !vector.containsKey(action)) return;
        Obj c0 = find(prev, controlled), c1 = find(cur, controlled); if (c0 == null) return; int[] v = vector.get(action); int w = before[0].length;
        boolean moved = c1 != null && (c1.minX != c0.minX || c1.minY != c0.minY);
        if (moved) { int dx = c1.minX - c0.minX, dy = c1.minY - c0.minY; Map<Integer,Obj> byId = new HashMap<>(); for (Obj o : prev) byId.put(o.id, o);
            for (Obj o : cur) { Obj q = byId.get(o.id); if (q == null || o.cls().equals(controlled)) continue;
                if (o.minX - q.minX == dx && o.minY - q.minY == dy && touches(q, c0)) partVotes.merge(o.cls(), 1, Integer::sum); } }
        Set<Integer> own = new HashSet<>(); for (Obj o : body(prev, c0)) for (int c : o.cells) own.add(c);
        Set<Integer> target = new HashSet<>(); for (int c : own) { int x = c % w + v[0], y = c / w + v[1]; if (x >= 0 && y >= 0 && y < before.length && x < w && !own.contains(y * w + x)) target.add(before[y][x]); }
        for (int col : target) { if (died) deadlyVotes[col]++; else if (moved) passVotes[col]++; else blockVotes[col]++; }
        if (!moved && !died) refused.add(sceneNow * 31 + ((long) c0.minX * 4096 + c0.minY) * 8 + action);
    }
    static Obj find(List<Obj> objs, String cls) { for (Obj o : objs) if (o.cls().equals(cls)) return o; return null; }
    static boolean touches(Obj a, Obj b) { return a.minX <= b.maxX + 1 && b.minX <= a.maxX + 1 && a.minY <= b.maxY + 1 && b.minY <= a.maxY + 1; }
    /** The controlled object plus the touching parts that move rigidly with it (learned by common fate). */
    List<Obj> body(List<Obj> objs, Obj me) { List<Obj> out = new ArrayList<>(List.of(me));
        for (Obj o : objs) if (o != me && partVotes.getOrDefault(o.cls(), 0) >= 2 && touches(o, me)) out.add(o); return out; }
    /** Learned traversability for every colour, background included; unknown colours are tried (optimistic exploration). */
    boolean blocked(int col) { return blockVotes[col] > passVotes[col] || deadlyVotes[col] > 0; }
    // ------------------------------------------------------------------ agent state (per level)
    final Random rnd; final String mode; int bg; List<Obj> objs = List.of(); Obs obs;
    final Map<Long,Set<String>> tried = new HashMap<>(); final Map<Long,Integer> visits = new HashMap<>(); final Set<Long> visitedPos = new HashSet<>();
    ArcAgent(long seed, String mode) { rnd = new Random(seed); this.mode = mode;
        goalModel = (mode.startsWith("v5") || v6()) && !mode.equals("v5-fixedgoal") ? new GoalGrammar(seed * 7919L + 17) : new GoalModel();
        if (goalModel instanceof GoalGrammar gg && activeOn()) gg.activeInference = true;
        if (goalModel instanceof GoalGrammar gg && winFrameOn()) gg.winEvidence = true;
        if (goalModel instanceof GoalGrammar gg && synthOn()) gg.extend();
        if (goalModel instanceof GoalGrammar gg && v10() && !mode.contains("nofam")) gg.families(mode.contains("nolib") ? Map.of() : LIBRARY);
        if (goalModel instanceof GoalGrammar gg && llmOn()) { try { llm = new LlmGoals("python3", System.getenv().getOrDefault("ARC_LLM_SCRIPT", "scripts/arc3_llm_goal.py")); gg.enableLlm();
                gg.external = g -> { int[] ids = llmIds.stream().mapToInt(Integer::intValue).toArray(); return ids.length == 0 ? new double[0] : llm.eval(ids, Collections.singletonList(g))[0]; }; }
            catch (IOException e) { llm = null; } }
        hedge = mode.startsWith("v5") && !mode.equals("v5-nometa") ? new Hedge(2, seed * 104729L + 3) : v6() ? new Hedge(2, seed * 104729L + 3, false) : null;
        sharedObjects = newObjects(); }
    static long hash(int[][] g) { long h = 1125899906842597L; for (int[] r : g) for (int v : r) h = 31 * h + v; return h; }

    // ------------------------------------------------------------------ cognitive map (graph modes)
    final Map<Integer,CognitiveMap> maps = new HashMap<>(); final Map<Integer,boolean[]> masks = new HashMap<>(); final Map<Integer,String> startKeys = new HashMap<>();
    String lastKey; int lastAction = -1, fallbacks = 0;
    boolean graphMode() { return mode.startsWith("graph") || mode.startsWith("rcrn") || v4(); }
    boolean v4() { return mode.startsWith("v4") || v5(); }
    // v5 (docs/ARC3_V5_PREREGISTRATION_2026-11-30.md): v4 + object-relative transferable effects, goal grammar, surprise-driven metacontrol
    boolean v5() { return mode.startsWith("v5") || v6(); }
    // v6 (docs/ARC3_V6_PREREGISTRATION_2026-11-30.md): v5 + active goal inference (M1), causal effect model (M2), closed-loop planning
    // on a mixed graph (M3), bounded computation and minimax mixed exploration (M4)
    boolean v6() { return mode.startsWith("v6") || v7(); }
    boolean v7() { return mode.startsWith("v7") || v8(); }
    /** v8 (docs/ARC3_V8_PREREGISTRATION_2026-12-01.md): v7 + goal evidence from the frame that shows the completed level. */
    boolean v8() { return mode.startsWith("v8") || v9(); }
    /** v9 (docs/ARC3_V9_PREREGISTRATION_2026-12-02.md): v8 + extended goal hypothesis space (nest, pattern); "v9-nosynth" is v8. */
    boolean v9() { return mode.startsWith("v9") || v10() || v11() || v12(); }
    /** v12 (docs/ARC3_V12_PREREGISTRATION_2026-12-02.md): v9 + concept memory (events, anti-unified schemas). Conditions: v12-b schemas built
     * within a level only (prediction), v12-c semantic memory across levels and, via ARC_CONCEPT_STORE, environments, v12-d + exploration
     * guided by the schemas. Ablations: -noanti (no variables), -nomdl (no consistency check), -nostore (no file). */
    boolean v12() { return mode.startsWith("v12"); }
    boolean conceptsOn() { return v12(); }
    boolean conceptKeep() { return v12() && !mode.startsWith("v12-b"); }
    boolean conceptGuide() { return v12() && mode.startsWith("v12-d"); }
    ConceptMemory sharedConcepts; int conceptGuided = 0;
    void loadConceptStore() { String f = System.getenv("ARC_CONCEPT_STORE"); if (f == null || mode.contains("nostore") || !conceptKeep()) return; try { Path p = Path.of(f); if (Files.exists(p)) sharedConcepts.load(Files.readAllLines(p)); } catch (IOException e) { } }
    void saveConceptStore() { String f = System.getenv("ARC_CONCEPT_STORE"); if (f == null || sharedConcepts == null || mode.contains("nostore") || !conceptKeep()) return; try { Files.write(Path.of(f), sharedConcepts.export()); } catch (IOException e) { } }
    ConceptMemory concepts() { return objects(obs == null ? 0 : obs.levels).concepts; }
    /** v11 (docs/ARC3_V11_PREREGISTRATION_2026-12-02.md): v9 + goal programs written by an LLM (scripts/arc3_llm_goal.py, configured by
     * ARC_LLM_* variables) and certified on the observed completed frames and visited non-winning states; "v11-nollm" is v9. */
    boolean v11() { return mode.startsWith("v11"); }
    boolean llmOn() { return v11() && !mode.contains("nollm") && System.getenv("ARC_LLM_BACKEND") != null; }
    // v11 M11-D: dynamics program written by the LLM, certified on observed transitions; plans toward a pursued LLM goal, verified per step
    int llmDyn = -1, llmPlanFails = 0, dynSyntheses = 0, llmPlans = 0, llmPlanSteps = 0, llmPlanBroken = 0, llmPlanCooldown = 0; public static final int LLM_MAX_DSYNTH = 2, LLM_TRANS = 60;
    final Deque<List<int[]>> llmPredicted = new ArrayDeque<>(); final List<int[][]> failBefore = new ArrayList<>(), failAfter = new ArrayList<>(); final List<String> failCmd = new ArrayList<>();
    void synthesizeDynamics(CognitiveMap map) {
        List<int[][]> b = new ArrayList<>(failBefore), a = new ArrayList<>(failAfter); List<String> c = new ArrayList<>(failCmd); // failures first
        List<String> keys = new ArrayList<>(map.nodes.keySet()); keys.sort(Comparator.comparingLong(ArcAgent::hash64));
        outer: for (int pass = 0; pass < 2; pass++) for (String k : keys) { CognitiveMap.Node n = map.nodes.get(k); // pass 0: changing transitions, pass 1: without effect
            for (int i = 0; i < n.cmd.length; i++) { if (b.size() >= LLM_TRANS) break outer; String t = map.target(k, i); if (t == null || t.equals(CognitiveMap.WIN) || (pass == 0) == t.equals(k)) continue;
                b.add(gridOfKey(k)); c.add(n.cmd[i]); a.add(gridOfKey(t)); } }
        if (b.size() < 5) return; dynSyntheses++; int id = llm.dsynth(b, c, a); if (id >= 0) llmDyn = id;
        if (System.getenv("ARC_GTRACE") != null) System.err.println("llm dynamics " + (id >= 0 ? "certified id=" + id : "not certified") + " on " + b.size() + " transitions");
    }
    /** M11-D: a plan in the LLM dynamics toward the pursued LLM goal program (commands installed in plan, predictions in llmPredicted). */
    boolean llmPlan(String key, int[][] masked) {
        if (llm == null || llmDyn < 0 || !(goalModel instanceof GoalGrammar gg) || llmPlanCooldown > 0) { if (llmPlanCooldown > 0) llmPlanCooldown--; return false; }
        int slot = -1; double best = GoalGrammar.TAU; for (int i = 0; i < llmIds.size(); i++) if (gg.score(GoalGrammar.PX + i) > best) { best = gg.score(GoalGrammar.PX + i); slot = i; } // the most credible LLM goal
        boolean tr = System.getenv("ARC_LTRACE") != null;
        if (slot < 0) { if (tr && steps6 % 50 == 0) { StringBuilder b = new StringBuilder(); for (int i = 0; i < llmIds.size(); i++) b.append(String.format(Locale.ROOT, " llm#%d=%.1f", i, gg.score(GoalGrammar.PX + i))); System.err.println("llmplan step=" + steps6 + " no credible LLM goal:" + b); } return false; }
        double[] ph = gg.phi(masked); if (ph[GoalGrammar.PX + slot] <= 1e-9) { if (tr) System.err.println("llmplan step=" + steps6 + " llm#" + slot + " already satisfied"); return false; } // already satisfied here
        gg.pursue(GoalGrammar.PX + slot);
        List<Integer> simple = new ArrayList<>(); boolean click = false; for (int x : obs.actions) { if (x >= 1 && x <= 5) simple.add(x); if (x == 6) click = true; }
        Object[] r = llm.plan(llmIds.get(slot), llmDyn, masked, simple.stream().mapToInt(Integer::intValue).toArray(), click);
        if (System.getenv("ARC_LTRACE") != null) System.err.println("llmplan step=" + steps6 + " llm#" + slot + " v=" + ph[GoalGrammar.PX + slot] + " -> " + (r == null ? "no plan (" + llm.lastPlanInfo + ")" : ((List<?>) r[0]).size() + " actions " + r[0]));
        if (r == null) { llmPlanCooldown = 40; if (++llmPlanFails >= 5) llmDyn = -1; return false; } // give up this dynamics model after 5 failed searches
        llmPlanFails = 0;
        @SuppressWarnings("unchecked") List<String> acts = (List<String>) r[0]; @SuppressWarnings("unchecked") List<List<int[]>> st = (List<List<int[]>>) r[1];
        if (acts.isEmpty()) { llmPlanCooldown = 40; return false; }
        plan.clear(); planKeys.clear(); llmPredicted.clear(); plan.addAll(acts); llmPredicted.clear(); llmPredicted.addAll(st); llmPlans++; return true;
    }
    LlmGoals llm; final List<Integer> llmIds = new ArrayList<>(); final List<int[][]> winGrids = new ArrayList<>(); int llmSyntheses = 0; public static final int LLM_MAX_SYNTH = 3, LLM_NONWIN = 40, LLM_LEVEL_EVAL = 300;
    /** v11: after a completed level whose frame was observed: unless a registered program already explains this frame (V = 0), ask for a
     * program certified on all completed frames so far and on up to LLM_NONWIN visited states of the level (the state before the win first),
     * then register it with the evidence of the level (its zero frequency among up to LLM_LEVEL_EVAL visited states). */
    void synthesizeAfterWin(CognitiveMap map, int[][] wonMasked, String preKey) {
        if (llm == null || !(goalModel instanceof GoalGrammar gg)) return; winGrids.add(wonMasked);
        if (!llmIds.isEmpty()) { double[] e = gg.external.apply(wonMasked); for (double v : e) if (v <= 1e-9) return; } // already explained
        if (llmSyntheses >= LLM_MAX_SYNTH || gg.nExt >= GoalGrammar.EXT) return; llmSyntheses++;
        List<String> keys = new ArrayList<>(map.nodes.keySet()); keys.sort(Comparator.comparingLong(ArcAgent::hash64)); if (preKey != null && keys.remove(preKey)) keys.add(0, preKey);
        List<int[][]> non = new ArrayList<>(); for (String k : keys) { if (non.size() >= LLM_NONWIN) break; non.add(gridOfKey(k)); }
        int id = llm.synth(winGrids, non); if (id < 0) return;
        Map<String,Integer> dist = preKey == null ? Map.of() : map.distancesTo(preKey); List<String> ev = new ArrayList<>(keys); ev.sort(Comparator.comparingInt(k -> dist.containsKey(k) ? 0 : 1)); // states that led to the win first
        List<int[][]> lv = new ArrayList<>(); int[] d = new int[Math.min(LLM_LEVEL_EVAL, ev.size())]; for (int i = 0; i < d.length; i++) { lv.add(gridOfKey(ev.get(i))); d[i] = dist.getOrDefault(ev.get(i), -1); }
        double[][] v = llm.eval(new int[]{id}, lv); double[] vals = new double[v.length]; for (int i = 0; i < v.length; i++) vals[i] = v[i][0];
        llmIds.add(id); gg.registerExternal(vals, d);
        if (llmDyn < 0 && dynSyntheses < LLM_MAX_DSYNTH) synthesizeDynamics(map); // M11-D
        if (System.getenv("ARC_GTRACE") != null) System.err.println("llm program " + id + " registered as llm#" + (llmIds.size() - 1) + " " + gg.describe());
    }
    /** v10 (docs/ARC3_V10_PREREGISTRATION_2026-12-02.md): v9 + hierarchical family prior ("v10-nolib": analogy within the game only;
     * "v10-nofam": v9). The library pseudo-counts are the families of the goals certified on the 12 real development games by v9
     * (one vote per game: approach_all 7, inside_all 3, pattern 1; r11l had none). */
    boolean v10() { return mode.startsWith("v10"); }
    static final Map<String,Double> LIBRARY = Map.of("approach_all", 7.0, "inside_all", 3.0, "pattern", 1.0);
    boolean synthOn() { return v9() && !mode.contains("nosynth"); }
    /** v8 mechanisms and their ablation flags: M8-G goal evidence from observations (completed frame, informative ordering, levels never
     * start completed), M8-C confirmation of a goal state by its untested non-changing actions, M8-K located click effects. */
    boolean winFrameOn() { return v8() && !mode.contains("nogoal"); }
    boolean confirmOn() { return v8() && !mode.contains("noconfirm"); }
    /** v7: exclusive-selection click rule (control transfer) in the object model; "v7-noselect" is v6 exactly. */
    boolean selectOn() { return v7() && !mode.contains("noselect"); }
    /** v7: width of the hypothesis test (number of candidate goals whose test plan is costed); "v7-narrow" keeps v6's 6. */
    int testWidth() { return v7() && !mode.contains("narrow") ? M_TEST_V7 : M_TEST; }
    boolean causalOn() { return v6() && !mode.equals("v6-v5model"); }
    ObjectModel newObjects() { ObjectModel m = new ObjectModel(causalOn()); if (conceptsOn()) { if (sharedConcepts == null) { sharedConcepts = new ConceptMemory(); sharedConcepts.anti = !mode.contains("noanti"); sharedConcepts.mdl = !mode.contains("nomdl"); loadConceptStore(); } m.concepts = sharedConcepts; } m.select = selectOn(); m.located = v8() && !mode.contains("noloc"); return m; }
    boolean activeOn() { return v6() && !mode.equals("v6-noactive"); }
    boolean replanOn() { return v6() && !mode.equals("v6-noreplan"); }
    boolean transferOn() { return v5() && !mode.equals("v5-notransfer"); }
    boolean grammarOn() { return v5() && !mode.equals("v5-fixedgoal"); }
    boolean metaOn() { return v5() && !mode.equals("v5-nometa"); }
    boolean netOn() { return !mode.endsWith("-nonet"); }
    // RCRN effect-prediction network (modes rcrn, rcrn-reset, rcrn-norel): persists across levels except in rcrn-reset.
    final Map<Integer,ArcNet> nets = new HashMap<>();
    ArcNet net(int level) { int k = mode.equals("rcrn-reset") ? level : 0; return nets.computeIfAbsent(k, x -> new ArcNet(!mode.equals("rcrn-norel"), 7919L * (x + 1) + rnd.nextInt(), v4() ? 3 : 2, v5() ? ArcNet.F + 1 : ArcNet.F)); }
    /** Raw features (ArcNet.F) of a click on a segment; see docs/ARC3_RCRN_PREREGISTRATION_2026-11-29.md. */
    static double[] clickFeatures(CognitiveMap.Seg s, int prior, int twins, double colourFreq, boolean largest, int h, int w) {
        double[] f = new double[ArcNet.F]; f[Math.min(s.colour(), 16)] = 1; f[17] = Math.log(s.area() + 1) / Math.log(2) / 12;
        f[18] = (s.maxX() - s.minX() + 1) / (double) w; f[19] = (s.maxY() - s.minY() + 1) / (double) h; f[20] = s.rect() ? 1 : 0;
        f[21] = Math.log(twins + 1) / Math.log(2) / 6; f[22] = (s.minX() + s.maxX()) / 2.0 / w; f[23] = (s.minY() + s.maxY()) / 2.0 / h; f[24] = colourFreq;
        f[25] = CognitiveMap.onEdge(s, h, w).isEmpty() ? 0 : 1; f[26] = largest ? 1 : 0; f[27 + prior] = 1; f[37] = 1; return f;
    }
    static double[] simpleFeatures(int action) { double[] f = new double[ArcNet.F]; f[27] = 1; f[32 + action - 1] = 1; return f; }
    String stateKey(Obs o) {
        boolean[] mask = mode.equals("graph-nomask") ? null : masks.computeIfAbsent(o.levels, k -> CognitiveMap.statusMask(o.grid));
        return CognitiveMap.key(CognitiveMap.applyMask(o.grid, mask));
    }
    String decideGraph() {
        lastKey = null; lastAction = -1;
        if (obs.state.equals("GAME_OVER")) return "R";
        boolean neural = mode.startsWith("rcrn");
        CognitiveMap map = maps.computeIfAbsent(obs.levels, k -> new CognitiveMap(mode.equals("graph-flat"), rnd, neural ? net(k) : null));
        boolean[] mask = mode.equals("graph-nomask") ? null : masks.computeIfAbsent(obs.levels, k -> CognitiveMap.statusMask(obs.grid));
        int[][] masked = CognitiveMap.applyMask(obs.grid, mask); String key = CognitiveMap.key(masked); startKeys.putIfAbsent(obs.levels, key);
        boolean click = false; List<String> cmds = new ArrayList<>(); List<Integer> groups = new ArrayList<>();
        List<double[]> feats = new ArrayList<>(); List<Integer> kinds = new ArrayList<>();
        for (int a : obs.actions) { if (a == 6) click = true; else if (a >= 1 && a <= 5) { cmds.add("A " + a); groups.add(0); feats.add(simpleFeatures(a)); kinds.add(-1); } }
        if (!map.known(key)) {
            if (click) { List<CognitiveMap.Seg> segs = CognitiveMap.segments(masked); int[] colourCells = new int[17]; Map<String,Integer> twins = new HashMap<>(); int largest = 0;
                for (CognitiveMap.Seg s : segs) { colourCells[Math.min(s.colour(), 16)] += s.area(); twins.merge(s.colour() + ":" + s.area() + ":" + s.rect(), 1, Integer::sum); largest = Math.max(largest, s.area()); }
                for (CognitiveMap.Seg s : segs) { int c = s.cells()[rnd.nextInt(s.cells().length)]; int g = CognitiveMap.group(s); cmds.add("C " + (c % obs.w) + " " + (c / obs.w)); groups.add(g);
                    feats.add(clickFeatures(s, g, twins.get(s.colour() + ":" + s.area() + ":" + s.rect()) - 1, colourCells[Math.min(s.colour(), 16)] / (double) (obs.h * obs.w), s.area() == largest, obs.h, obs.w));
                    kinds.add(Math.min(s.colour(), 16)); } }
            double[][] x = null;
            if (neural) x = net(obs.levels).inputs(feats.toArray(new double[0][]), kinds.stream().mapToInt(i -> i).toArray());
            map.add(key, cmds, groups, x); }
        int a = map.choose(key);
        if (a < 0) { fallbacks++; List<String> all = new ArrayList<>(); for (int x : obs.actions) if (x >= 1 && x <= 5) all.add("A " + x);
            if (click) all.add("C " + rnd.nextInt(Math.max(1, obs.w)) + " " + rnd.nextInt(Math.max(1, obs.h))); return all.isEmpty() ? "R" : all.get(rnd.nextInt(all.size())); }
        lastKey = key; lastAction = a; return map.command(key, a);
    }
    /** Records the observed transition in the map of the level where the action was taken. A return to the level's first
     * frame without GAME_OVER (e.g. the step counter ran out) is treated like a death: retried, closed after two. */
    void observeGraph(Obs prev, Obs now) {
        if (lastKey == null) return; CognitiveMap map = maps.get(prev.levels); if (map == null) return;
        if (now.levels > prev.levels) map.record(lastKey, lastAction, CognitiveMap.WIN);
        else if (now.state.equals("GAME_OVER") || now.levels < prev.levels) map.record(lastKey, lastAction, null);
        else { String k = stateKey(now); if (k.equals(startKeys.get(now.levels)) && !lastKey.equals(k)) map.record(lastKey, lastAction, null); else map.record(lastKey, lastAction, k); }
    }

    // ------------------------------------------------------------------ v4: intention, goal-directed selection, metacognition, undo
    // Modes v4 (complete), v4-nogoal (no intentional inference), v4-norefine (no metacognitive refinement).
    // docs/ARC3_V4_PREREGISTRATION_2026-11-29.md
    final Goal goalModel; final Map<Integer,Integer> refineStage = new HashMap<>(); final Map<Integer,int[][]> firstFrames = new HashMap<>();
    boolean pendingUndo = false, undoBroken = false; String undoExpected; int refinements = 0, timerDeaths = 0; String cachedPhiKey; double[] cachedPhi;
    /** Life awareness: steps since the last reset; lengths of the attempts that ended in a forced reset, per level. */
    int sinceReset = 0; final Map<Integer,List<Integer>> deathTimes = new HashMap<>();
    /** Learned life length of a level: the longest attempt length observed at least twice (a step counter), else unknown. */
    int lifeLength(int level) { List<Integer> d = deathTimes.getOrDefault(level, List.of()); if (d.size() < 2) return Integer.MAX_VALUE; int max = Collections.max(d), same = 0;
        for (int t : d) if (Math.abs(t - max) <= 1) same++; return same >= 2 && max >= 8 ? max : Integer.MAX_VALUE; }
    boolean goalOn() { return v4() && !mode.equals("v4-nogoal"); }
    boolean refineOn() { return v4() && !mode.equals("v4-norefine"); }
    int stage(int level) { return refineStage.getOrDefault(level, 0); }
    /** State abstraction of a level: status bars masked, except after the second metacognitive refinement. */
    boolean[] maskV4(int level, int[][] grid) { return stage(level) >= 2 ? null : masks.computeIfAbsent(level, k -> CognitiveMap.statusMask(grid, v5())); }
    double[] phiOf(String key, int[][] masked) { if (!goalOn()) return null; if (key.equals(cachedPhiKey)) return cachedPhi; cachedPhiKey = key; cachedPhi = goalModel.phi(masked); return cachedPhi; }
    CognitiveMap mapV4(int level) { return maps.computeIfAbsent(level, k -> { CognitiveMap m = new CognitiveMap(false, rnd, netOn() ? net(0) : null, goalOn() ? goalModel : null);
        if (metaOn()) { m.surpriseMomentum = true; m.epistemic = this::epistemic; } return m; }); }
    /** Builds the candidate actions of a new state: simple actions, then clicks on segments (1 point per segment, up to 5 after refinement). */
    void ensureNode(CognitiveMap map, String key, int[][] masked, int level) {
        if (map.known(key)) return; boolean click = false; List<String> cmds = new ArrayList<>(); List<Integer> groups = new ArrayList<>(); List<double[]> feats = new ArrayList<>(); List<Integer> kinds = new ArrayList<>();
        for (int a : obs.actions) { if (a == 6) click = true; else if (a >= 1 && a <= 5) { cmds.add("A " + a); groups.add(0); feats.add(credited(simpleFeatures(a), "A " + a)); kinds.add(-1); } }
        if (click) { List<CognitiveMap.Seg> segs = CognitiveMap.segments(masked); int[] colourCells = new int[17]; Map<String,Integer> twins = new HashMap<>(); int largest = 0; int points = stage(level) >= 1 ? 5 : 1;
            for (CognitiveMap.Seg s : segs) { colourCells[Math.min(s.colour(), 16)] += s.area(); twins.merge(s.colour() + ":" + s.area() + ":" + s.rect(), 1, Integer::sum); largest = Math.max(largest, s.area()); }
            for (CognitiveMap.Seg s : segs) { int g = CognitiveMap.group(s); double[] f = clickFeatures(s, g, twins.get(s.colour() + ":" + s.area() + ":" + s.rect()) - 1, colourCells[Math.min(s.colour(), 16)] / (double) (obs.h * obs.w), s.area() == largest, obs.h, obs.w);
                Set<Integer> chosen = new LinkedHashSet<>(); if (!metaOn() || hedge.arm() == 1) chosen.add(central(s, obs.w)); // stable identity of "the same click" across states (v5: arm 1 only)
                for (int t = 0; t < 4 * points && chosen.size() < Math.min(points, s.area()); t++) chosen.add(s.cells()[rnd.nextInt(s.cells().length)]);
                String desc = "C:" + s.colour(); int gg = v5() && credit(desc) >= 0.5 ? 0 : g; double[] fc = credited(f, desc);
                for (int c : chosen) { cmds.add("C " + (c % obs.w) + " " + (c / obs.w)); groups.add(gg); feats.add(fc); kinds.add(Math.min(s.colour(), 16)); } } }
        if (v5()) for (int i = 0; i < cmds.size(); i++) if (cmds.get(i).startsWith("A ") && credit(cmds.get(i)) >= 0.5) groups.set(i, 0);
        double[][] x = netOn() ? net(0).inputs(feats.toArray(new double[0][]), kinds.stream().mapToInt(i -> i).toArray()) : null;
        map.add(key, cmds, groups, x, phiOf(key, masked));
    }
    /** Cell of the segment closest to the centre of its bounding box. */
    static int central(CognitiveMap.Seg s, int w) { double cx = (s.minX() + s.maxX()) / 2.0, cy = (s.minY() + s.maxY()) / 2.0; int best = s.cells()[0]; double bd = 1e18;
        for (int c : s.cells()) { double d = Math.pow(c % w - cx, 2) + Math.pow(c / w - cy, 2); if (d < bd) { bd = d; best = c; } } return best; }
    boolean momentumOn() { return v4() && !mode.equals("v4-nomomentum"); }
    // ------------------------------------------------------------------ world model and planning in imagination (prospective simulation)
    boolean imagineOn() { return goalOn() && !mode.equals("v4-noimagine"); }
    final Map<Integer,WorldModel> worlds = new HashMap<>(); final Deque<String> plan = new ArrayDeque<>(); final Deque<String> planKeys = new ArrayDeque<>();
    int planCooldown = 0, plansMade = 0, planSteps = 0, planBroken = 0, backoff = 8;
    /** Value of imagined states, cached by 64-bit key hash for the current goal version (speed only). */
    final Map<Long,Double> valueCache = new HashMap<>(); int valueCacheVersion = -1;
    static long hash64(String k) { long h = 1125899906842597L; for (int i = 0; i < k.length(); i++) h = 31 * h + k.charAt(i); return h; }
    double imaginedValue(String key, int[][] g) { if (valueCacheVersion != goalModel.version()) { valueCache.clear(); valueCacheVersion = goalModel.version(); }
        return valueCache.computeIfAbsent(hash64(key), x -> goalModel.value(goalModel.phi(g))); } public static final int IMAGINE_NODES = Integer.parseInt(System.getenv().getOrDefault("ARC_IMAGINE", "1000")), PLAN_COOLDOWN = 8; public static final double PLAN_GAIN = 0.5;
    /** Debug: recompute the imagined grid of a key by replaying the plan in the model. */
    byte[] gridOf(String k, Map<String,String[]> parent, byte[] start, WorldModel wm) { LinkedList<String> acts = new LinkedList<>(); for (String x = k; parent.get(x) != null; x = parent.get(x)[0]) acts.addFirst(parent.get(x)[1]);
        byte[] g = start; for (String c : acts) g = wm.predict(c, g); return g; }
    static final boolean IMAGINE_KNOWN = System.getenv("ARC_IMAGINE_KNOWN") != null; // development comparison only
    WorldModel world(int level) { return worlds.computeIfAbsent(level, k -> new WorldModel(obs.h, obs.w)); }
    /** Greedy best-first search in the learned model from the current state, on the inferred goal value; returns true if a plan
     * toward a predicted state better than the current one by PLAN_GAIN was found (stored in plan / planKeys). */
    boolean imagine(CognitiveMap map, String key, int[][] masked, int level) {
        WorldModel wm = worlds.get(level); if (wm == null || !goalModel.active()) return false;
        List<String> cmds = new ArrayList<>(); CognitiveMap.Node node = map.nodes.get(key); for (String c : node.cmd) if (wm.knows(c)) cmds.add(c); if (cmds.isEmpty()) return false;
        byte[] start = WorldModel.flat(masked); double v0 = map.value(key);
        record Im(String key, byte[] g, double v) {}
        Map<String,String[]> parent = new HashMap<>(); PriorityQueue<Im> pq = new PriorityQueue<>((a, b) -> Double.compare(b.v, a.v));
        String k0 = CognitiveMap.key(masked); parent.put(k0, null); pq.add(new Im(k0, start, v0)); String best = null; double bestV = v0 + PLAN_GAIN; int expanded = 0;
        while (!pq.isEmpty() && expanded < IMAGINE_NODES && parent.size() < 4 * IMAGINE_NODES) { Im cur = pq.poll(); expanded++;
            for (String c : cmds) { byte[] t = wm.predict(c, cur.g); if (t == null || Arrays.equals(t, cur.g)) continue; int[][] tg = WorldModel.grid(t, obs.h, obs.w); String tk = CognitiveMap.key(tg);
                if (parent.containsKey(tk)) continue; parent.put(tk, new String[]{cur.key, c}); double v = imaginedValue(tk, tg); pq.add(new Im(tk, t, v));
                if (v > bestV && (IMAGINE_KNOWN || !map.known(tk))) { bestV = v; best = tk; } } } // imagination targets new states; known ones are reached through the map
        if (best == null) return false;
        LinkedList<String> acts = new LinkedList<>(), keys = new LinkedList<>(); for (String k = best; parent.get(k) != null; k = parent.get(k)[0]) { acts.addFirst(parent.get(k)[1]); keys.addFirst(k); }
        plan.clear(); planKeys.clear(); llmPredicted.clear(); plan.addAll(acts); planKeys.addAll(keys); plansMade++;
        if (System.getenv("ARC_PTRACE") != null && goalModel instanceof GoalModel gm) System.err.printf(Locale.ROOT, "plan lv=%d len=%d v0=%.2f best=%.2f imagined=%d bestPrior=%.3f%n", level, acts.size(), v0, bestV, parent.size(), gm.priorRaw(GoalModel.features(WorldModel.grid(gridOf(best, parent, start, wm), obs.h, obs.w))));
        return true;
    }

    // ------------------------------------------------------------------ v5: transferable object model, surprise, eligibility, metacontrol
    final Hedge hedge;
    final ObjectModel sharedObjects; final Map<Integer,ObjectModel> levelObjects = new HashMap<>();
    /** Object-relative effect rules: one model kept across levels (schema transfer), or one per level (v5-notransfer). */
    ObjectModel objects(int level) { return transferOn() ? sharedObjects : levelObjects.computeIfAbsent(level, k -> newObjects()); }
    /** v6: background memory of a level (last non-mover colour seen at each pixel; -1 = never seen). */
    final Map<Integer,int[]> memories = new HashMap<>();
    int[] memory(int level, int h, int w) { return memories.computeIfAbsent(level, k -> { int[] m = new int[h * w]; Arrays.fill(m, -1); return m; }); }
    final Map<String,Double> credit = new HashMap<>(); final List<String> lifeDescs = new ArrayList<>(); public static final double TRACE = 0.9;
    double credit(String desc) { return transferOn() ? credit.getOrDefault(desc, 0.0) : 0; }
    /** v5 network input: the raw features plus the eligibility credit of the action's descriptor. */
    double[] credited(double[] f, String desc) { if (!v5()) return f; double[] g = Arrays.copyOf(f, ArcNet.F + 1); g[ArcNet.F] = credit(desc); return g; }
    /** Descriptor of an action, relative to objects: "A k", or "C:<colour of the clicked cell>". */
    static String desc(String cmd, int[][] masked) { if (!cmd.startsWith("C ")) return cmd; String[] p = cmd.split(" "); int x = Integer.parseInt(p[1]), y = Integer.parseInt(p[2]);
        return "C:" + (y >= 0 && y < masked.length && x >= 0 && x < masked[0].length ? masked[y][x] : -1); }
    /** Eligibility trace of the winning attempt: descriptor of the t-th of T actions credited lambda^(T-1-t), normalised; older credit decays. */
    void creditWin() { Map<String,Double> e = new HashMap<>(); int T = lifeDescs.size(); for (int t = 0; t < T; t++) e.merge(lifeDescs.get(t), Math.pow(TRACE, T - 1 - t), Double::sum);
        double max = 0; for (double v : e.values()) max = Math.max(max, v); if (max <= 0) return;
        for (String k : new ArrayList<>(credit.keySet())) credit.put(k, credit.get(k) * 0.8);
        for (var x : e.entrySet()) credit.merge(x.getKey(), x.getValue() / max, Math::max); }
    int absOk = 0, absN = 0, objOk = 0, objN = 0, surprises = 0, transitionsV5 = 0, plansV5Goal = 0;
    /** v6: accuracy of each model per kind of action ([0] simple, [1] click): {ok, n}. */
    final int[][] absK = new int[2][2], objK = new int[2][2];
    static int kind(String cmd) { return cmd.startsWith("C ") ? 1 : 0; }
    /** Competing effect models (P1): the absolute table of the level and the object-relative rules; the more accurate one so far wins
     * (v6: per kind of action). */
    int[][] pick(int[][] a, int[][] b) { if (a != null && b != null) return (absOk + 1.0) / (absN + 2.0) >= (objOk + 1.0) / (objN + 2.0) ? a : b; return a != null ? a : b; }
    int[][] pick(int[][] a, int[][] b, String cmd) { if (!v6()) return pick(a, b); int k = kind(cmd);
        if (a != null && b != null) return (absK[k][0] + 1.0) / (absK[k][1] + 2.0) >= (objK[k][0] + 1.0) / (objK[k][1] + 2.0) ? a : b; return a != null ? a : b; }
    int[][] predictCombined(String cmd, int[][] g, byte[] flat, ObjectModel.Scene sc, int level) {
        WorldModel wm = worlds.get(level); byte[] t = wm == null ? null : wm.predict(cmd, flat);
        return pick(t == null ? null : WorldModel.grid(t, g.length, g[0].length), objects(level).predict(cmd, sc), cmd); }
    int[][] curMasked; ObjectModel.Scene curScene; byte[] curFlat; int curLevel; CognitiveMap curMap; // current decision (value of information)
    /** Value of information of untested action i of the current state: 1 if no model predicts its effect, 0.5 if it is predicted to lead
     * to a new state, 0 if it is predicted to change nothing or to lead to a known state. */
    public static final int EPI_K = 24; int epiCalls = 0; // v6: value of information computed for at most EPI_K actions per decision
    double epistemic(CognitiveMap.Node n, int i) {
        if (curMasked == null || curMap == null) return 0;
        if (curScene == null) { curScene = new ObjectModel.Scene(curMasked); curFlat = WorldModel.flat(curMasked); }
        if (conceptGuide() && sharedConcepts != null && n.cmd[i].startsWith("C ")) { String[] cp = n.cmd[i].split(" "); int cx = Integer.parseInt(cp[1]), cy = Integer.parseInt(cp[2]);
            if (cx >= 0 && cy >= 0 && cx < curScene.w && cy < curScene.h) { Double cv = sharedConcepts.epistemicValue(curScene, curScene.segOf[cy * curScene.w + cx]); if (cv != null) { conceptGuided++; return cv; } } }
        if (v6()) { WorldModel wm = worlds.get(curLevel); // cheap test first: an action no model covers has an unknown effect (maximal information)
            if (causalOn() && objects(curLevel).deadly(n.cmd[i], curScene)) return 0;
            if (!(wm != null && wm.knows(n.cmd[i])) && !objects(curLevel).covers(n.cmd[i], curScene)) return 1;
            if (epiCalls++ >= EPI_K) return 0.5; }
        int[][] p = predictCombined(n.cmd[i], curMasked, curFlat, curScene, curLevel); if (p == null) return 1;
        if (Arrays.deepEquals(p, curMasked)) return 0; return curMap.known(CognitiveMap.key(p)) ? 0 : 0.5; }
    /** Executed transition within a level: surprise (before learning: the outcome differs from the remembered one, or no model predicted it),
     * model records, then learning of the object-relative rules. */
    void learnV5(CognitiveMap map, String cmd, int[][] before, int[][] after, String k, int level) {
        String expected = map.target(lastKey, lastAction); byte[] fl = WorldModel.flat(before);
        if (causalOn()) objects(level).memory = memory(level, before.length, before[0].length);
        WorldModel wm = worlds.get(level); byte[] t = wm == null ? null : wm.predict(cmd, fl); int[][] pa = t == null ? null : WorldModel.grid(t, before.length, before[0].length);
        int[][] pb = objects(level).predict(cmd, new ObjectModel.Scene(before)); int[][] pred = pick(pa, pb, cmd);
        if (pa != null) { absN++; if (Arrays.deepEquals(pa, after)) absOk++; } if (pb != null) { objN++; if (Arrays.deepEquals(pb, after)) objOk++; }
        if (v6()) { int kk = kind(cmd); if (pa != null) { absK[kk][1]++; if (Arrays.deepEquals(pa, after)) absK[kk][0]++; } if (pb != null) { objK[kk][1]++; if (Arrays.deepEquals(pb, after)) objK[kk][0]++; } }
        if (System.getenv("ARC_ODEBUG") != null && pb != null && !Arrays.deepEquals(pb, after)) { StringBuilder d = new StringBuilder(); int nd = 0;
            for (int y = 0; y < after.length; y++) for (int x = 0; x < after[0].length; x++) if (pb[y][x] != after[y][x]) { if (nd++ < 6) d.append(x).append(',').append(y).append(':').append(before[y][x]).append('>').append(pb[y][x]).append("/obs").append(after[y][x]).append(' '); }
            System.err.println("odebug " + cmd + " diff=" + nd + " " + d); }
        boolean surprise = expected != null ? !expected.equals(k) : pred == null || !Arrays.deepEquals(pred, after);
        objects(level).observe(cmd, before, after);
        if (causalOn()) objects(level).remember(after, memory(level, after.length, after[0].length));
        map.lastSurprise = surprise; transitionsV5++; if (surprise) surprises++; if (hedge != null) hedge.step(surprise);
    }
    public static final int IMAGINE_V5 = Integer.parseInt(System.getenv().getOrDefault("ARC_IMAGINE5", "300")), IMAGINE_BUDGET = 60000; // imagined states per level (bounds computation, deterministic)
    final Map<Integer,Integer> imagined = new HashMap<>();
    /** Best-first search in imagination with both effect models toward a predicted state that satisfies the pursued goal predicate, or
     * else the predicted new state of highest value (better than the current one by PLAN_GAIN). */
    boolean imagineV5(CognitiveMap map, String key, int[][] masked, int level) {
        if (!goalModel.active() || imagined.getOrDefault(level, 0) >= IMAGINE_BUDGET) return false; CognitiveMap.Node node = map.nodes.get(key); if (node == null) return false;
        double v0 = map.value(key); record Im(String key, int[][] g, double v) {}
        Map<String,String[]> parent = new HashMap<>(); PriorityQueue<Im> pq = new PriorityQueue<>((a, b) -> Double.compare(b.v, a.v));
        String k0 = CognitiveMap.key(masked); parent.put(k0, null); pq.add(new Im(k0, masked, v0)); String best = null; double bestV = v0 + PLAN_GAIN; int expanded = 0; boolean sat = false;
        search:
        while (!pq.isEmpty() && expanded < IMAGINE_V5 && parent.size() < 4 * IMAGINE_V5) { Im cur = pq.poll(); expanded++;
            ObjectModel.Scene sc = new ObjectModel.Scene(cur.g); byte[] fl = WorldModel.flat(cur.g);
            for (String c : node.cmd) { int[][] t = predictCombined(c, cur.g, fl, sc, level); if (t == null || Arrays.deepEquals(t, cur.g)) continue; String tk = CognitiveMap.key(t);
                if (parent.containsKey(tk)) continue; parent.put(tk, new String[]{cur.key, c}); double[] ph = goalModel.phiForValue(t); double v = goalModel.value(ph); pq.add(new Im(tk, t, v));
                if (map.known(tk)) continue; // known states are reached through the map
                if (goalModel.satisfied(ph)) { best = tk; sat = true; break search; }
                if (v > bestV) { bestV = v; best = tk; } } }
        imagined.merge(level, parent.size(), Integer::sum);
        if (best == null) return false; if (sat) plansV5Goal++;
        LinkedList<String> acts = new LinkedList<>(), keys = new LinkedList<>(); for (String k = best; parent.get(k) != null; k = parent.get(k)[0]) { acts.addFirst(parent.get(k)[1]); keys.addFirst(k); }
        plan.clear(); planKeys.clear(); llmPredicted.clear(); plan.addAll(acts); planKeys.addAll(keys); plansMade++;
        if (System.getenv("ARC_PTRACE") != null) System.err.printf(Locale.ROOT, "plan5 lv=%d len=%d v0=%.2f best=%.2f sat=%s imagined=%d goal=%s%n", level, acts.size(), v0, bestV, sat, parent.size(), goalModel.describe());
        return true;
    }
    // ------------------------------------------------------------------ v6: active goal inference and planning on a mixed graph
    public static final int M_TEST_V7 = 24, M_TEST = 6, TEST_EXPANSIONS = 60, TEST_PREDS = 3000, PRED_BUDGET = 20000, REPLANS = 3;
    int steps6 = 0, replanStreak = 0, testPlans = 0, internalErrors = 0, winFrames = 0; boolean idlePlan = false;
    record Plan(List<String> acts, List<String> keys, boolean sat) {}
    /** Grid of a masked state from its key (CognitiveMap.key). */
    static int[][] gridOfKey(String key) { String[] rows = key.split("/"); int[][] g = new int[rows.length][];
        for (int y = 0; y < rows.length; y++) { g[y] = new int[rows[y].length()]; for (int x = 0; x < g[y].length; x++) g[y][x] = rows[y].charAt(x) - 'a'; } return g; }
    /** Best-first search for a plan under the pursued hypothesis. Successors of a state already met in reality follow its observed
     * transitions (M3, Dyna); the other commands are predicted by the more accurate effect model. requireSat: only a predicted new
     * state that satisfies the hypothesis is a target; otherwise also the best value improvement (as v5). */
    Plan search(CognitiveMap map, String key, int[][] masked, int level, boolean requireSat, int maxExp, int maxPred) {
        CognitiveMap.Node node0 = map.nodes.get(key); if (node0 == null) return null;
        double v0 = map.value(key); record Im(String key, int[][] g, double v) {}
        Map<String,String[]> parent = new HashMap<>(); PriorityQueue<Im> pq = new PriorityQueue<>((a, b) -> Double.compare(b.v, a.v));
        String k0 = CognitiveMap.key(masked); parent.put(k0, null); pq.add(new Im(k0, masked, v0)); String best = null; double bestV = v0 + PLAN_GAIN; int expanded = 0, preds = 0; boolean sat = false;
        search:
        while (!pq.isEmpty() && expanded < maxExp && parent.size() < 4 * maxExp && preds < maxPred) { Im cur = pq.poll(); expanded++;
            List<String[]> succ = new ArrayList<>(); Set<String> covered = new HashSet<>(); Map<String,int[][]> grids = new HashMap<>();
            CognitiveMap.Node kn = replanOn() ? map.nodes.get(cur.key) : null;
            if (kn != null) for (int i = 0; i < kn.cmd.length; i++) { if (map.dead(cur.key, i)) { covered.add(kn.cmd[i]); continue; } String tk = map.target(cur.key, i); if (tk == null || CognitiveMap.WIN.equals(tk)) continue; covered.add(kn.cmd[i]);
                if (!tk.equals(cur.key) && map.known(tk)) succ.add(new String[]{kn.cmd[i], tk}); }
            ObjectModel.Scene sc = null; byte[] fl = null;
            for (String c : node0.cmd) { if (covered.contains(c) || preds >= maxPred) continue; if (sc == null) { sc = new ObjectModel.Scene(cur.g); fl = WorldModel.flat(cur.g); }
                if (causalOn() && objects(level).deadly(c, sc)) continue; // learned danger
                preds++; int[][] t = predictCombined(c, cur.g, fl, sc, level); if (t == null || Arrays.deepEquals(t, cur.g)) continue; String tk = CognitiveMap.key(t); grids.put(tk, t); succ.add(new String[]{c, tk}); }
            for (String[] e : succ) { String tk = e[1]; if (parent.containsKey(tk)) continue; int[][] t = grids.containsKey(tk) ? grids.get(tk) : gridOfKey(tk);
                parent.put(tk, new String[]{cur.key, e[0]}); double[] ph = goalModel.phiForValue(t); double v = goalModel.value(ph); pq.add(new Im(tk, t, v));
                if (map.known(tk)) continue; // a known state that satisfied the hypothesis did not complete the level; known states are not targets
                if (goalModel.satisfied(ph)) { best = tk; sat = true; break search; }
                if (!requireSat && v > bestV) { bestV = v; best = tk; } } }
        imagined.merge(level, parent.size(), Integer::sum);
        if (best == null) return null;
        LinkedList<String> acts = new LinkedList<>(), keys = new LinkedList<>(); for (String k = best; parent.get(k) != null; k = parent.get(k)[0]) { acts.addFirst(parent.get(k)[1]); keys.addFirst(k); }
        return new Plan(acts, keys, sat);
    }
    void install(Plan p) { plan.clear(); planKeys.clear(); llmPredicted.clear(); plan.addAll(p.acts()); planKeys.addAll(p.keys()); plansMade++; if (p.sat()) plansV5Goal++; }
    /** M1: choose the hypothesis to pursue by the index p/c (Weitzman): among the M most probable testable hypotheses, the one with the
     * highest log posterior score minus log of the length of the plan that satisfies it; then plan for it. Without a testable one,
     * the most credible hypothesis (if any) is pursued by value ascent. */
    boolean planV6(CognitiveMap map, String key, int[][] masked, int level) {
        if (imagined.getOrDefault(level, 0) >= IMAGINE_BUDGET) return false;
        if (activeOn() && goalModel instanceof GoalGrammar gg) {
            int bestK = -1; double bestIdx = Double.NEGATIVE_INFINITY; Plan bestPlan = null;
            for (int k : gg.candidates(map.phi(key), testWidth(), steps6)) { gg.pursue(k); Plan p = search(map, key, masked, level, true, TEST_EXPANSIONS, TEST_PREDS);
                if (p != null) { double idx = gg.score(k) - Math.log(p.acts().size() + 1); if (idx > bestIdx) { bestIdx = idx; bestK = k; bestPlan = p; } } }
            if (bestK >= 0) { gg.pursue(bestK); install(bestPlan); testPlans++;
                if (System.getenv("ARC_PTRACE") != null) System.err.printf(Locale.ROOT, "plan6 test lv=%d step=%d h=%s score=%.1f len=%d acts=%s nodes=%d since=%d%n", level, steps6, GoalGrammar.name(bestK), gg.score(bestK), bestPlan.acts().size(), bestPlan.acts(), map.size(), sinceReset);
                return true; }
            gg.pursue(gg.mostCredible());
            if (v8() && gg.pursued() >= 0 && gg.satisfied(map.phi(key))) { idlePlan = true; return false; } // v8: nothing to gain here; the state's untested actions are explored
        }
        if (!goalModel.active()) return false;
        Plan p = search(map, key, masked, level, false, IMAGINE_V5, PRED_BUDGET); if (p == null) return false; install(p);
        if (System.getenv("ARC_PTRACE") != null) { double[] ph = map.phi(key); int pk = goalModel instanceof GoalGrammar g2 ? g2.pursued() : -1; double[] pe = goalModel.phiForValue(gridOfKey(p.keys().get(p.keys().size() - 1)));
            System.err.printf(Locale.ROOT, "plan6 value lv=%d step=%d len=%d sat=%s Vnow=%.1f Vend=%.1f imagined=%d goal=%s%n", level, steps6, p.acts().size(), p.sat(), ph == null || pk < 0 ? -1 : ph[pk], pk < 0 ? -1 : pe[pk], imagined.getOrDefault(level, 0), goalModel.describe()); }
        return true;
    }
    /** v8: index of an untested simple action of state key that no model predicts to change the state (a confirmation such as a
     * "submit" key: it has no visible effect elsewhere, but may complete the level in a goal state), or -1. */
    int confirmation(CognitiveMap map, String key, int[][] masked, int level) {
        CognitiveMap.Node n = map.nodes.get(key); if (n == null) return -1; ObjectModel.Scene sc = null; byte[] fl = null;
        for (int i = 0; i < n.cmd.length; i++) { if (!n.cmd[i].startsWith("A ") || n.status[i] != CognitiveMap.UNTESTED || n.deaths[i] > 0) continue;
            if (sc == null) { sc = new ObjectModel.Scene(masked); fl = WorldModel.flat(masked); }
            int[][] p = predictCombined(n.cmd[i], masked, fl, sc, level); if (p == null || Arrays.deepEquals(p, masked)) return i; }
        return -1; }
    int confirms = 0;
    String decideV4() {
        lastKey = null; lastAction = -1; int confirm = -1;
        if (obs.state.equals("GAME_OVER")) { CognitiveMap m = maps.get(obs.levels); if (m != null) m.history.clear(); plan.clear(); planKeys.clear(); llmPredicted.clear(); if (v5()) goalModel.newAttempt(); return "R"; }
        int level = obs.levels; CognitiveMap map = mapV4(level); boolean levelStart = !firstFrames.containsKey(level); firstFrames.putIfAbsent(level, obs.grid);
        int[][] masked = CognitiveMap.applyMask(obs.grid, maskV4(level, obs.grid)); String key = CognitiveMap.key(masked);
        startKeys.putIfAbsent(level, CognitiveMap.key(CognitiveMap.applyMask(firstFrames.get(level), maskV4(level, firstFrames.get(level)))));
        ensureNode(map, key, masked, level);
        if (levelStart && winFrameOn() && goalModel instanceof GoalGrammar gg) gg.levelStart(map.phi(key)); // v8: a level never starts completed
        boolean undoAvail = false; for (int a : obs.actions) if (a == 7) undoAvail = true; map.undo = undoAvail && !undoBroken;
        map.momentum = momentumOn(); int life = lifeLength(level); map.remaining = life == Integer.MAX_VALUE ? Integer.MAX_VALUE : life - sinceReset;
        if (v5()) { curMasked = masked; curScene = null; curLevel = level; curMap = map; if (metaOn()) map.momentum = hedge.arm() == 1;
            if (grammarOn() && map.simpleTried(key)) goalModel.notGoal(level + ":" + key, map.phi(key)); } // a reached state that did not complete the level
        if (v6()) { steps6++; epiCalls = 0;
            if (causalOn()) { int[] mem = memory(level, masked.length, masked[0].length); objects(level).remember(masked, mem); objects(level).memory = mem; }
            if (goalModel instanceof GoalGrammar gg && activeOn() && gg.pursued() >= 0 && gg.satisfied(map.phi(key))) { // test done: satisfied without completing the level
                if (System.getenv("ARC_STRACE") != null) System.err.println("satisfied lv=" + level + " step=" + steps6 + " h=" + GoalGrammar.name(gg.pursued()) + " score=" + String.format(Locale.ROOT, "%.1f", gg.score(gg.pursued())));
                if (confirmOn()) confirm = confirmation(map, key, masked, level); // v8: first try the state's untested actions that would leave it unchanged (a confirmation)
                if (confirm < 0) gg.tested(steps6); plan.clear(); planKeys.clear(); llmPredicted.clear(); } }
        int a = -3;
        if (confirm < 0 && llmOn() && plan.isEmpty()) llmPlan(key, masked); // v11 M11-D (falls back to the usual planning when no plan)
        if (confirm >= 0) { a = confirm; confirms++; }
        else if (imagineOn()) { // follow or make a plan in imagination; abandon it as soon as reality disagrees (checked in observeV4)
            if (plan.isEmpty() && planCooldown-- <= 0) { idlePlan = false; if (!(v6() ? planV6(map, key, masked, level) : v5() ? imagineV5(map, key, masked, level) : imagine(map, key, masked, level))) { if (idlePlan) planCooldown = 0; else { planCooldown = backoff; backoff = Math.min(64, backoff * 2); } } else backoff = PLAN_COOLDOWN; }
            if (!plan.isEmpty()) { String c = plan.peekFirst(); int idx = v5() ? map.ensureCommand(key, c) : Arrays.asList(map.nodes.get(key).cmd).indexOf(c);
                if (idx >= 0) { plan.pollFirst(); planSteps++; a = idx; } else { plan.clear(); planKeys.clear(); llmPredicted.clear(); } } }
        if (a == -3) a = map.choose(key);
        if (System.getenv("ARC_VTRACE") != null && goalOn() && goalModel instanceof GoalModel gm) { double[] ph = map.phi(key); System.err.printf(Locale.ROOT, "vtrace lv=%d nodes=%d since=%d life=%d value=%.2f prior=%.3f dyn=%s a=%d%n", level, map.size(), sinceReset, lifeLength(level),
            map.value(key), ph == null ? -1 : gm.priorRaw(ph), java.util.stream.IntStream.range(0, 16).filter(c -> gm.dynamic[c]).boxed().toList(), a); }
        if (a == CognitiveMap.UNDO) { pendingUndo = true; undoExpected = map.history.get(map.history.size() - 1); return "A 7"; }
        if (a < 0 && refineOn() && stage(level) < 2) { // metacognition: the explored world is closed without success -> refine actions, then perception
            refineStage.put(level, stage(level) + 1); refinements++; maps.remove(level); startKeys.remove(level); worlds.remove(level); plan.clear(); planKeys.clear(); llmPredicted.clear(); return decideV4(); }
        if (a < 0) { fallbacks++; map.history.clear(); List<String> all = new ArrayList<>(); boolean click = false; for (int x : obs.actions) { if (x >= 1 && x <= 5) all.add("A " + x); if (x == 6) click = true; }
            if (click) all.add("C " + rnd.nextInt(Math.max(1, obs.w)) + " " + rnd.nextInt(Math.max(1, obs.h))); return all.isEmpty() ? "R" : all.get(rnd.nextInt(all.size())); }
        lastKey = key; lastAction = a; map.history.add(key); return map.command(key, a);
    }
    void observeV4(String cmd, Obs prev, Obs now) {
        CognitiveMap map = maps.get(prev.levels);
        // life awareness: count steps since the last reset; record the length of attempts that end in a forced reset
        boolean forced = now.state.equals("GAME_OVER") && now.levels == prev.levels;
        if (forced) deathTimes.computeIfAbsent(prev.levels, k -> new ArrayList<>()).add(sinceReset + 1);
        boolean timerDeath = forced && lifeLength(prev.levels) != Integer.MAX_VALUE && sinceReset + 1 >= lifeLength(prev.levels) - 1;
        if (timerDeath) timerDeaths++;
        sinceReset = cmd.equals("R") || now.levels != prev.levels ? 0 : sinceReset + 1;
        if (sharedConcepts != null && (cmd.equals("R") || now.levels != prev.levels || now.state.equals("GAME_OVER"))) { sharedConcepts.resetLife(); if (now.levels != prev.levels && !conceptKeep()) sharedConcepts.forget(); }
        if (goalOn() && !cmd.equals("R") && now.levels == prev.levels && !now.state.equals("GAME_OVER") && map != null) { // dynamic colours (for the Gestalt prior)
            boolean[] mk = maskV4(prev.levels, prev.grid);
            for (int y = 0; y < Math.min(prev.h, now.h); y++) for (int x = 0; x < Math.min(prev.w, now.w); x++) { if (mk != null && mk[y * prev.w + x]) continue;
                if (prev.grid[y][x] != now.grid[y][x]) { goalModel.markDynamic(prev.grid[y][x]); goalModel.markDynamic(now.grid[y][x]); } } }
        if (v5()) { if (cmd.equals("R")) lifeDescs.clear(); else if (!cmd.equals("A 7")) lifeDescs.add(desc(cmd, CognitiveMap.applyMask(prev.grid, maskV4(prev.levels, prev.grid)))); }
        if (pendingUndo) { pendingUndo = false; if (map == null) return;
            String k = CognitiveMap.key(CognitiveMap.applyMask(now.grid, maskV4(now.levels, now.grid)));
            if (now.levels == prev.levels && k.equals(undoExpected)) map.history.remove(map.history.size() - 1); else { undoBroken = true; map.history.clear(); } return; }
        if (lastKey == null || map == null) return;
        if (now.levels != prev.levels || now.state.equals("GAME_OVER")) { plan.clear(); planKeys.clear(); llmPredicted.clear(); }
        if (now.levels != prev.levels) { backoff = PLAN_COOLDOWN; planCooldown = 0; replanStreak = 0; }
        if (now.levels > prev.levels) { map.record(lastKey, lastAction, CognitiveMap.WIN);
            if (v5()) { if (transferOn()) creditWin(); else if (hedge != null) hedge.reset(); lifeDescs.clear(); }
            if (goalOn()) { double[] won = winFrameOn() && now.penult != null ? goalModel.phi(CognitiveMap.applyMask(now.penult, maskV4(prev.levels, prev.grid))) : null; // v8: the completed level, as observed
                if (won != null) winFrames++;
                goalModel.onWin(map.distancesTo(lastKey), map.phiMap(), won);
                if (llmOn() && won != null) synthesizeAfterWin(map, CognitiveMap.applyMask(now.penult, maskV4(prev.levels, prev.grid)), lastKey); // v11
                goalModel.newLevel();
                if (System.getenv("ARC_GTRACE") != null) System.err.println("win lv=" + prev.levels + " step=" + steps6 + " frame=" + (won != null) + " " + goalModel.describe()); } }
        else if (timerDeath) { } // the step counter ran out: not the action's fault
        else if (causalOn() && now.state.equals("GAME_OVER") && now.levels == prev.levels && !cmd.equals("R")) { objects(prev.levels).learnDeath(cmd, CognitiveMap.applyMask(prev.grid, maskV4(prev.levels, prev.grid))); map.record(lastKey, lastAction, null);
            if (activeOn() && goalModel instanceof GoalGrammar gg && gg.pursued() >= 0) gg.tested(steps6); } // dying while testing a hypothesis: release it for a while
        else if (now.state.equals("GAME_OVER") || now.levels < prev.levels) map.record(lastKey, lastAction, null);
        else { int[][] masked = CognitiveMap.applyMask(now.grid, maskV4(now.levels, now.grid)); String k = CognitiveMap.key(masked);
            if (v5()) learnV5(map, map.command(lastKey, lastAction), CognitiveMap.applyMask(prev.grid, maskV4(prev.levels, prev.grid)), masked, k, prev.levels);
            if (!llmPredicted.isEmpty()) { List<int[]> want = llmPredicted.pollFirst(); llmPlanSteps++; // v11 M11-D: verified execution
                if (!LlmGoals.same(want, LlmGoals.objects(masked))) { llmPlanBroken++; plan.clear(); llmPredicted.clear(); llmPlanCooldown = 0;
                    if (failCmd.size() < 20) { failBefore.add(CognitiveMap.applyMask(prev.grid, maskV4(prev.levels, prev.grid))); failCmd.add(map.command(lastKey, lastAction)); failAfter.add(masked); }
                    if (failCmd.size() >= 3 && dynSyntheses < LLM_MAX_DSYNTH) { llmDyn = -1; synthesizeDynamics(map); failBefore.clear(); failAfter.clear(); failCmd.clear(); } } }
            if (imagineOn()) { world(prev.levels).observe(map.command(lastKey, lastAction), CognitiveMap.applyMask(prev.grid, maskV4(prev.levels, prev.grid)), masked);
                if (!planKeys.isEmpty()) { String expected = planKeys.pollFirst();
                    if (!expected.equals(k)) { planBroken++; plan.clear(); planKeys.clear(); llmPredicted.clear();
                        if (System.getenv("ARC_STRACE") != null) { int nd = 0; for (int i = 0; i < Math.min(expected.length(), k.length()); i++) if (expected.charAt(i) != k.charAt(i)) nd++; System.err.println("broken lv=" + prev.levels + " step=" + steps6 + " cmd=" + map.command(lastKey, lastAction) + " diffpx=" + nd + " left=" + plan.size()); } // M3: learn, then replan at once; after REPLANS failures in a row, wait longer and longer (arbitration by reliability)
                        planCooldown = replanOn() ? (replanStreak < REPLANS ? 0 : Math.min(64, PLAN_COOLDOWN << Math.min(3, replanStreak - REPLANS))) : PLAN_COOLDOWN; replanStreak++; }
                    else if (planKeys.isEmpty()) replanStreak = 0; } }
            if (k.equals(startKeys.get(now.levels)) && !lastKey.equals(k)) { map.record(lastKey, lastAction, null); map.history.clear(); } else map.record(lastKey, lastAction, k, phiOf(k, masked)); }
    }

    /** A uniformly random available command (v6 fallback after an internal error). */
    String randomCommand() { List<String> all = new ArrayList<>(); boolean click = false; if (obs.state.equals("GAME_OVER")) return "R";
        for (int x : obs.actions) { if (x >= 1 && x <= 5) all.add("A " + x); if (x == 6) click = true; }
        if (click) all.add("C " + rnd.nextInt(Math.max(1, obs.w)) + " " + rnd.nextInt(Math.max(1, obs.h))); return all.isEmpty() ? "R" : all.get(rnd.nextInt(all.size())); }
    /** Choose the next command: "R", "A k" or "C x y". */
    String decide() {
        if (v4()) return decideV4();
        if (graphMode()) return decideGraph();
        if (obs.state.equals("GAME_OVER")) return "R";
        long sh = hash(obs.grid); visits.merge(sh, 1, Integer::sum); Set<String> done = tried.computeIfAbsent(sh, k -> new HashSet<>());
        List<String> simple = new ArrayList<>(); boolean click = false;
        for (int a : obs.actions) { if (a == 6) click = true; else if (a >= 1 && a <= 5) simple.add("A " + a); } // ACTION7 (undo) never chosen
        if (mode.equals("random")) { List<String> all = new ArrayList<>(simple); if (click) all.add("C"); String c = all.get(rnd.nextInt(all.size()));
            return c.equals("C") ? "C " + rnd.nextInt(Math.max(1, obs.w)) + " " + rnd.nextInt(Math.max(1, obs.h)) : c; }
        // 1. Plan in the learned causal model (controlled object, learned vectors, learned blocking colours).
        if (mode.equals("full") && controlled != null && !vector.isEmpty()) { String plan = planMove(); if (plan != null) return plan; }
        // 2. Novelty: untried simple actions in this exact state, then clicks on untried object classes / objects.
        List<String> cand = new ArrayList<>(); for (String a : simple) if (!done.contains(a)) cand.add(a);
        if (click) {
            if (mode.equals("uniformclick")) { for (int k = 0; k < 6; k++) cand.add("C " + rnd.nextInt(Math.max(1, obs.w)) + " " + rnd.nextInt(Math.max(1, obs.h))); }
            else { List<Obj> order = new ArrayList<>(objs);
                order.sort(Comparator.comparingDouble(o -> clickPriority(o)));
                for (Obj o : order) { int c = o.cells[o.cells.length / 2]; String cmd = "C " + (c % obs.w) + " " + (c / obs.w); if (!done.contains(cmd)) cand.add(cmd); } } }
        if (!cand.isEmpty()) { String c = mode.equals("uniformclick") || !click ? cand.get(rnd.nextInt(Math.min(cand.size(), Math.max(1, simple.size())))) : cand.get(0);
            if (!click && cand.size() > 1) c = cand.get(rnd.nextInt(cand.size())); done.add(c); return c; }
        // 3. Everything tried here: pick uniformly among available commands (fallback), never undo.
        List<String> all = new ArrayList<>(simple); if (click && !objs.isEmpty()) { Obj o = objs.get(rnd.nextInt(objs.size())); int c = o.cells[0]; all.add("C " + (c % obs.w) + " " + (c / obs.w)); }
        if (all.isEmpty()) return "R"; return all.get(rnd.nextInt(all.size()));
    }
    /** Lower = clicked earlier: classes associated with level-ups, then never-tried classes, then classes that changed the frame. */
    double clickPriority(Obj o) {
        int[] s = clickStats.getOrDefault(o.cls(), new int[3]); double p = 0;
        if (mode.equals("full")) { p -= 100 * s[2]; p -= 3 * goalVotes[o.colour]; }
        if (s[0] == 0) p -= 10; else p -= 5.0 * s[1] / s[0];
        return p + o.size / 4096.0;
    }
    /** BFS over the controlled object's position in the learned model, toward goal colours (intent) or unvisited positions. */
    String planMove() {
        Obj me = find(objs, controlled); if (me == null) return null; int h = obs.h, w = obs.w;
        int[][] g = obs.grid; boolean[] mine = new boolean[h * w]; List<Integer> foot = new ArrayList<>(); for (Obj o : body(objs, me)) for (int c : o.cells) { mine[c] = true; foot.add(c); }
        int ox = me.minX, oy = me.minY; int[] rel = new int[foot.size()]; for (int i = 0; i < rel.length; i++) { int c = foot.get(i); rel[i] = (c / w - oy + 2048) * 8192 + (c % w - ox + 2048); }
        // Object-centric novelty: position together with the body's appearance (colours + shapes of its parts).
        long sig = 0; List<Obj> parts = body(objs, me); for (Obj b : parts) sig += b.colour * 1_000_003L + b.shape;
        final long bodySig = sig * 31 + sceneSignature(objs, new HashSet<>(parts)) * 1_000_000_007L;
        visitedPos.add(((long) ox * 4096 + oy) ^ bodySig);
        boolean anyGoal = false; for (int v : goalVotes) if (v > 0) anyGoal = true;
        Map<Long,long[]> parent = new HashMap<>(); Deque<long[]> q = new ArrayDeque<>(); q.add(new long[]{ox, oy}); parent.put((long) ox * 4096 + oy, null);
        long scene = sceneSignature(objs, new HashSet<>(parts)); int retryAction = -1;
        long[] target = null, novel = null; int expanded = 0;
        while (!q.isEmpty() && expanded++ < 20000) {
            long[] cur = q.poll(); int x = (int) cur[0], y = (int) cur[1]; long key = (long) x * 4096 + y;
            if (key != (long) ox * 4096 + oy) {
                boolean goal = false; if (anyGoal) for (int r : rel) { int yy = y + r / 8192 - 2048, xx = x + r % 8192 - 2048; if (xx >= 0 && yy >= 0 && xx < w && yy < h && goalVotes[g[yy][xx]] > 0 && !mine[yy * w + xx]) goal = true; }
                if (goal) { target = cur; retryAction = -1; break; }
                if (novel == null && !anyGoal && !visitedPos.contains(key ^ bodySig)) novel = cur; } // keep searching: retries outrank novelty
            for (var e : vector.entrySet()) { int nx = x + e.getValue()[0], ny = y + e.getValue()[1]; long nk = (long) nx * 4096 + ny; if (parent.containsKey(nk)) continue;
                boolean ok = true; for (int r : rel) { int yy = ny + r / 8192 - 2048, xx = nx + r % 8192 - 2048; if (xx < 0 || yy < 0 || xx >= w || yy >= h) { ok = false; break; }
                    int col = g[yy][xx]; if (!mine[yy * w + xx] && blocked(col)) { ok = false; break; } }
                if (!ok) { // context-dependent block: retry if the stable scene changed since the last refusal here
                    boolean salientBlock = false; for (int r : rel) { int yy = ny + r / 8192 - 2048, xx = nx + r % 8192 - 2048;
                        if (xx >= 0 && yy >= 0 && xx < w && yy < h && !mine[yy * w + xx] && blocked(g[yy][xx]) && deadlyVotes[g[yy][xx]] == 0 && salient(g[yy][xx], g)) salientBlock = true; }
                    if (salientBlock && retryAction < 0 && !refused.contains(scene * 31 + ((long) x * 4096 + y) * 8 + e.getKey())) { target = cur; retryAction = e.getKey(); }
                    continue; }
                parent.put(nk, new long[]{x, y, e.getKey()}); q.add(new long[]{nx, ny}); }
            if (target != null && retryAction < 0) break; }
        if (target == null) target = novel;
        if (target == null) return null;
        if (retryAction >= 0 && target[0] == ox && target[1] == oy) return "A " + retryAction;
        long k = target[0] * 4096 + target[1]; int first = -1;
        while (true) { long[] p = parent.get(k); if (p == null) break; first = (int) p[2]; long pk = p[0] * 4096 + p[1]; if (pk == (long) ox * 4096 + oy) break; k = pk; }
        return first < 0 ? null : "A " + first;
    }
    /** Update models after executing cmd: prev = objects before, now = new observation. */
    void observe(String cmd, Obs prevObs, List<Obj> prevObjs, Obs now) {
        if (v4()) { observeV4(cmd, prevObs, now); obs = now; return; }
        if (graphMode()) { observeGraph(prevObs, now); obs = now; return; }
        bg = background(now.grid); List<Obj> cur = segment(now.grid, bg);
        if (prevObs.levels == now.levels && !cmd.equals("R")) track(prevObjs, cur); else for (Obj o : cur) o.id = nextId++;
        boolean died = now.state.equals("GAME_OVER");
        if (prevObs.levels == now.levels && !cmd.equals("R")) { var a = classesByColour(prevObjs); var b = classesByColour(cur); volatileSteps++;
            for (int c = 0; c < 16; c++) if (!Objects.equals(a.get(c), b.get(c))) volatileChanges[c]++; }
        if (cmd.startsWith("A ") && controlled != null) { Obj me0 = find(prevObjs, controlled); if (me0 != null) sceneNow = sceneSignature(prevObjs, new HashSet<>(body(prevObjs, me0))); }
        if (cmd.startsWith("A ")) learnMove(prevObjs, cur, Integer.parseInt(cmd.substring(2)), prevObs.grid, died);
        if (cmd.startsWith("C ")) { String[] p = cmd.split(" "); int x = Integer.parseInt(p[1]), y = Integer.parseInt(p[2]);
            for (Obj o : prevObjs) for (int c : o.cells) if (c == y * prevObs.w + x) { int[] s = clickStats.computeIfAbsent(o.cls(), k -> new int[3]); s[0]++; if (hash(now.grid) != hash(prevObs.grid)) s[1]++; if (now.levels > prevObs.levels) s[2]++; } }
        if (now.levels > prevObs.levels) { // intentional inference: what the controlled object touched / what was clicked when the level was won
            if (mode.equals("full") && cmd.startsWith("A ") && controlled != null) { Obj me = find(prevObjs, controlled); int[] v = vector.get(Integer.parseInt(cmd.substring(2)));
                if (me != null && v != null) { Set<Integer> own = new HashSet<>(); for (Obj b : body(prevObjs, me)) for (int c : b.cells) own.add(c);
                    for (int c : own) { int x = c % prevObs.w + v[0], y = c / prevObs.w + v[1]; if (x >= 0 && y >= 0 && y < prevObs.h && x < prevObs.w && !own.contains(y * prevObs.w + x)) { int col = prevObs.grid[y][x]; if (passVotes[col] <= blockVotes[col] || col != bg) goalVotes[col]++; } } } }
            tried.clear(); visits.clear(); visitedPos.clear(); }
        obs = now; objs = cur;
    }
    // ------------------------------------------------------------------ main loop
    /** Diagnostic hook for oracle experiments (null in every autonomous run; set only from the test tree). */
    static java.util.function.Consumer<ArcAgent> ORACLE_HOOK = null;
    public static void main(String[] args) throws Throwable {
        String python = args[0], bridge = args[1]; Path work = Path.of(args[2]); String game = args[3]; int budget = Integer.parseInt(args[4]); long seed = Long.parseLong(args[5]); String mode = args[6];
        var pb = new ProcessBuilder(python, bridge, game).directory(work.toFile()).redirectError(ProcessBuilder.Redirect.DISCARD); Process p = pb.start();
        var in = new BufferedReader(new InputStreamReader(p.getInputStream())); var out = new PrintWriter(new OutputStreamWriter(p.getOutputStream()), true); var json = new ObjectMapper();
        ArcAgent agent = new ArcAgent(seed, mode); if (ORACLE_HOOK != null) ORACLE_HOOK.accept(agent); Obs o = read(in, json); agent.bg = background(o.grid); agent.objs = agent.segment(o.grid, agent.bg); for (Obj ob : agent.objs) ob.id = agent.nextId++; agent.obs = o;
        PrintWriter log = System.getenv("ARC_LOG") == null ? null : new PrintWriter(new FileWriter(System.getenv("ARC_LOG")), true); // development diagnostics only
        int actions = 0, maxLevels = 0; List<Integer> levelAt = new ArrayList<>(); int errors = 0; long t0 = System.currentTimeMillis();
        while (actions < budget && !o.state.equals("WIN")) {
            String cmd; try { cmd = agent.decide(); } catch (Throwable t) { if (!agent.v6()) throw t; agent.internalErrors++; if (System.getenv("ARC_ERRTRACE") != null) t.printStackTrace(); cmd = agent.randomCommand(); } // v6: an internal error never ends the game
            out.println(cmd); Obs n = read(in, json); actions++;
            if (log != null && n != null) { StringBuilder g = new StringBuilder(); for (int[] row : n.grid) for (int v : row) g.append(Integer.toHexString(v));
                log.println("{\"t\":" + actions + ",\"cmd\":\"" + cmd + "\",\"state\":\"" + n.state + "\",\"levels\":" + n.levels + ",\"h\":" + n.h + ",\"w\":" + n.w + ",\"grid\":\"" + g + "\"}"); }
            if (n == null) { errors++; if (errors > 50) break; continue; }
            try { agent.observe(cmd, o, agent.objs, n); } catch (Throwable t) { if (!agent.v6()) throw t; agent.internalErrors++; if (System.getenv("ARC_ERRTRACE") != null) t.printStackTrace(); agent.obs = n; agent.lastKey = null; agent.plan.clear(); agent.planKeys.clear(); }
            if (System.getenv("ARC_TRACE") != null && actions <= Integer.parseInt(System.getenv("ARC_TRACE"))) { Obj me = agent.controlled == null ? null : find(agent.objs, agent.controlled);
                StringBuilder b = new StringBuilder(); for (int c = 0; c < 16; c++) if (agent.blockVotes[c] + agent.passVotes[c] + agent.deadlyVotes[c] > 0) b.append(c).append(":").append(agent.blockVotes[c]).append("/").append(agent.passVotes[c]).append("/").append(agent.deadlyVotes[c]).append(" ");
                System.err.println(actions + " " + cmd + " state=" + n.state + " lv=" + n.levels + " me=" + (me == null ? "-" : me.minX + "," + me.minY) + " vec=" + agent.vector.keySet() + " block/pass/dead " + b + " body=" + (me == null ? "-" : agent.body(agent.objs, me).stream().map(Obj::cls).toList())); }
            if (n.levels > maxLevels) { maxLevels = n.levels; levelAt.add(actions); }
            o = n;
        }
        out.println("Q"); p.waitFor(); if (log != null) log.close(); agent.saveConceptStore();
        if (System.getenv("ARC_WTRACE") != null) for (var e : agent.worlds.entrySet()) System.err.println("world lv=" + e.getKey() + " " + e.getValue().summary());
        if (System.getenv("ARC_OTRACE") != null) System.err.println("objects " + agent.sharedObjects.summary() + " pass=" + Arrays.toString(agent.sharedObjects.pass) + " block=" + Arrays.toString(agent.sharedObjects.block));
        Map<String,Object> r = new LinkedHashMap<>(); r.put("game", game); r.put("mode", mode); r.put("seed", seed); r.put("budget", budget); r.put("levels", maxLevels); r.put("winLevels", o.win);
        r.put("actionsUsed", actions); r.put("actionsAtLevelUps", levelAt); r.put("finalState", o.state); r.put("controlledClass", agent.controlled); r.put("errors", errors);
        if (agent.graphMode()) { int nodes = 0; for (CognitiveMap m : agent.maps.values()) nodes += m.size(); r.put("mapNodes", nodes); r.put("replays", agent.maps.values().stream().mapToInt(m -> m.replays).sum()); r.put("fallbacks", agent.fallbacks); r.put("tests", agent.maps.values().stream().mapToInt(m -> m.tests).sum()); r.put("navs", agent.maps.values().stream().mapToInt(m -> m.navs).sum());
            r.put("netTransitions", agent.nets.values().stream().mapToInt(n -> n.seen).sum());
            if (agent.v4()) { r.put("refinements", agent.refinements); r.put("undos", agent.maps.values().stream().mapToInt(m -> m.undos).sum()); r.put("undoBroken", agent.undoBroken); r.put("timerDeaths", agent.timerDeaths); r.put("runs", agent.maps.values().stream().mapToInt(m -> m.runs).sum());
                r.put("plans", agent.plansMade); r.put("planSteps", agent.planSteps); r.put("planBroken", agent.planBroken);
                r.put("modelHits", agent.worlds.values().stream().mapToInt(m -> m.hits).sum()); r.put("modelQueries", agent.worlds.values().stream().mapToInt(m -> m.predictions).sum());
                r.put("goalMoves", agent.maps.values().stream().mapToInt(m -> m.goalMoves).sum()); r.put("goal", agent.goalModel.describe());
                if (agent.v5()) { r.put("surprises", agent.surprises); r.put("transitions", agent.transitionsV5); r.put("absModel", agent.absOk + "/" + agent.absN); r.put("objModel", agent.objOk + "/" + agent.objN);
                    r.put("goalPlans", agent.plansV5Goal); r.put("hedge", agent.hedge == null ? "-" : agent.hedge.describe()); r.put("credit", agent.credit.size()); }
                if (agent.v6()) { r.put("seconds", (System.currentTimeMillis() - t0) / 1000); r.put("internalErrors", agent.internalErrors); r.put("testPlans", agent.testPlans); r.put("hypothesisTests", agent.goalModel instanceof GoalGrammar gg ? gg.tests : 0);
                    r.put("absModelByKind", agent.absK[0][0] + "/" + agent.absK[0][1] + " " + agent.absK[1][0] + "/" + agent.absK[1][1]); r.put("objModelByKind", agent.objK[0][0] + "/" + agent.objK[0][1] + " " + agent.objK[1][0] + "/" + agent.objK[1][1]);
                    if (agent.v8()) { r.put("winFrames", agent.winFrames); r.put("confirms", agent.confirms); } if (agent.sharedConcepts != null) { r.put("conceptPredictions", agent.sharedConcepts.predictions); r.put("conceptPredictionsOk", agent.sharedConcepts.predictionsOk); r.put("conceptFounded", agent.sharedConcepts.founded); r.put("conceptGuided", agent.conceptGuided); r.put("concepts", agent.sharedConcepts.describe()); } if (agent.v10() && agent.goalModel instanceof GoalGrammar g10) r.put("familyCredits", g10.familyCredits); if (agent.llm != null) { r.put("llmDynSyntheses", agent.dynSyntheses); r.put("llmDynCertified", agent.llmDyn >= 0); r.put("llmPlans", agent.llmPlans); r.put("llmPlanSteps", agent.llmPlanSteps); r.put("llmPlanBroken", agent.llmPlanBroken); r.put("llmSyntheses", agent.llmSyntheses); r.put("llmCertified", agent.llm.certified); r.put("llmSeconds", Math.round(agent.llm.seconds)); r.put("llmCost", agent.llm.cost()); agent.llm.close(); } } } }
        System.out.println(json.writeValueAsString(r));
    }
    static Obs read(BufferedReader in, ObjectMapper json) throws IOException {
        String line; while ((line = in.readLine()) != null) { if (!line.startsWith("{")) continue; JsonNode n = json.readTree(line); if (n.has("error")) return null; return parse(n); } throw new EOFException("bridge closed");
    }
}
