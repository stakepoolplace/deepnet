package fr.rcrn.arc;

import java.util.*;

/** Object-relative, transferable effect model (ARC-AGI-3 v5, docs/ARC3_V5_PREREGISTRATION_2026-11-30.md, principles P1 and P2).
 * Rules are stated relative to perceived objects (4-connected same-colour segments), not to absolute cells, so they apply to new
 * positions and, unless reset, to the following levels (structure separated from content):
 *  - simple action a, objects of colour c: translation by a vector stored in units of the object's own size (it survives a change
 *    of scale), as one step or as a slide until blocked (two competing hypotheses, each with its prediction record); the colours
 *    entered are learned as passable or blocking (solidity); objects contained in a moving object move with it (common fate);
 *    an object in the path of a mover whose colour was seen pushed is pushed (contact causality); the cells left behind take the
 *    learned "vacated" colour.
 *  - click on an object of colour c: the clicked object and objects at relative offsets (in units of the clicked object's size)
 *    are recoloured by one colour map; partial recolourings (rotations, borders) make the rule "complex" (no prediction).
 *  - autonomous pixels: pixels that change at (almost) every step whatever the action, with a consistent colour map (animations).
 * Every rule keeps a record of its own predictions on the transitions that followed (successes, failures): rules compete by
 * prediction error and are used only when reliable. Learned only from executed transitions (observed frames).
 * v6 (causal = true, docs/ARC3_V6_PREREGISTRATION_2026-11-30.md, M2): bodies by common fate (touching segments that move together,
 * learned per colour pair), conditional movers (when only some objects of a colour move, the contained/touching colour that
 * distinguishes them is learned as the condition: separation of latent causes), background memory (a revealed pixel takes the last
 * colour seen there: object permanence), passability learned per (moving colour, obstacle colour), failed expected moves recorded as
 * blocks. A recursion guard (push cycles) applies to both versions. */
public final class ObjectModel {
    /** v6 causal perception (M2); false = the v5 model. */
    public final boolean causal;
    public ObjectModel() { this(false); }
    public ObjectModel(boolean causal) { this.causal = causal; }
    public static final double RELIABLE = 0.75; public static final int MIN_OK = 2, MAX_OBJ = 24;

    /** Perceived scene: segments, pixel -> segment, figure and ground. Ground colours (background, floors drawn as tiles) cover at
     * least GROUND of the frame; objects are the segments of the other colours smaller than 30% of the frame. */
    public static final double GROUND = 0.15;
    public static final class Scene {
        final int[][] g; final int h, w, bg; final List<CognitiveMap.Seg> segs; final int[] segOf; final List<Integer> objs = new ArrayList<>(); final boolean[] ground = new boolean[17];
        public Scene(int[][] g) {
            this.g = g; h = g.length; w = g[0].length; segs = CognitiveMap.segments(g); segOf = new int[h * w];
            int[] cnt = new int[17]; for (int[] r : g) for (int v : r) cnt[Math.min(v, 16)]++; int b = 0; for (int c = 1; c < 16; c++) if (cnt[c] > cnt[b]) b = c; bg = b;
            for (int c = 0; c < 17; c++) ground[c] = c == bg || c == CognitiveMap.MASK || cnt[c] >= GROUND * h * w;
            for (int i = 0; i < segs.size(); i++) { CognitiveMap.Seg s = segs.get(i); for (int c : s.cells()) segOf[c] = i; if (isObj(i)) objs.add(i); }
        }
        CognitiveMap.Seg seg(int i) { return segs.get(i); }
        boolean isObj(int i) { CognitiveMap.Seg s = segs.get(i); return !ground[Math.min(s.colour(), 16)] && s.area() <= 0.3 * h * w; }
    }
    static int bw(CognitiveMap.Seg s) { return s.maxX() - s.minX() + 1; }
    static int bh(CognitiveMap.Seg s) { return s.maxY() - s.minY() + 1; }

    // ------------------------------------------------------------------ rules
    static final class Move { double rx, ry; int n, stepOk, stepFail, slideOk, slideFail; final int[] vacated = new int[17];
        boolean slide() { return slideOk > stepOk; }
        boolean reliable() { int ok = slide() ? slideOk : stepOk, f = slide() ? slideFail : stepFail; return ok >= MIN_OK && (ok + 1.0) / (ok + f + 2.0) >= RELIABLE; }
        int vacatedColour(int bg) { int b = -1, n = 0; for (int c = 0; c < 17; c++) if (vacated[c] > n) { n = vacated[c]; b = c; } return b < 0 ? bg : b; } }
    static final class Click { final int[] map = new int[17]; boolean complex; int ok, fail; final Set<String> offsets = new LinkedHashSet<>();
        Click() { Arrays.fill(map, -1); }
        boolean reliable() { return !complex && ok >= MIN_OK && (ok + 1.0) / (ok + fail + 2.0) >= RELIABLE; } }
    final Map<Integer,Move> moves = new HashMap<>();          // a * 17 + colour
    final Map<Integer,int[]> attach = new HashMap<>(), pushed = new HashMap<>(), still = new HashMap<>(); // a*17+colour -> {ok, fail}
    final int[] pass = new int[17], block = new int[17];
    // v6: bonds (a, colour, touching colour) -> {moved together, not}; conditions (a, colour, marker colour) -> {agree, disagree};
    // passability per (moving colour, obstacle colour); background memory of the current level (last non-mover colour of each pixel)
    final Map<Integer,int[]> bond = new HashMap<>(), cond = new HashMap<>(); final int[][] pass2 = new int[17][17], block2 = new int[17][17];
    public int[] memory;
    static int key3(int a, int c, int d) { return (a * 17 + c) * 17 + d; }
    final Map<Integer,Click> clicks = new HashMap<>();        // clicked colour
    /** v7 (docs/ARC3_V7_PREREGISTRATION): exclusive selection learned from clicks. Clicking an object of colour c changes pixels at
     * fixed positions inside its box (a -> b) and, in the other objects of the same colour and size, the pixels that held b at the same
     * positions (b -> c'). It is a control transfer: the marker moves from the previous holder to the clicked object. */
    public boolean select = false;
    static final class Sel { final Set<Integer> rel = new LinkedHashSet<>(); final int[] mapA = new int[17], peer = new int[17]; int ok, fail;
        Sel() { Arrays.fill(mapA, -1); Arrays.fill(peer, -1); }
        boolean reliable() { return ok >= MIN_OK && (ok + 1.0) / (ok + fail + 2.0) >= RELIABLE; } }
    final Map<Integer,Sel> sels = new HashMap<>();
    final int[] clickMap = new int[17]; final boolean[] clickMapBad = new boolean[17]; { Arrays.fill(clickMap, -1); } // colour map shared by all clicks (fallback)
    final Map<Integer,int[]> noEffect = new HashMap<>();      // simple action -> {ok, fail}
    int steps = 0; int[] autoChanges, autoMap; boolean[] autoBad; int ah = -1, aw = -1;
    public int predictions = 0, hits = 0;

    static int key(int a, int c) { return a * 17 + c; }
    static boolean good(int[] r) { return r != null && r[0] >= MIN_OK && (r[0] + 1.0) / (r[0] + r[1] + 2.0) >= RELIABLE; }
    /** Passability of a colour: 1 passable, 0 blocking, -1 unknown. */
    int passable(int c) { if (pass[c] == 0 && block[c] == 0) return -1; return pass[c] > block[c] ? 1 : 0; }
    /** v6: passability of colour c for a mover of colour mc (pairwise record, else the global one). */
    int passableFor(int mc, int c) { if (causal && pass2[mc][c] + block2[mc][c] > 0) return pass2[mc][c] > block2[mc][c] ? 1 : 0; return passable(c); }
    /** v6: does object oi of colour c move under a? Unconditional mover, or the learned marker condition holds. */
    boolean mover(int a, Scene S, int oi) {
        int c = S.seg(oi).colour(); Move m = moves.get(key(a, c)); if (m == null || !m.reliable()) return false;
        if (causal) { int mk = marker(a, c); if (mk >= 0) return markers(S, oi).contains(mk); } // a learned condition decides (latent cause)
        return !good(still.get(key(a, c)));
    }
    /** Best marker colour of the conditional rule (a, c), or -1. */
    int marker(int a, int c) { int best = -1; double bv = 0; for (int d = 0; d < 17; d++) { int[] rr = cond.get(key3(a, c, d)); if (good(rr)) { double v = (rr[0] + 1.0) / (rr[0] + rr[1] + 2.0); if (v > bv) { bv = v; best = d; } } } return best; }
    /** Colours of the objects contained in, or touching, object oi (its distinguishing attributes). */
    static Set<Integer> markers(Scene S, int oi) { CognitiveMap.Seg o = S.seg(oi); Set<Integer> out = new HashSet<>();
        for (int j : S.objs) { if (j == oi) continue; CognitiveMap.Seg t = S.seg(j); if (t.minX() >= o.minX() && t.maxX() <= o.maxX() && t.minY() >= o.minY() && t.maxY() <= o.maxY()) out.add(t.colour()); }
        for (int j : touching(S, oi)) out.add(S.seg(j).colour()); out.remove(o.colour()); return out; }
    /** Objects 4-adjacent to object oi. */
    static Set<Integer> touching(Scene S, int oi) { Set<Integer> out = new LinkedHashSet<>();
        for (int c : S.seg(oi).cells()) { int x = c % S.w, y = c / S.w; int[][] nb = {{x + 1, y}, {x - 1, y}, {x, y + 1}, {x, y - 1}};
            for (int[] q : nb) if (q[0] >= 0 && q[1] >= 0 && q[0] < S.w && q[1] < S.h) { int t = S.segOf[q[1] * S.w + q[0]]; if (t != oi && S.isObj(t)) out.add(t); } }
        return out; }
    /** Body of a mover: contained objects whose colour was seen carried (v5), plus (v6) touching objects bonded by common fate. */
    Set<Integer> body(int a, Scene S, int oi) {
        CognitiveMap.Seg o = S.seg(oi); Set<Integer> body = causal ? new LinkedHashSet<>() : new HashSet<>(); body.add(oi); // v5: same iteration order as before
        for (int j : S.objs) { CognitiveMap.Seg t = S.seg(j); if (j != oi && good(attach.get(key(a, t.colour()))) && t.minX() >= o.minX() && t.maxX() <= o.maxX() && t.minY() >= o.minY() && t.maxY() <= o.maxY()) body.add(j); }
        if (!causal) return body;
        Deque<Integer> q = new ArrayDeque<>(body);
        while (!q.isEmpty() && body.size() < 16) { int u = q.poll(); for (int t : touching(S, u)) if (!body.contains(t) && good(bond.get(key3(a, S.seg(u).colour(), S.seg(t).colour())))) { body.add(t); q.add(t); } }
        return body;
    }
    /** v6: background memory update from an observed (masked) frame: pixels not of a moving colour. */
    public void remember(int[][] g, int[] mem) { boolean[] mv = new boolean[17]; for (int k : moves.keySet()) mv[k % 17] = true;
        int w = g[0].length; for (int y = 0; y < g.length; y++) for (int x = 0; x < w; x++) { int v = Math.min(g[y][x], 16); if (!mv[v]) mem[y * w + x] = v; } }

    // ------------------------------------------------------------------ prediction
    /** Predicted next (masked) frame for command cmd ("A k" or "C x y"), or null when no reliable rule covers it. */
    public int[][] predict(String cmd, Scene S) {
        predictions++; int[][] out;
        if (cmd.startsWith("C ")) { String[] p = cmd.split(" "); out = predictClick(Integer.parseInt(p[1]), Integer.parseInt(p[2]), S, false); }
        else out = predictSimple(Integer.parseInt(cmd.substring(2)), S, false);
        if (out == null) return null;
        applyAuto(S, out); hits++; return out;
    }
    void applyAuto(Scene S, int[][] out) {
        if (autoChanges == null || ah != S.h || aw != S.w || steps < 4) return;
        for (int i = 0; i < S.h * S.w; i++) if (!autoBad[i] && autoChanges[i] >= 0.9 * steps) { int m = autoMap[i * 17 + S.g[i / S.w][i % S.w]]; if (m >= 0) out[i / S.w][i % S.w] = m; }
    }
    static int[][] copy(int[][] g) { int[][] o = new int[g.length][]; for (int i = 0; i < g.length; i++) o[i] = g[i].clone(); return o; }

    /** Simple action: reliable movers are displaced (front first), pushing or carrying objects; null if a needed fact is unknown. */
    int[][] predictSimple(int a, Scene S, boolean any) {
        int[] ne = noEffect.get(a);
        List<Integer> movers = new ArrayList<>();
        for (int oi : S.objs) if (mover(a, S, oi)) movers.add(oi);
        if (movers.isEmpty()) return good(ne) || any ? copy(S.g) : null;
        if (movers.size() > MAX_OBJ) return null;
        int[][] cur = copy(S.g); boolean[] moved = new boolean[S.segs.size()];
        Move m0 = moves.get(key(a, S.seg(movers.get(0)).colour())); double dx0 = m0.rx, dy0 = m0.ry;
        movers.sort(Comparator.comparingDouble(i -> -((S.seg(i).minX() + S.seg(i).maxX()) * dx0 + (S.seg(i).minY() + S.seg(i).maxY()) * dy0))); // front first
        for (int oi : movers) { if (moved[oi]) continue; CognitiveMap.Seg o = S.seg(oi); Move m = moves.get(key(a, o.colour()));
            int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)); if (ux == 0 && uy == 0) continue;
            int k = 0, maxK = m.slide() ? 64 : 1;
            while (k < maxK) { int r = tryMove(a, S, cur, moved, oi, (k + 1) * ux, (k + 1) * uy, k * ux, k * uy, false, new HashSet<>()); if (r < 0) return null; if (r == 0) break; k++; }
            if (k > 0) tryMove(a, S, cur, moved, oi, k * ux, k * uy, 0, 0, true, new HashSet<>()); }
        return cur;
    }
    /** Can object oi (currently displaced by (px,py)) be displaced by (dx,dy)? 1 yes, 0 blocked, -1 unknown. If commit, applies the
     * displacement (from the original position) to cur, with the contained and pushed objects. */
    int tryMove(int a, Scene S, int[][] cur, boolean[] moved, int oi, int dx, int dy, int px, int py, boolean commit, Set<Integer> chain) {
        CognitiveMap.Seg o = S.seg(oi); Set<Integer> body = body(a, S, oi); chain.add(oi); int mc = o.colour();
        Set<Integer> own = new HashSet<>(); for (int j : body) for (int c : S.seg(j).cells()) own.add(c);
        Set<Integer> push = new LinkedHashSet<>(); boolean first = px == 0 && py == 0;
        for (int j : body) for (int c : S.seg(j).cells()) { int x = c % S.w + dx, y = c / S.w + dy; if (x < 0 || y < 0 || x >= S.w || y >= S.h) return 0; int t = y * S.w + x;
            if (own.contains(t)) continue; int owner = S.segOf[t], col = cur[y][x];
            if (col != S.g[y][x]) { if (passableFor(mc, col) == 1) continue; return 0; } // changed in this prediction: vacated floor, or a moved object (solid)
            if (S.isObj(owner) && !moved[owner] && !body.contains(owner)) { // a standing object: pushed, passable (e.g. collected) or solid
                if (first && good(pushed.get(key(a, col)))) { push.add(owner); continue; }
                if (causal ? passableFor(mc, col) == 1 : pass[col] > block[col]) continue; return 0; }
            int p = passableFor(mc, col); if (p == 0) return 0; if (p < 0) return -1; }
        for (int q : push) { if (chain.contains(q)) return 0; int r = tryMove(a, S, cur, moved, q, dx, dy, 0, 0, false, new HashSet<>(chain)); if (r <= 0) return r; } // guard: push cycles block
        if (!commit) return 1;
        for (int q : push) tryMove(a, S, cur, moved, q, dx, dy, 0, 0, true, new HashSet<>(chain));
        Move m = moves.get(key(a, o.colour())); int vac = m == null ? S.bg : m.vacatedColour(S.bg);
        for (int j : body) for (int c : S.seg(j).cells()) cur[c / S.w][c % S.w] = causal && memory != null && memory.length == S.h * S.w && memory[c] >= 0 ? memory[c] : vac;
        for (int j : body) { int col = S.seg(j).colour(); for (int c : S.seg(j).cells()) cur[c / S.w + dy][c % S.w + dx] = col; moved[j] = true; }
        return 1;
    }

    /** Click: recolour the clicked object and the objects at the learned relative offsets with the rule's colour map. */
    int[][] predictClick(int x, int y, Scene S, boolean any) {
        if (x < 0 || y < 0 || x >= S.w || y >= S.h) return null; int ki = S.segOf[y * S.w + x]; CognitiveMap.Seg k = S.seg(ki);
        if (located && !ruleOnly && S.isObj(ki) && predictedInert(k)) return copy(S.g); // v8: clicking there has no effect
        if (select) { int[][] sp = predictSelect(S, ki, any); if (sp != null) return sp; }
        Click r = clicks.get(k.colour()); if (r == null || (!any && !r.reliable()) || r.complex) return null;
        int[][] cur = copy(S.g); Set<Integer> done = new HashSet<>();
        for (String off : r.offsets) { int t = locate(S, k, off); if (t < 0 || !done.add(t)) continue; CognitiveMap.Seg ts = S.seg(t); int tc = Math.min(ts.colour(), 16); int m = r.map[tc];
            if (m < 0 && t != ki && !clickMapBad[tc]) m = clickMap[tc];
            if (m < 0) { if (t == ki) return null; continue; }
            for (int c : ts.cells()) cur[c / S.w][c % S.w] = m; }
        return cur;
    }
    static String offset(CognitiveMap.Seg k, CognitiveMap.Seg t) { return Math.round(10.0 * (t.minX() - k.minX()) / bw(k)) + "," + Math.round(10.0 * (t.minY() - k.minY()) / bh(k)); }
    /** Segment whose bounding-box origin lies (within one pixel) at the relative offset off from k, of a size similar to k; -1 if none. */
    static int locate(Scene S, CognitiveMap.Seg k, String off) {
        String[] p = off.split(","); int ox = k.minX() + (int) Math.round(Integer.parseInt(p[0]) / 10.0 * bw(k)), oy = k.minY() + (int) Math.round(Integer.parseInt(p[1]) / 10.0 * bh(k));
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { int x = ox + dx, y = oy + dy; if (x < 0 || y < 0 || x >= S.w || y >= S.h) continue; int t = S.segOf[y * S.w + x];
            CognitiveMap.Seg s = S.seg(t); if (Math.abs(s.minX() - ox) <= 1 && Math.abs(s.minY() - oy) <= 1 && Math.abs(bw(s) - bw(k)) <= 1 && Math.abs(bh(s) - bh(k)) <= 1) return t; }
        return -1;
    }

    // ------------------------------------------------------------------ learning
    /** Learns from one executed transition s -> s2 (masked frames of the same level); returns true if the model had predicted s2. */
    public boolean observe(String cmd, int[][] s, int[][] s2) {
        if (s.length != s2.length || s[0].length != s2[0].length) return false;
        Scene S = new Scene(s), S2 = new Scene(s2); int h = S.h, w = S.w;
        int[][] before = predict(cmd, S); boolean ok = before != null && Arrays.deepEquals(before, s2);
        learnAuto(s, s2);
        boolean[] delta = new boolean[h * w]; boolean any = false;
        for (int i = 0; i < h * w; i++) if (s[i / w][i % w] != s2[i / w][i % w] && !isAuto(i)) { delta[i] = true; any = true; }
        if (cmd.startsWith("C ")) { String[] p = cmd.split(" "); learnClick(Integer.parseInt(p[1]), Integer.parseInt(p[2]), S, S2, delta, any); }
        else learnSimple(Integer.parseInt(cmd.substring(2)), S, S2, delta, any);
        return ok;
    }
    boolean isAuto(int i) { return autoChanges != null && steps >= 4 && !autoBad[i] && autoChanges[i] >= 0.9 * steps; }
    void learnAuto(int[][] s, int[][] s2) {
        int h = s.length, w = s[0].length;
        if (autoChanges == null || ah != h || aw != w) { autoChanges = new int[h * w]; autoMap = new int[h * w * 17]; Arrays.fill(autoMap, -1); autoBad = new boolean[h * w]; ah = h; aw = w; steps = 0; }
        steps++;
        for (int i = 0; i < h * w; i++) { int a = s[i / w][i % w], b = s2[i / w][i % w]; if (a == b) continue; autoChanges[i]++; int k = i * 17 + Math.min(a, 16);
            if (autoMap[k] == -1) autoMap[k] = b; else if (autoMap[k] != b) autoBad[i] = true; }
    }
    void learnSimple(int a, Scene S, Scene S2, boolean[] delta, boolean any) {
        int[] ne = noEffect.computeIfAbsent(a, x -> new int[2]); ne[any ? 1 : 0]++;
        if (!any) { // nothing moved: the expected movers were blocked by what lies in front of them
            for (int oi : S.objs) { CognitiveMap.Seg o = S.seg(oi); Move m = moves.get(key(a, o.colour())); if (m == null || !m.reliable()) continue;
                int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)); Set<Integer> own = new HashSet<>(); for (int c : o.cells()) own.add(c);
                Set<Integer> cols = new HashSet<>(); for (int c : o.cells()) { int x = c % S.w + ux, y = c / S.w + uy; if (x >= 0 && y >= 0 && x < S.w && y < S.h && !own.contains(y * S.w + x)) cols.add(S.g[y][x]); }
                if (cols.size() == 1) { int col = cols.iterator().next(); block[col]++; if (causal) block2[Math.min(o.colour(), 16)][col]++; } }
            return; }
        // match each changed object to a displaced copy of itself in s2
        Map<Integer,int[]> disp = new HashMap<>(); Set<Integer> stayed = new HashSet<>();
        for (int oi : S.objs) { CognitiveMap.Seg o = S.seg(oi); boolean touched = false; for (int c : o.cells()) if (delta[c]) { touched = true; break; }
            if (!touched) { stayed.add(oi); continue; }
            int best = -1, bd = Integer.MAX_VALUE;
            for (int oj : S2.objs) { CognitiveMap.Seg t = S2.seg(oj); if (t.colour() != o.colour() || t.area() != o.area() || bw(t) != bw(o) || bh(t) != bh(o)) continue;
                int dx = t.minX() - o.minX(), dy = t.minY() - o.minY(); if (dx == 0 && dy == 0) continue; if (dx != 0 && dy != 0) continue;
                boolean moved = false; for (int c : t.cells()) if (delta[c]) { moved = true; break; } if (!moved) continue;
                int d = Math.abs(dx) + Math.abs(dy); if (d < bd) { bd = d; best = oj; } }
            if (best >= 0) disp.put(oi, new int[]{S2.seg(best).minX() - o.minX(), S2.seg(best).minY() - o.minY()}); }
        if (causal) recordCausal(a, S, disp);
        // record the step / slide hypotheses of every colour with a rule (predicted vs. observed displacement)
        else for (int oi : S.objs) { CognitiveMap.Seg o = S.seg(oi); Move m = moves.get(key(a, o.colour())); if (m == null) continue;
            int[] d = disp.getOrDefault(oi, new int[2]); int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)); if (ux == 0 && uy == 0) continue;
            int[][] cur = copy(S.g); boolean[] mv = new boolean[S.segs.size()]; int free1 = tryMove(a, S, cur, mv, oi, ux, uy, 0, 0, false, new HashSet<>());
            if (free1 >= 0) { boolean stepRight = (free1 == 1 ? d[0] == ux && d[1] == uy : d[0] == 0 && d[1] == 0); if (stepRight) m.stepOk++; else m.stepFail++;
                int k = 0; while (k < 64) { int r = tryMove(a, S, copy(S.g), new boolean[S.segs.size()], oi, (k + 1) * ux, (k + 1) * uy, 0, 0, false, new HashSet<>()); if (r != 1) break; k++; }
                if (d[0] == k * ux && d[1] == k * uy) m.slideOk++; else m.slideFail++; }
            int[] st = still.computeIfAbsent(key(a, o.colour()), x -> new int[2]); boolean free = free1 == 1; if (free) st[d[0] == 0 && d[1] == 0 ? 0 : 1]++; }
        Set<Integer> allNow = new HashSet<>(); // v6: pixels covered by any displaced object after the move
        if (causal) for (var e : disp.entrySet()) for (int c : S.seg(e.getKey()).cells()) allNow.add(c + e.getValue()[1] * S.w + e.getValue()[0]);
        for (var e : disp.entrySet()) { CognitiveMap.Seg o = S.seg(e.getKey()); int dx = e.getValue()[0], dy = e.getValue()[1];
            Move m = moves.computeIfAbsent(key(a, o.colour()), x -> new Move());
            double rx = (double) dx / bw(o), ry = (double) dy / bh(o);
            if (m.n == 0 || Math.abs(rx) + Math.abs(ry) < Math.abs(m.rx) + Math.abs(m.ry) - 1e-9) { m.rx = rx; m.ry = ry; } m.n++; // unit = smallest displacement seen
            Set<Integer> own = new HashSet<>(); for (int c : o.cells()) own.add(c); Set<Integer> now = new HashSet<>(); for (int c : o.cells()) now.add(c + dy * S.w + dx);
            for (int c : o.cells()) if (!now.contains(c) && !allNow.contains(c)) m.vacated[Math.min(S2.g[c / S.w][c % S.w], 16)]++;
            // colours entered are passable: the pixels the object occupies after each unit step (not the gaps it jumps over)
            int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)), steps = ux != 0 ? dx / ux : uy != 0 ? dy / uy : 0;
            if (steps < 1 || ux * steps != dx || uy * steps != dy) { steps = 1; ux = dx; uy = dy; }
            for (int st = 1; st <= steps; st++) for (int c : o.cells()) { int x = c % S.w + ux * st, y = c / S.w + uy * st; int q = y * S.w + x;
                if (x < 0 || y < 0 || x >= S.w || y >= S.h || own.contains(q)) continue; int col = S.g[y][x]; int owner = S.segOf[q];
                if (S.isObj(owner) && disp.containsKey(owner)) continue; pass[col]++; if (causal) pass2[Math.min(o.colour(), 16)][Math.min(col, 16)]++; }
            // common fate: objects contained in o that moved with it; objects in o's path that moved with it (pushed)
            for (int oj : S.objs) { if (oj == e.getKey()) continue; CognitiveMap.Seg t = S.seg(oj); int[] dj = disp.get(oj); boolean same = causal ? carried(S, S2, t, dx, dy) : dj != null && dj[0] == dx && dj[1] == dy;
                boolean inside = t.minX() >= o.minX() && t.maxX() <= o.maxX() && t.minY() >= o.minY() && t.maxY() <= o.maxY();
                if (inside) attach.computeIfAbsent(key(a, t.colour()), x -> new int[2])[same ? 0 : 1]++;
                boolean inPath = false; for (int c : t.cells()) if (now.contains(c)) { inPath = true; break; }
                if (inPath) pushed.computeIfAbsent(key(a, t.colour()), x -> new int[2])[same ? 0 : 1]++; }
            if (causal) for (int c : touchedAt(S, o, dx, dy)) safeTouch[Math.min(o.colour(), 16)][c]++;
            if (causal) for (int t : touching(S, e.getKey())) { boolean same = carried(S, S2, S.seg(t), dx, dy);
                bond.computeIfAbsent(key3(a, o.colour(), S.seg(t).colour()), x -> new int[2])[same ? 0 : 1]++; } }
    }
    /** v6: did segment t move by (dx, dy)? Tested pixel by pixel in s2 (its colour at every shifted cell) rather than by matching
     * identical segments, which fails when identical parts slide onto each other (aperture problem). */
    static boolean carried(Scene S, Scene S2, CognitiveMap.Seg t, int dx, int dy) {
        for (int c : t.cells()) { int x = c % S.w + dx, y = c / S.w + dy; if (x < 0 || y < 0 || x >= S.w || y >= S.h || S2.g[y][x] != t.colour()) return false; } return true; }
    /** v6 records: for every object of a colour with a move rule, the predicted displacement (selection by the current rules and
     * conditions, then step or slide) against the observed one; the conditional rule (marker colour) against which objects moved;
     * an expected free move that did not happen is a block for that mover's colour. */
    void recordCausal(int a, Scene S, Map<Integer,int[]> disp) {
        Map<Integer,Set<Integer>> markerCache = new HashMap<>();
        for (int oi : S.objs) { CognitiveMap.Seg o = S.seg(oi); int c = o.colour(); Move m = moves.get(key(a, c)); if (m == null) continue;
            int[] d = disp.getOrDefault(oi, new int[2]); boolean movedNow = d[0] != 0 || d[1] != 0;
            int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)); if (ux == 0 && uy == 0) continue;
            int free1 = tryMove(a, S, copy(S.g), new boolean[S.segs.size()], oi, ux, uy, 0, 0, false, new HashSet<>());
            Set<Integer> mk = markerCache.computeIfAbsent(oi, x -> markers(S, oi));
            if (free1 == 1) { still.computeIfAbsent(key(a, c), x -> new int[2])[movedNow ? 1 : 0]++;
                for (int d2 = 0; d2 < 17; d2++) { boolean has = mk.contains(d2); if (!has && !movedNow) continue; // markers present on a mover or on a non-mover
                    cond.computeIfAbsent(key3(a, c, d2), x -> new int[2])[has == movedNow ? 0 : 1]++; } }
            boolean predicted = mover(a, S, oi);
            if (!predicted && !movedNow) continue;
            if (free1 >= 0) { boolean stepRight = free1 == 1 ? d[0] == ux && d[1] == uy : !movedNow; if (stepRight) m.stepOk++; else m.stepFail++;
                int k = 0; while (k < 64) { int rr = tryMove(a, S, copy(S.g), new boolean[S.segs.size()], oi, (k + 1) * ux, (k + 1) * uy, 0, 0, false, new HashSet<>()); if (rr != 1) break; k++; }
                if (d[0] == k * ux && d[1] == k * uy) m.slideOk++; else m.slideFail++; }
            if (predicted && free1 == 1 && !movedNow) { // expected to move freely, but stayed: what lies ahead blocks this mover
                Set<Integer> own = new HashSet<>(); for (int cc : o.cells()) own.add(cc); Set<Integer> cols = new HashSet<>();
                for (int cc : o.cells()) { int x = cc % S.w + ux, y = cc / S.w + uy; if (x >= 0 && y >= 0 && x < S.w && y < S.h && !own.contains(y * S.w + x)) cols.add(S.g[y][x]); }
                if (cols.size() == 1) block2[Math.min(c, 16)][Math.min(cols.iterator().next(), 16)]++; } }
    }
    static int packRel(int dx, int dy) { return dy * 64 + dx; }
    boolean sameKind(CognitiveMap.Seg a, CognitiveMap.Seg b) { return a.colour() == b.colour() && bw(a) == bw(b) && bh(a) == bh(b); }
    /** Exclusive-selection prediction for a click on segment ki, or null when the rule is unknown/unreliable. */
    int[][] predictSelect(Scene S, int ki, boolean any) {
        CognitiveMap.Seg k = S.seg(ki); Sel r = sels.get(Math.min(k.colour(), 16)); if (r == null || r.rel.isEmpty() || (!any && !r.reliable())) return null;
        int[][] cur = copy(S.g); boolean changed = false;
        for (int q : r.rel) { int dx = Math.floorMod(q, 64), dy = Math.floorDiv(q, 64); int x = k.minX() + dx, y = k.minY() + dy; if (dx >= bw(k) || dy >= bh(k) || x >= S.w || y >= S.h) return null;
            int a = Math.min(S.g[y][x], 16); int b = r.mapA[a]; if (b >= 0 && b != a) { cur[y][x] = b; changed = true; } else if (b < 0) { boolean holds = false; for (int v : r.mapA) if (v == a) holds = true; if (!holds) return null; } }
        if (!changed) return cur;
        for (int i = 0; i < S.segs.size(); i++) { if (i == ki || !S.isObj(i)) continue; CognitiveMap.Seg o = S.seg(i); if (!sameKind(o, k)) continue;
            for (int q : r.rel) { int x = o.minX() + Math.floorMod(q, 64), y = o.minY() + Math.floorDiv(q, 64); int v = Math.min(S.g[y][x], 16); int c = r.peer[v]; if (c >= 0) cur[y][x] = c; } }
        return cur;
    }
    /** Learns the exclusive-selection rule from a click transition whose changes all lie inside same-kind objects. */
    void learnSelect(int x, int y, Scene S, Scene S2, boolean[] delta, boolean any) {
        if (x < 0 || y < 0 || x >= S.w || y >= S.h || !any) return; int ki = S.segOf[y * S.w + x]; CognitiveMap.Seg k = S.seg(ki); if (!S.isObj(ki)) return;
        Sel r = sels.computeIfAbsent(Math.min(k.colour(), 16), c -> new Sel());
        if (!r.rel.isEmpty()) { int[][] pred = predictSelect(S, ki, true); if (pred != null) { applyAuto(S, pred); if (Arrays.deepEquals(pred, S2.g)) r.ok++; else r.fail++; } }
        List<Integer> own = new ArrayList<>(), peers = new ArrayList<>(); // pixels changed inside the clicked object / inside same-kind peers
        for (int i = 0; i < delta.length; i++) { if (!delta[i]) continue; int px = i % S.w, py = i / S.w;
            if (px >= k.minX() && px <= k.maxX() && py >= k.minY() && py <= k.maxY()) { own.add(i); continue; }
            boolean in = false; for (int j = 0; j < S.segs.size() && !in; j++) { if (j == ki || !S.isObj(j)) continue; CognitiveMap.Seg o = S.seg(j);
                if (sameKind(o, k) && px >= o.minX() && px <= o.maxX() && py >= o.minY() && py <= o.maxY()) in = true; }
            if (!in) return; peers.add(i); } // a change outside same-kind objects: not a selection transfer
        if (own.isEmpty()) return;
        for (int i : own) { int px = i % S.w, py = i / S.w; int a = Math.min(S.g[py][px], 16), b = Math.min(S2.g[py][px], 16);
            if (r.mapA[a] == -1) r.mapA[a] = b; else if (r.mapA[a] != b) return; r.rel.add(packRel(px - k.minX(), py - k.minY())); }
        for (int i : peers) { int px = i % S.w, py = i / S.w; int a = Math.min(S.g[py][px], 16), b = Math.min(S2.g[py][px], 16);
            if (r.peer[a] == -1) r.peer[a] = b; else if (r.peer[a] != b) return; }
    }
    /** v8 (docs/ARC3_V8_PREREGISTRATION_2026-12-01.md): whether a click has an effect depends on where the clicked object is (a
     * reference panel or a legend can show the same objects as the play area without responding). Each executed click on an object
     * is remembered with its outcome (responded or not); a click on an object is predicted to respond as the nearest remembered click
     * on an object of the same kind (colour and size). That predictor keeps its own record and is used once reliable; clicks without
     * effect no longer contradict the colour rule learned from the clicks that had one. */
    boolean ruleOnly = false; // record of the colour rule's own predictions (not of the location predictor)
    public boolean located = false; final Map<Long,List<int[]>> seenClicks = new HashMap<>(); final Map<Long,int[]> locRec = new HashMap<>(); // per kind: {ok, fail}
    static long kindKey(CognitiveMap.Seg k) { return (k.colour() * 4096L + bw(k)) * 4096L + bh(k); }
    /** Nearest remembered click on an object of the same colour and size as k: {2cx, 2cy, colour, bw, bh, responded}, or null. */
    int[] nearestClick(CognitiveMap.Seg k) { int[] best = null; long bd = Long.MAX_VALUE; int cx = k.minX() + k.maxX(), cy = k.minY() + k.maxY();
        for (int[] e : seenClicks.getOrDefault(kindKey(k), List.of())) { long d = (long) (e[0] - cx) * (e[0] - cx) + (long) (e[1] - cy) * (e[1] - cy); if (d < bd) { bd = d; best = e; } }
        return best; }
    /** v8: is the click on segment k predicted to have no effect (nearest same-kind click had none, predictor reliable)? */
    boolean predictedInert(CognitiveMap.Seg k) { if (!located || !good(locRec.get(kindKey(k)))) return false; int[] e = nearestClick(k); return e != null && e[5] == 0; }
    /** v12: concept memory fed by every observed click (null before v12). */
    public ConceptMemory concepts;
    void learnClick(int x, int y, Scene S, Scene S2, boolean[] delta, boolean any) {
        if (concepts != null) concepts.observeClick(S, x, y, any);
        if (select) learnSelect(x, y, S, S2, delta, any);
        if (x < 0 || y < 0 || x >= S.w || y >= S.h) return; int ki = S.segOf[y * S.w + x]; CognitiveMap.Seg k = S.seg(ki);
        if (located && S.isObj(ki)) { int[] e = nearestClick(k); if (e != null) locRec.computeIfAbsent(kindKey(k), z -> new int[2])[(e[5] == 1) == any ? 0 : 1]++;
            seenClicks.computeIfAbsent(kindKey(k), z -> new ArrayList<>()).add(new int[]{k.minX() + k.maxX(), k.minY() + k.maxY(), k.colour(), bw(k), bh(k), any ? 1 : 0});
            if (!any) return; } // the colour rule is learned from clicks that had an effect only
        Click r = clicks.computeIfAbsent(k.colour(), c -> new Click());
        ruleOnly = true; int[][] pred = r.offsets.isEmpty() ? null : predictClick(x, y, S, true); ruleOnly = false; if (pred != null) { applyAuto(S, pred); if (Arrays.deepEquals(pred, S2.g)) r.ok++; else r.fail++; }
        if (!any) { r.offsets.add("0,0"); if (r.map[Math.min(k.colour(), 16)] == -1) r.map[Math.min(k.colour(), 16)] = k.colour(); else if (r.map[Math.min(k.colour(), 16)] != k.colour()) r.complex = true; return; }
        Set<Integer> touched = new LinkedHashSet<>(); for (int i = 0; i < delta.length; i++) if (delta[i]) touched.add(S.segOf[i]);
        if (!touched.contains(ki)) { r.offsets.add("0,0"); int kc = Math.min(k.colour(), 16); if (r.map[kc] == -1) r.map[kc] = k.colour(); else if (r.map[kc] != k.colour()) r.complex = true; }
        for (int t : touched) { CognitiveMap.Seg ts = S.seg(t); int nc = -1; boolean whole = true;
            for (int c : ts.cells()) { if (!delta[c]) { whole = false; break; } int v = S2.g[c / S.w][c % S.w]; if (nc == -1) nc = v; else if (nc != v) { whole = false; break; } }
            if (!whole || ts.area() > 0.3 * S.h * S.w) { r.complex = true; continue; }
            int tc = Math.min(ts.colour(), 16); if (r.map[tc] == -1) r.map[tc] = nc; else if (r.map[tc] != nc) r.complex = true;
            if (clickMap[tc] == -1) clickMap[tc] = nc; else if (clickMap[tc] != nc) clickMapBad[tc] = true;
            r.offsets.add(t == ki ? "0,0" : offset(k, ts)); }
    }
    /** v6: danger learned from deaths: (moving colour, colour entered) -> deaths; (moving colour, colour touched at the destination)
     * -> deaths and safe arrivals (contact causality). */
    final int[][] dead2 = new int[17][17], deadTouch = new int[17][17], safeTouch = new int[17][17];
    /** Colours 4-adjacent to the cells of o displaced by (ux, uy), excluding o's own displaced cells. */
    static Set<Integer> touchedAt(Scene S, CognitiveMap.Seg o, int ux, int uy) {
        Set<Integer> now = new HashSet<>(); for (int c : o.cells()) { int x = c % S.w + ux, y = c / S.w + uy; if (x >= 0 && y >= 0 && x < S.w && y < S.h) now.add(y * S.w + x); }
        Set<Integer> cols = new HashSet<>(); for (int q : now) { int x = q % S.w, y = q / S.w; int[][] nb = {{x + 1, y}, {x - 1, y}, {x, y + 1}, {x, y - 1}};
            for (int[] p : nb) if (p[0] >= 0 && p[1] >= 0 && p[0] < S.w && p[1] < S.h && !now.contains(p[1] * S.w + p[0])) cols.add(Math.min(S.g[p[1]][p[0]], 16)); }
        cols.remove(Math.min(o.colour(), 16)); return cols; }
    /** v6: an action that ended the attempt (not by the step counter): the colours the movers were entering are counted as deadly. */
    public void learnDeath(String cmd, int[][] s) {
        if (!causal || cmd.startsWith("C ")) return; int a = Integer.parseInt(cmd.substring(2)); Scene S = new Scene(s);
        for (int oi : S.objs) { if (!mover(a, S, oi)) continue; CognitiveMap.Seg o = S.seg(oi); Move m = moves.get(key(a, o.colour()));
            int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)); Set<Integer> own = new HashSet<>(); for (int c : o.cells()) own.add(c); Set<Integer> cols = new HashSet<>();
            for (int c : o.cells()) { int x = c % S.w + ux, y = c / S.w + uy; if (x >= 0 && y >= 0 && x < S.w && y < S.h && !own.contains(y * S.w + x)) cols.add(Math.min(S.g[y][x], 16)); }
            for (int c : cols) dead2[Math.min(o.colour(), 16)][c]++;
            for (int c : touchedAt(S, o, ux, uy)) deadTouch[Math.min(o.colour(), 16)][c]++; } }
    /** v6: would this simple action move a mover into a colour learned as deadly for it? */
    public boolean deadly(String cmd, Scene S) {
        if (!causal || cmd.startsWith("C ")) return false; int a = Integer.parseInt(cmd.substring(2));
        for (int oi : S.objs) { if (!mover(a, S, oi)) continue; CognitiveMap.Seg o = S.seg(oi); int mc = Math.min(o.colour(), 16); Move m = moves.get(key(a, o.colour()));
            int ux = (int) Math.round(m.rx * bw(o)), uy = (int) Math.round(m.ry * bh(o)); Set<Integer> own = new HashSet<>(); for (int c : o.cells()) own.add(c);
            for (int c : o.cells()) { int x = c % S.w + ux, y = c / S.w + uy; if (x < 0 || y < 0 || x >= S.w || y >= S.h || own.contains(y * S.w + x)) continue; int col = Math.min(S.g[y][x], 16);
                if (dead2[mc][col] > 0 && dead2[mc][col] >= pass2[mc][col]) return true; }
            for (int c : touchedAt(S, o, ux, uy)) if (deadTouch[mc][c] > 0 && deadTouch[mc][c] * 4 >= safeTouch[mc][c]) return true; }
        return false; }
    /** v6: cheap test — could a rule of this model predict the command in scene S (without computing the prediction)? */
    public boolean covers(String cmd, Scene S) {
        if (cmd.startsWith("C ")) { String[] p = cmd.split(" "); int x = Integer.parseInt(p[1]), y = Integer.parseInt(p[2]); if (x < 0 || y < 0 || x >= S.w || y >= S.h) return false;
            CognitiveMap.Seg k = S.seg(S.segOf[y * S.w + x]); if (located && S.isObj(S.segOf[y * S.w + x]) && predictedInert(k)) return true;
            Click r = clicks.get(k.colour()); return r != null && r.reliable(); }
        int a = Integer.parseInt(cmd.substring(2)); if (good(noEffect.get(a))) return true;
        for (var e : moves.entrySet()) if (e.getKey() / 17 == a && e.getValue().reliable()) return true; return false; }
    /** Debug summary. */
    public String summary() { StringBuilder b = new StringBuilder();
        for (var e : moves.entrySet()) { Move m = e.getValue(); b.append(String.format(Locale.ROOT, "A%d/c%d v=(%.2f,%.2f) step %d/%d slide %d/%d; ", e.getKey() / 17, e.getKey() % 17, m.rx, m.ry, m.stepOk, m.stepFail, m.slideOk, m.slideFail)); }
        for (var e : clicks.entrySet()) { Click c = e.getValue(); b.append(String.format(Locale.ROOT, "C/c%d %s ok %d/%d off=%s; ", e.getKey(), c.complex ? "complex" : "map", c.ok, c.fail, c.offsets)); }
        return b.toString(); }
}
