package fr.rcrn.arc;

import java.util.*;

/** Hippocampus-like cognitive map for one game level, with frontier-directed exploration
 * (docs/ARC3_GRAPH_PREREGISTRATION_2026-11-29.md; algorithm of Rudakov, Shock & Cowley, arXiv:2512.24156).
 * Nodes are states recognised after masking status bars; edges are observed transitions. In each state the agent tests untested
 * actions of the highest-priority group; otherwise it walks the shortest known path to the nearest state that still has one;
 * when no reachable state has any, the priority threshold is relaxed. Actions without visible effect (efference copy) and
 * actions that killed twice are never retried from that state. A known edge to the next level is replayed first. */
public final class CognitiveMap {
    public static final String WIN = "#WIN";
    public static final int GROUPS = 5, DEATHS_TO_CLOSE = 2;
    static final byte UNTESTED = 0, CHANGED = 1, NO_EFFECT = 2, DEAD = 3;

    /** Learned action-effect model (ArcNet): rows of predict() are {P(change), P(novel state)[, P(progress toward the inferred goal)]}.
     * progress label: 1/0 when a goal hypothesis exists, NaN otherwise (not trained). */
    public interface Prior { boolean ready(); int version(); double[][] predict(double[][] x); void observe(double[] x, boolean changed, boolean novel, double progress); }
    public static final int UNDO = -2; public static final double LAMBDA = 0.1; public static final int UNDO_HORIZON = 30;

    /** One recognised state: its candidate actions (commands), their priority groups and test outcomes. */
    public static final class Node {
        final String key; final String[] cmd; final int[] group; final byte[] status; final String[] target; final int[] deaths;
        double[][] x; double[][] pred; int predVersion = -1; int[] learned;
        double[] phi; double value; int valueVersion = -1;
        Node(String key, List<String> cmds, List<Integer> groups) {
            this.key = key; int n = cmds.size(); cmd = cmds.toArray(new String[0]); group = new int[n]; status = new byte[n]; target = new String[n]; deaths = new int[n];
            for (int i = 0; i < n; i++) group[i] = groups.get(i);
        }
        boolean anyUntested() { for (byte b : status) if (b == UNTESTED) return true; return false; }
        int winEdge() { for (int i = 0; i < cmd.length; i++) if (WIN.equals(target[i])) return i; return -1; }
    }

    final Map<String,Node> nodes = new HashMap<>(); final boolean flat; int threshold = 0; final Random rnd; final Prior prior;
    public int replays = 0;
    public CognitiveMap(boolean flat, Random rnd) { this(flat, rnd, null); }
    public CognitiveMap(boolean flat, Random rnd, Prior prior) { this(flat, rnd, prior, null); }
    /** goal: intentional-inference model shared across levels (null = no goal-directed selection). */
    public CognitiveMap(boolean flat, Random rnd, Prior prior, Goal goal) { this.flat = flat; this.rnd = rnd; this.prior = prior; this.goal = goal; }
    final Goal goal;
    /** State before each action executed since the last reset (most recent last): k undos lead back to history[size-k]. */
    public final List<String> history = new ArrayList<>(); public boolean undo = false; public int undos = 0, goalMoves = 0, tests = 0, navs = 0;
    boolean goalActive() { return goal != null && goal.active(); }
    double value(Node n) { if (!goalActive() || n.phi == null) return 0; if (n.valueVersion != goal.version()) { n.value = goal.value(n.phi); n.valueVersion = goal.version(); } return n.value; }
    public double value(String key) { Node n = nodes.get(key); return n == null ? 0 : value(n); }
    public double[] phi(String key) { Node n = nodes.get(key); return n == null ? null : n.phi; }
    public Map<String,double[]> phiMap() { Map<String,double[]> out = new HashMap<>(); for (Node n : nodes.values()) if (n.phi != null) out.put(n.key, n.phi); return out; }
    /** Reverse replay: observed shortest distance from every state to `key` (backward search over observed changing transitions). */
    public Map<String,Integer> distancesTo(String key) {
        Map<String,List<String>> pred = new HashMap<>();
        for (Node n : nodes.values()) for (int i = 0; i < n.cmd.length; i++) if (n.status[i] == CHANGED && n.target[i] != null) pred.computeIfAbsent(n.target[i], k -> new ArrayList<>()).add(n.key);
        Map<String,Integer> d = new HashMap<>(); Deque<String> q = new ArrayDeque<>(); if (!nodes.containsKey(key)) return d; d.put(key, 0); q.add(key);
        while (!q.isEmpty()) { String k = q.poll(); for (String p : pred.getOrDefault(k, List.of())) if (!d.containsKey(p)) { d.put(p, d.get(k) + 1); q.add(p); } }
        return d;
    }
    public List<double[]> phis() { List<double[]> out = new ArrayList<>(); for (Node n : nodes.values()) if (n.phi != null) out.add(n.phi); return out; }

    /** Priority group of action i: a priori, or learned from P(change) once the network is ready (refreshed every REFRESH transitions). */
    int group(Node n, int i) {
        if (prior == null || !prior.ready() || n.x == null) return n.group[i];
        if (n.predVersion != prior.version() || n.learned == null) { n.pred = prior.predict(n.x); n.predVersion = prior.version(); n.learned = new int[n.cmd.length];
            for (int k = 0; k < n.cmd.length; k++) { double pc = n.pred[k][0];
                n.learned[k] = pc >= 0.5 ? 0 : pc >= 0.2 ? Math.min(n.group[k], 1) : pc < 0.05 ? Math.max(n.group[k], 3) : n.group[k]; } }
        return n.learned[i];
    }
    boolean open(Node n, int p) { if (!n.anyUntested()) return false; for (int i = 0; i < n.cmd.length; i++) if (n.status[i] == UNTESTED && group(n, i) <= p) return true; return false; }

    public boolean known(String key) { return nodes.containsKey(key); }
    public void add(String key, List<String> cmds, List<Integer> groups) { add(key, cmds, groups, null); }
    /** x: network inputs per candidate action (ArcNet.inputs), or null without a learned prior. */
    public void add(String key, List<String> cmds, List<Integer> groups, double[][] x) { add(key, cmds, groups, x, null); }
    /** phi: relational features of the state (GoalModel.features), or null. */
    public void add(String key, List<String> cmds, List<Integer> groups, double[][] x, double[] phi) {
        nodes.computeIfAbsent(key, k -> { Node n = new Node(k, cmds, flat ? Collections.nCopies(groups.size(), 0) : groups); n.x = x; n.phi = phi;
            if (goal != null && phi != null) goal.see(phi); return n; });
    }

    /** Records the outcome of action index a from state `from`: a new state key, WIN, or null for GAME_OVER. */
    public void record(String from, int a, String to) { record(from, a, to, null); }
    /** phiTo: features of the reached state (to label progress toward the inferred goal), or null. */
    public void record(String from, int a, String to, double[] phiTo) {
        Node n = nodes.get(from); if (n == null || a < 0 || a >= n.cmd.length) return;
        lastCmd = n.cmd[a]; lastNovel = to != null && !to.equals(from) && (WIN.equals(to) || !nodes.containsKey(to));
        if (prior != null && n.x != null && n.status[a] == UNTESTED) { // efference copy vs. observed outcome: one training example
            double progress = Double.NaN;
            if (goalActive() && n.phi != null) progress = WIN.equals(to) ? 1 : (to == null || phiTo == null) ? 0 : goal.value(phiTo) > value(n) + 1e-9 ? 1 : 0;
            prior.observe(n.x[a], to == null || !to.equals(from), to != null && (to.equals(WIN) || !nodes.containsKey(to)), progress); }
        if (to == null) { if (++n.deaths[a] >= DEATHS_TO_CLOSE) { n.status[a] = DEAD; n.target[a] = null; } return; }
        n.target[a] = to; n.status[a] = to.equals(from) ? NO_EFFECT : CHANGED;
    }

    /** Index of the action to execute in state `cur`, or -1 if the map offers nothing (caller falls back). */
    public int choose(String cur) {
        Node n = nodes.get(cur); if (n == null) return -1;
        int w = n.winEdge(); if (w >= 0) { replays++; return w; }
        int toWin = firstStepTo(cur, x -> x.winEdge() >= 0); if (toWin >= 0) { replays++; return toWin; }
        if (goalActive() || undo) return chooseDirected(cur, n);
        while (threshold < GROUPS) {
            List<Integer> open = new ArrayList<>(); for (int i = 0; i < n.cmd.length; i++) if (n.status[i] == UNTESTED && group(n, i) <= threshold) open.add(i);
            if (!open.isEmpty()) { tests++; return best(n, open); }
            final int p = threshold; int step = firstStepTo(cur, x -> open(x, p)); if (step >= 0) { navs++; return step; }
            threshold++;
        }
        return -1;
    }

    /** Steps left before the attempt is forcibly reset (life length learned by the agent), or MAX_VALUE if unknown. */
    public int remaining = Integer.MAX_VALUE; String navTarget; boolean goalTurn = true;
    /** Perseveration (run-and-tumble): the last executed command, repeated while it keeps producing new states. */
    public boolean momentum = false; public String lastCmd; public boolean lastNovel = false; public int runs = 0;
    /** v5: persevere while the last effect was surprising (not predicted), instead of while it led to a new state. */
    public boolean surpriseMomentum = false, lastSurprise = false;
    /** v5: value of information of an untested action (node, action index), added to the network's score; null = none. */
    public java.util.function.ToDoubleBiFunction<Node,Integer> epistemic = null;

    /** Directed frontier selection, alternating two queues as in LAMA: a goal queue (best-first on the inferred value,
     * value - LAMBDA * travel cost) and a novelty queue (nearest open state, the current one first). The agent commits to a target
     * until it is reached; the queue alternates after each tested action. Targets are reached through known transitions or by k
     * undos along the recent history; targets that cannot be reached before the end of the current life are skipped. */
    int chooseDirected(String cur, Node n) {
        Map<String,Integer> first = new LinkedHashMap<>(), dist = new LinkedHashMap<>(); Deque<String> q = new ArrayDeque<>(); first.put(cur, -1); dist.put(cur, 0); q.add(cur);
        while (!q.isEmpty()) { String k = q.poll(); Node m = nodes.get(k); if (m == null) continue;
            for (int i = 0; i < m.cmd.length; i++) { String t = m.target[i]; if (m.status[i] != CHANGED || t == null || first.containsKey(t) || !nodes.containsKey(t)) continue;
                first.put(t, k.equals(cur) ? i : first.get(k)); dist.put(t, dist.get(k) + 1); q.add(t); } }
        if (undo) for (int k = 1; k <= Math.min(UNDO_HORIZON, history.size()); k++) { String hk = history.get(history.size() - k); // state before the k-th last action
            if (nodes.containsKey(hk) && (!dist.containsKey(hk) || dist.get(hk) > k)) { dist.put(hk, k); first.put(hk, UNDO); } }
        // keep a committed target while it is still open and reachable in this life
        if (navTarget != null && !navTarget.equals(cur) && dist.containsKey(navTarget) && dist.get(navTarget) < remaining && open(nodes.get(navTarget), threshold)) return step(first, navTarget);
        navTarget = null;
        final boolean g = goalActive() && goalTurn;
        List<String> order = new ArrayList<>(); for (String k : dist.keySet()) if (nodes.get(k).anyUntested()) order.add(k);
        List<String> feasible = new ArrayList<>(); for (String k : order) if (dist.get(k) < remaining) feasible.add(k); if (!feasible.isEmpty()) order = feasible;
        Map<String,Double> score = new HashMap<>(); for (String k : order) score.put(k, g ? value(nodes.get(k)) - LAMBDA * dist.get(k) : -dist.get(k));
        order.sort((x, y) -> { int c = Double.compare(score.get(y), score.get(x)); return c != 0 ? c : Integer.compare(dist.get(x), dist.get(y)); });
        while (threshold < GROUPS) { final int p = threshold; String target = null;
            for (String k : order) if (open(nodes.get(k), p)) { target = k; break; }
            if (target == null) { threshold++; continue; }
            if (target.equals(cur)) { List<Integer> open = new ArrayList<>(); for (int i = 0; i < n.cmd.length; i++) if (n.status[i] == UNTESTED && group(n, i) <= p) open.add(i);
                tests++; if (goalActive()) goalTurn = !goalTurn; return best(n, open); }
            if (g) goalMoves++; navTarget = target; return step(first, target);
        }
        return -1;
    }
    int step(Map<String,Integer> first, String target) { navs++; int s = first.get(target); if (s == UNDO) undos++; return s; }
    /** Highest predicted P(novel state) among the open actions (fresh prediction), ties broken at random; uniform without a ready prior. */
    int best(Node n, List<Integer> open) {
        if (momentum && (surpriseMomentum ? lastSurprise : lastNovel) && lastCmd != null) for (int i : open) if (n.cmd[i].equals(lastCmd)) { runs++; return i; } // run: same action again
        boolean net = prior != null && prior.ready() && n.x != null;
        if (!net && epistemic == null) return open.get(rnd.nextInt(open.size()));
        double[][] x = new double[open.size()][]; for (int i = 0; i < x.length; i++) x[i] = net ? n.x[open.get(i)] : null;
        double[][] p = net ? prior.predict(x) : new double[x.length][2]; double bestV = -1e18; List<Integer> ties = new ArrayList<>(); boolean useProgress = net && goalActive() && p.length > 0 && p[0].length > 2;
        for (int i = 0; i < x.length; i++) { double v = p[i][1] + (useProgress ? p[i][2] : 0) + (epistemic != null ? epistemic.applyAsDouble(n, open.get(i)) : 0); if (v > bestV + 1e-9) { bestV = v; ties.clear(); ties.add(open.get(i)); } else if (Math.abs(v - bestV) <= 1e-9) ties.add(open.get(i)); }
        return ties.get(rnd.nextInt(ties.size()));
    }
    /** First action of a shortest path (known changing edges) from cur to the nearest other node satisfying goal. */
    int firstStepTo(String cur, java.util.function.Predicate<Node> goal) {
        Map<String,Integer> first = new HashMap<>(); Deque<String> q = new ArrayDeque<>(); first.put(cur, -1); q.add(cur);
        while (!q.isEmpty()) { String k = q.poll(); Node n = nodes.get(k); if (n == null) continue;
            if (!k.equals(cur) && goal.test(n)) return first.get(k);
            for (int i = 0; i < n.cmd.length; i++) { String t = n.target[i]; if (n.status[i] != CHANGED || t == null || first.containsKey(t) || !nodes.containsKey(t)) continue;
                first.put(t, k.equals(cur) ? i : first.get(k)); q.add(t); } }
        return -1;
    }
    public String command(String key, int a) { return nodes.get(key).cmd[a]; }
    /** Index of command cmd in state key, added if absent (group 0; network input copied from the nearest click of the state). */
    public int ensureCommand(String key, String cmd) {
        Node n = nodes.get(key); if (n == null) return -1; for (int i = 0; i < n.cmd.length; i++) if (n.cmd[i].equals(cmd)) return i;
        List<String> cmds = new ArrayList<>(Arrays.asList(n.cmd)); cmds.add(cmd); List<Integer> groups = new ArrayList<>(); for (int g : n.group) groups.add(g); groups.add(0);
        Node m = new Node(key, cmds, groups); int k = n.cmd.length;
        System.arraycopy(n.status, 0, m.status, 0, k); System.arraycopy(n.target, 0, m.target, 0, k); System.arraycopy(n.deaths, 0, m.deaths, 0, k);
        if (n.x != null && k > 0) { m.x = Arrays.copyOf(n.x, k + 1); m.x[k] = n.x[nearest(n, cmd)]; } m.phi = n.phi;
        nodes.put(key, m); return k;
    }
    static int nearest(Node n, String cmd) { if (!cmd.startsWith("C ")) return 0; String[] p = cmd.split(" "); int x = Integer.parseInt(p[1]), y = Integer.parseInt(p[2]), best = 0; long bd = Long.MAX_VALUE;
        for (int i = 0; i < n.cmd.length; i++) { if (!n.cmd[i].startsWith("C ")) continue; String[] q = n.cmd[i].split(" "); long d = (long) Math.pow(Integer.parseInt(q[1]) - x, 2) + (long) Math.pow(Integer.parseInt(q[2]) - y, 2); if (d < bd) { bd = d; best = i; } }
        return best; }
    /** True if every simple action ("A k") of the state was tried (v5 falsification of goal predicates). */
    public boolean simpleTried(String key) { Node n = nodes.get(key); if (n == null) return false; for (int i = 0; i < n.cmd.length; i++) if (n.cmd[i].startsWith("A ") && n.status[i] == UNTESTED) return false; return true; }
    /** True if action a of state key killed twice (closed as deadly). */
    public boolean dead(String key, int a) { Node n = nodes.get(key); return n != null && a >= 0 && a < n.cmd.length && n.status[a] == DEAD; }
    /** Target recorded for action a of state key (null if untested or deadly). */
    public String target(String key, int a) { Node n = nodes.get(key); return n == null || a < 0 || a >= n.cmd.length || n.status[a] == UNTESTED ? null : n.target[a]; }
    public int size() { return nodes.size(); }

    // ------------------------------------------------------------------ frame processing (status bars, segments, priority groups)
    public static final int MASK = 16, EDGE = 3, RATIO = 5, TWINS = 3, MIN_W = 2, MAX_W = 32;
    record Seg(int colour, int area, int minX, int minY, int maxX, int maxY, int[] cells) {
        boolean rect() { return area == (maxX - minX + 1) * (maxY - minY + 1); }
    }
    /** 4-connected same-colour components over the whole frame, background included (values may include MASK). */
    static List<Seg> segments(int[][] g) {
        int h = g.length, w = h == 0 ? 0 : g[0].length; boolean[] seen = new boolean[h * w]; int[] stack = new int[h * w]; int[] cells = new int[h * w]; List<Seg> out = new ArrayList<>(); // one shared buffer (speed only)
        for (int s = 0; s < h * w; s++) { if (seen[s]) continue; int col = g[s / w][s % w], sp = 0, n = 0; stack[sp++] = s; seen[s] = true;
            int x0 = w, y0 = h, x1 = -1, y1 = -1;
            while (sp > 0) { int c = stack[--sp]; cells[n++] = c; int y = c / w, x = c % w; x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
                if (x + 1 < w && !seen[c + 1] && g[y][x + 1] == col) { seen[c + 1] = true; stack[sp++] = c + 1; }
                if (x > 0 && !seen[c - 1] && g[y][x - 1] == col) { seen[c - 1] = true; stack[sp++] = c - 1; }
                if (y + 1 < h && !seen[c + w] && g[y + 1][x] == col) { seen[c + w] = true; stack[sp++] = c + w; }
                if (y > 0 && !seen[c - w] && g[y - 1][x] == col) { seen[c - w] = true; stack[sp++] = c - w; } }
            out.add(new Seg(col, n, x0, y0, x1, y1, Arrays.copyOf(cells, n))); }
        return out;
    }
    /** Edges of the frame a segment lies entirely within (L, R, T, B). */
    static String onEdge(Seg s, int h, int w) {
        StringBuilder b = new StringBuilder(); if (s.maxX < EDGE) b.append('L'); if (s.minX >= w - EDGE) b.append('R'); if (s.maxY < EDGE) b.append('T'); if (s.minY >= h - EDGE) b.append('B'); return b.toString();
    }
    /** Status bars: segments on a frame edge that are elongated along it, or that have >= TWINS-1 identical twins on an edge. */
    public static boolean[] statusMask(int[][] g) { return statusMask(g, false); }
    /** anyColour (v5): twins are identical shapes on the same edge whatever their colour (indicators drawn in two colours). */
    public static boolean[] statusMask(int[][] g, boolean anyColour) {
        int h = g.length, w = g[0].length; List<Seg> segs = segments(g); boolean[] mask = new boolean[h * w]; boolean[] checked = new boolean[segs.size()];
        for (int i = 0; i < segs.size(); i++) { if (checked[i]) continue; checked[i] = true; Seg s = segs.get(i); String e = onEdge(s, h, w); if (e.isEmpty()) continue;
            boolean vertical = e.contains("L") || e.contains("R"), horizontal = e.contains("T") || e.contains("B");
            double ratio = (s.maxX - s.minX + 1) / (double) (s.maxY - s.minY + 1);
            boolean elongated = (horizontal && ratio >= RATIO) || (vertical && ratio <= 1.0 / RATIO);
            List<Integer> members = new ArrayList<>(List.of(i));
            if (!elongated) { for (int j = 0; j < segs.size(); j++) { Seg t = segs.get(j); if (j == i || (!anyColour && t.colour != s.colour) || t.area != s.area || t.rect() != s.rect()) continue;
                    String te = onEdge(t, h, w); boolean shared = false; for (char c : te.toCharArray()) if (e.indexOf(c) >= 0) shared = true;
                    if (shared) { members.add(j); checked[j] = true; } }
                if (members.size() < TWINS) continue; }
            for (int m : members) for (int c : segs.get(m).cells) mask[c] = true; }
        return mask;
    }
    public static int[][] applyMask(int[][] g, boolean[] mask) {
        int h = g.length, w = g[0].length; int[][] m = new int[h][w];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) m[y][x] = mask != null && y * w + x < mask.length && mask[y * w + x] ? MASK : g[y][x];
        return m;
    }
    public static String key(int[][] masked) { StringBuilder b = new StringBuilder(masked.length * (masked.length == 0 ? 0 : masked[0].length) + 4);
        for (int[] r : masked) { for (int v : r) b.append((char) ('a' + v)); b.append('/'); } return b.toString(); }
    /** Priority group of a click segment: 0 salient+medium, 1 medium, 2 salient, 3 other, 4 status bar. */
    static int group(Seg s) {
        int bw = s.maxX - s.minX + 1, bh = s.maxY - s.minY + 1; boolean salient = s.colour >= 6 && s.colour <= 15, medium = bw >= MIN_W && bw <= MAX_W && bh >= MIN_W && bh <= MAX_W;
        if (salient && medium) return 0; if (medium) return 1; if (salient) return 2; if (s.colour != MASK) return 3; return 4;
    }
}
