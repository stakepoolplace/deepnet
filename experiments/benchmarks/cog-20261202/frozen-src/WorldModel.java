package fr.rcrn.arc;

import java.util.*;

/** Learned world model of one level, used for planning in imagination (prospective simulation), ARC-AGI-3 v4.
 * Learned only from executed transitions (masked frames). Two generic rule families per action, each checked against every
 * observation of that action:
 *  - factored local effect: the action only rewrites a region R_a (cells it was ever seen to change); the rewrite depends only
 *    on the content of R_a (exact table). When one content leads to two different results, the context region is enlarged
 *    (dilation) until the table is consistent, at most CONTEXT times; otherwise the rule is rejected.
 *  - cell transport: each rewritten cell i either receives the previous content of a unique source cell pi(i) (rotations,
 *    shifts: the source is the only cell whose colour sequence over all observations equals the sequence of i's new colours),
 *    or follows its own colour map (old colour -> new colour, consistent over all observations). The rule holds only if every
 *    rewritten cell is explained one way or the other.
 * A prediction is returned only when a validated rule covers the queried state; otherwise null (unknown). */
public final class WorldModel {
    public static final int CONTEXT = 2, MAX_OBS = 400;
    final int h, w;
    final class Rule {
        final List<byte[]> before = new ArrayList<>(), after = new ArrayList<>();
        boolean[] changed; int dilation = 0; boolean tableOk = false, permOk = false; int version = -1, built = -2;
        long[] sigA, sigB; byte[][] cmap; boolean[] cmapBad; // colour-sequence signatures (sources / targets) and per-cell colour maps
        Map<String,byte[]> table; int[] region, perm, write; // write = cells of R_a (rewritten); region = R_a dilated (key)
    }
    final Map<String,Rule> rules = new HashMap<>(); public int predictions = 0, hits = 0;
    public WorldModel(int h, int w) { this.h = h; this.w = w; }
    static byte[] flat(int[][] g) { int h = g.length, w = g[0].length; byte[] b = new byte[h * w]; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) b[y * w + x] = (byte) g[y][x]; return b; }

    public void observe(String action, int[][] s, int[][] s2) {
        if (s.length != h || s2.length != h || s[0].length != w || s2[0].length != w) return;
        Rule r = rules.computeIfAbsent(action, k -> new Rule()); if (r.before.size() >= MAX_OBS) return;
        byte[] a = flat(s), b = flat(s2); r.before.add(a); r.after.add(b);
        if (r.changed == null) { r.changed = new boolean[h * w]; r.sigA = new long[h * w]; r.sigB = new long[h * w]; r.cmap = new byte[h * w][17]; r.cmapBad = new boolean[h * w]; for (byte[] m : r.cmap) Arrays.fill(m, (byte) -1); }
        for (int i = 0; i < a.length; i++) { if (a[i] != b[i]) r.changed[i] = true; r.sigA[i] = r.sigA[i] * 1000003L + a[i] + 1; r.sigB[i] = r.sigB[i] * 1000003L + b[i] + 1;
            byte prev = r.cmap[i][a[i]]; if (prev == -1) r.cmap[i][a[i]] = b[i]; else if (prev != b[i]) r.cmapBad[i] = true; }
        r.version++;
    }
    /** Rebuild rule r after new observations: table (with context dilation) and permutation. */
    void build(Rule r) {
        if (r.built == r.version) return; r.built = r.version;
        List<Integer> wr = new ArrayList<>(); for (int i = 0; i < h * w; i++) if (r.changed[i]) wr.add(i); r.write = wr.stream().mapToInt(i -> i).toArray();
        r.tableOk = false; r.permOk = false; if (r.write.length == 0) { r.tableOk = true; r.table = new HashMap<>(); r.region = new int[0]; return; }
        for (int dil = r.dilation; dil <= CONTEXT; dil++) { int[] region = dilate(r.changed, dil); Map<String,byte[]> t = new HashMap<>(); boolean ok = true;
            for (int k = 0; k < r.before.size() && ok; k++) { String key = key(r.before.get(k), region); byte[] out = project(r.after.get(k), r.write); byte[] prev = t.putIfAbsent(key, out); if (prev != null && !Arrays.equals(prev, out)) ok = false; }
            if (ok) { r.table = t; r.region = region; r.dilation = dil; r.tableOk = true; break; } }
        // transport: unique source by colour-sequence signature, else the cell's own colour map
        // cells with identical colour histories are interchangeable sources (e.g. the cells of one object): take the nearest (locality of motion)
        Map<Long,List<Integer>> bySig = new HashMap<>(); for (int j = 0; j < h * w; j++) bySig.computeIfAbsent(r.sigA[j], k -> new ArrayList<>()).add(j);
        int n = r.write.length; int[] perm = new int[n];
        for (int i = 0; i < n; i++) { int cell = r.write[i]; List<Integer> cs = bySig.get(r.sigB[cell]); Integer src = null;
            if (cs != null) { int bd = Integer.MAX_VALUE; for (int j : cs) { int d = Math.abs(j % w - cell % w) + Math.abs(j / w - cell / w); if (d < bd) { bd = d; src = j; } } }
            if (src != null && src >= 0) perm[i] = src; else if (!r.cmapBad[cell]) perm[i] = -1 - cell; else { if (System.getenv("ARC_WDEBUG") != null) System.err.println("transport fail cell=" + cell + " (" + cell % w + "," + cell / w + ") src=" + src + " obs=" + r.before.size()); return; } } // -1-cell = colour map of that cell
        r.perm = perm; r.permOk = r.before.size() >= 2;
    }
    int[] dilate(boolean[] m, int d) { List<Integer> out = new ArrayList<>(); for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { boolean in = false;
            for (int dy = -d; dy <= d && !in; dy++) for (int dx = -d; dx <= d && !in; dx++) { int yy = y + dy, xx = x + dx; if (yy >= 0 && xx >= 0 && yy < h && xx < w && m[yy * w + xx]) in = true; }
            if (in) out.add(y * w + x); } return out.stream().mapToInt(i -> i).toArray(); }
    static String key(byte[] g, int[] region) { char[] c = new char[region.length]; for (int i = 0; i < region.length; i++) c[i] = (char) ('a' + g[region[i]]); return new String(c); }
    static byte[] project(byte[] g, int[] cells) { byte[] o = new byte[cells.length]; for (int i = 0; i < cells.length; i++) o[i] = g[cells[i]]; return o; }

    /** Predicted next frame, or null when no validated rule covers this state. */
    public byte[] predict(String action, byte[] s) {
        Rule r = rules.get(action); if (r == null || r.before.isEmpty()) return null; build(r); predictions++;
        if (r.tableOk) { byte[] out = r.table.get(key(s, r.region)); if (out != null) { byte[] t = s.clone(); for (int i = 0; i < r.write.length; i++) t[r.write[i]] = out[i]; hits++; return t; } }
        if (r.permOk) { byte[] t = s.clone();
            for (int i = 0; i < r.write.length; i++) { int p = r.perm[i]; if (p >= 0) t[r.write[i]] = s[p]; else { byte m = r.cmap[-1 - p][s[r.write[i]]]; if (m == -1) return null; t[r.write[i]] = m; } }
            hits++; return t; }
        return null;
    }
    public boolean knows(String action) { return rules.containsKey(action); }
    /** Debug summary of the learned rules. */
    public String summary() { StringBuilder sb = new StringBuilder(); for (var e : rules.entrySet()) { Rule r = e.getValue(); if (r.before.isEmpty()) continue; build(r);
            int amb = 0; if (r.write != null && r.write.length > 0 && !r.permOk) amb = -1;
            sb.append(String.format("%s obs=%d write=%d table=%s(%d,dil=%d) perm=%s; ", e.getKey(), r.before.size(), r.write.length, r.tableOk, r.table == null ? 0 : r.table.size(), r.dilation, r.permOk)); }
        return sb.toString(); }
    public static int[][] grid(byte[] b, int h, int w) { int[][] g = new int[h][w]; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) g[y][x] = b[y * w + x]; return g; }
}
