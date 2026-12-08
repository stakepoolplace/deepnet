package fr.rcrn.arc;

import com.fasterxml.jackson.databind.*;
import com.fasterxml.jackson.databind.node.*;
import java.io.*;
import java.util.*;

/** v11 (docs/ARC3_V11_PREREGISTRATION_2026-12-02.md): client of scripts/arc3_llm_goal.py, which asks an LLM for goal programs
 * violation(objs) and certifies them on observed frames. Frames are sent as object lists (same convention on both sides: 4-connected
 * same-colour segments of a masked frame, background and masked pixels excluded, segments larger than 30% of the frame excluded). */
public final class LlmGoals implements Closeable {
    final Process proc; final BufferedReader in; final PrintWriter out; final ObjectMapper json = new ObjectMapper();
    public int calls = 0, certified = 0; public double seconds = 0; public String lastPlanInfo = "";
    public LlmGoals(String python, String script) throws IOException {
        proc = new ProcessBuilder(python, script).redirectError(ProcessBuilder.Redirect.DISCARD).start();
        in = new BufferedReader(new InputStreamReader(proc.getInputStream())); out = new PrintWriter(new OutputStreamWriter(proc.getOutputStream()), true);
    }
    /** Objects of a masked frame: {colour, x, y, w, h, n}, sorted by colour, y, x. */
    public static List<int[]> objects(int[][] g) {
        int h = g.length, w = g[0].length; int[] cnt = new int[17]; for (int[] r : g) for (int v : r) cnt[Math.min(v, 16)]++;
        int bg = 0; for (int c = 1; c < 17; c++) if (cnt[c] > cnt[bg]) bg = c;
        List<int[]> out = new ArrayList<>();
        for (CognitiveMap.Seg s : CognitiveMap.segments(g)) { if (s.colour() == bg || s.colour() >= 16 || s.area() > 0.3 * h * w) continue;
            out.add(new int[]{s.colour(), s.minX(), s.minY(), s.maxX() - s.minX() + 1, s.maxY() - s.minY() + 1, s.area()}); }
        out.sort((a, b) -> a[0] != b[0] ? Integer.compare(a[0], b[0]) : a[2] != b[2] ? Integer.compare(a[2], b[2]) : Integer.compare(a[1], b[1]));
        return out;
    }
    ArrayNode frames(List<int[][]> gs) { ArrayNode a = json.createArrayNode(); for (int[][] g : gs) { ArrayNode f = a.addArray(); for (int[] o : objects(g)) { ArrayNode t = f.addArray(); for (int v : o) t.add(v); } } return a; }
    JsonNode request(ObjectNode q) throws IOException { out.println(json.writeValueAsString(q)); String line = in.readLine(); if (line == null) throw new EOFException("llm goal process closed"); return json.readTree(line); }
    /** Synthesis: id of a certified program, or -1. */
    public int synth(List<int[][]> wins, List<int[][]> nonwins) {
        try { long t0 = System.currentTimeMillis(); ObjectNode q = json.createObjectNode(); q.put("cmd", "synth"); q.set("win", frames(wins)); q.set("nonwin", frames(nonwins));
            JsonNode r = request(q); calls++; seconds += (System.currentTimeMillis() - t0) / 1000.0;
            if (r.path("ok").asBoolean(false)) { certified++; return r.get("id").asInt(); } return -1;
        } catch (IOException e) { return -1; }
    }
    /** Violations of programs ids on frames: [frame][program], GoalGrammar.UNDEFINED where a program fails. */
    public double[][] eval(int[] ids, List<int[][]> gs) {
        double[][] v = new double[gs.size()][ids.length]; for (double[] r : v) Arrays.fill(r, GoalGrammar.UNDEFINED);
        try { ObjectNode q = json.createObjectNode(); q.put("cmd", "eval"); ArrayNode a = q.putArray("ids"); for (int i : ids) a.add(i); q.set("objs", frames(gs));
            JsonNode r = request(q).path("v");
            for (int f = 0; f < gs.size() && f < r.size(); f++) for (int i = 0; i < ids.length && i < r.get(f).size(); i++) { JsonNode x = r.get(f).get(i); if (x != null && x.isNumber()) v[f][i] = Math.max(0, x.asDouble()); }
        } catch (IOException e) { }
        return v;
    }
    /** v11 M11-D: dynamics synthesis from observed transitions (before frame, command, after frame); id or -1. */
    public int dsynth(List<int[][]> before, List<String> cmds, List<int[][]> after) {
        try { long t0 = System.currentTimeMillis(); ObjectNode q = json.createObjectNode(); q.put("cmd", "dsynth"); ArrayNode t = q.putArray("trans");
            ArrayNode b = frames(before), a = frames(after); for (int i = 0; i < cmds.size(); i++) { ArrayNode e = t.addArray(); e.add(b.get(i)); e.add(cmds.get(i)); e.add(a.get(i)); }
            JsonNode r = request(q); calls++; seconds += (System.currentTimeMillis() - t0) / 1000.0; return r.path("ok").asBoolean(false) ? r.get("id").asInt() : -1;
        } catch (IOException e) { return -1; } }
    /** v11 M11-D: plan in the dynamics program toward violation 0 of the goal program; commands and predicted object lists, or null. */
    public Object[] plan(int goal, int dyn, int[][] cur, int[] simple, boolean click) {
        try { ObjectNode q = json.createObjectNode(); q.put("cmd", "plan"); q.put("goal", goal); q.put("dyn", dyn); q.set("objs", frames(Collections.singletonList(cur)).get(0));
            ArrayNode s = q.putArray("simple"); for (int k : simple) s.add(k); q.put("click", click);
            JsonNode r = request(q); lastPlanInfo = r.path("info").asText(""); if (!r.path("ok").asBoolean(false)) return null; List<String> acts = new ArrayList<>(); List<List<int[]>> states = new ArrayList<>();
            for (JsonNode a : r.get("actions")) acts.add(a.asText());
            for (JsonNode st : r.get("states")) { List<int[]> l = new ArrayList<>(); for (JsonNode o : st) { int[] v = new int[6]; for (int i = 0; i < 6; i++) v[i] = o.get(i).asInt(); l.add(v); } states.add(l); }
            return new Object[]{acts, states};
        } catch (IOException e) { return null; } }
    /** Same objects (as multisets of {colour, x, y, w, h, n})? */
    public static boolean same(List<int[]> a, List<int[]> b) { if (a.size() != b.size()) return false; List<String> x = new ArrayList<>(), y = new ArrayList<>();
        for (int[] o : a) x.add(Arrays.toString(o)); for (int[] o : b) y.add(Arrays.toString(o)); Collections.sort(x); Collections.sort(y); return x.equals(y); }
    public double cost() { try { ObjectNode q = json.createObjectNode(); q.put("cmd", "usage"); return request(q).path("cost").asDouble(0); } catch (IOException e) { return -1; } }
    @Override public void close() { try { out.println("{\"cmd\":\"quit\"}"); proc.waitFor(); } catch (Exception e) { proc.destroy(); } }
}
