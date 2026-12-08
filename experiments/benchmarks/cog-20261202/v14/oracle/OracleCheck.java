package fr.rcrn.arc;
import java.io.*; import java.nio.file.*; import java.util.*;
/** v14 §3 instrument check: replays generator transitions through GroundOracle with the agent's own segmentation (ObjectModel.Scene). Usage: OracleCheck <log> <oracle-dir>. Not part of any agent. */
public class OracleCheck {
    public static void main(String[] a) throws Exception {
        Deque<String> hist = new ArrayDeque<>(); BufferedReader br = new BufferedReader(new FileReader(a[0])); GroundOracle O = null; String l; int level = 0; String env = "";
        long[] tot = new long[16]; Map<String, long[]> per = new TreeMap<>(); Map<String, Integer> err = new TreeMap<>();
        while ((l = br.readLine()) != null) {
            String[] p = l.split(" ");
            switch (p[0]) {
                case "S" -> { env = p[1]; O = GroundOracle.load(a[1] + "/" + env + ".txt"); level = 0; }
                case "L" -> { hist.add(l); level++; O.resetLife(); }
                case "R" -> { hist.add(l); O.resetLife(); }
                case "C" -> { level = Integer.parseInt(p[1]); int x = Integer.parseInt(p[2]), y = Integer.parseInt(p[3]); char role = p[4].charAt(0); String hex = br.readLine(); int[][] g = new int[64][64]; for (int i = 0; i < 4096; i++) g[i / 64][i % 64] = Character.digit(hex.charAt(i), 16);
                    boolean[] delta = new boolean[4096]; if (p.length > 5 && !p[5].isEmpty()) for (String t : p[5].split(",")) delta[Integer.parseInt(t)] = true;
                    ObjectModel.Scene S = new ObjectModel.Scene(g);
                    { int tc = GroundOracle.id((x - GroundOracle.OX) / GroundOracle.CS, (y - GroundOracle.OY) / GroundOracle.CS); int i0 = S.segOf[y * S.w + x];
                      if (!S.isObj(i0) || GroundOracle.cellOf(S, i0) != tc) { int best = -1, ba = -1; for (int j : S.objs) if (GroundOracle.cellOf(S, j) == tc && S.seg(j).area() > ba) { best = j; ba = S.seg(j).area(); }
                          if (best >= 0) { int cc = ConceptMemory.cell(S, best); x = cc % S.w; y = cc / S.w; } } } // the agent clicks a pixel of the perceived object (ArcAgent.central), same grid cell as the generator's hit box
                    int c0 = O.coveredModule, a0 = O.abstainOther, m0 = O.groundMiss, o0 = O.outside, pos0 = O.pos, posOk0 = O.posOk, neg0 = O.neg, negOk0 = O.negOk, ap0 = O.actorPred, ao0 = O.actorOk;
                    O.onClick(level, S, x, y, delta);
                    String cls = O.coveredModule > c0 ? "covered" : O.abstainOther > a0 ? "abstain" : O.groundMiss > m0 ? "miss" : O.outside > o0 ? "outside" : "noobj";
                    long[] t = per.computeIfAbsent(env.substring(0, 7), k -> new long[16]);
                    for (long[] z : new long[][]{tot, t}) { z[0]++; if (role == 'a' || role == 'g') { z[1]++; if (cls.equals("covered")) z[2]++; else z[3]++; } if (role == 'o') { z[4]++; if (cls.equals("abstain")) z[5]++; }
                        z[6] += O.pos - pos0; z[7] += O.posOk - posOk0; z[8] += O.neg - neg0; z[9] += O.negOk - negOk0; z[10] += O.actorPred - ap0; z[11] += O.actorOk - ao0; }
                    String bad = (role == 'a' || role == 'g') && !cls.equals("covered") ? "grounding:" + role + ":" + cls : (role == 'n' && !cls.equals("noobj") ? "ghost:" + cls : (O.pos - pos0 > 0 && O.posOk == posOk0) || (O.neg - neg0 > 0 && O.negOk == negOk0) || (O.actorPred - ap0 > 0 && O.actorOk == ao0) ? "content:" + role : null);
                    String hl = l.split(" ")[0] + " " + l.split(" ")[1] + " " + l.split(" ")[2] + "," + l.split(" ")[3]; hist.add(hl + " role=" + role + " pos+" + (O.pos - pos0) + " neg+" + (O.neg - neg0) + " ch=" + GroundOracle.cellChanged(GroundOracle.cellOfPx(x, y), delta, 64, 64)); while (hist.size() > 9) hist.poll();
                    if (bad != null) { if (System.getenv("CHK_DEBUG") != null) System.out.println("HIST " + String.join(" ;; ", hist)); err.merge(bad, 1, Integer::sum); if (System.getenv("CHK_DEBUG") != null) System.out.println("ERR " + env + " L" + level + " " + bad + " xy=" + x + "," + y + " pos+" + (O.pos - pos0) + " neg+" + (O.neg - neg0) + " changed=" + GroundOracle.cellChanged(GroundOracle.cellOfPx(x, y), delta, 64, 64)); }
                }
                default -> { }
            }
        }
        System.out.println("clicks " + tot[0] + " | module-object clicks (truth a/g) " + tot[1] + " covered " + tot[2] + " grounding-miss " + tot[3] + " | other-object clicks " + tot[4] + " abstained " + tot[5]);
        System.out.printf("gate predictions: positive %d ok %d (%.4f) ; negative %d ok %d (%.4f) ; actor predictions %d ok %d (%.4f)%n", tot[6], tot[7], tot[7] / (double) Math.max(1, tot[6]), tot[8], tot[9], tot[9] / (double) Math.max(1, tot[8]), tot[10], tot[11], tot[11] / (double) Math.max(1, tot[10]));
        long n = tot[6] + tot[8] + tot[10], ok = tot[7] + tot[9] + tot[11]; System.out.printf("overall exactness %d/%d = %.4f ; coverage %.4f%n", ok, n, ok / (double) Math.max(1, n), tot[2] / (double) Math.max(1, tot[1]));
        System.out.println("errors: " + err); for (var e : per.entrySet()) { long[] z = e.getValue(); System.out.printf("  %s clicks %d module %d covered %d pos %d/%d neg %d/%d actor %d/%d%n", e.getKey(), z[0], z[1], z[2], z[7], z[6], z[9], z[8], z[11], z[10]); }
    }
}
