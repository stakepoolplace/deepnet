package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — CONS-UNIT2 v2 (directive « Première validation expérimentale de HCMT », §12) : monde changé W″ plus exigeant que Seg09 (non modifié).
 * Plusieurs idiomes (2), plusieurs motifs dépendants du contexte (2) avec trois classes de contexte, invalidation par chevauchement et subdivision.
 * Conditions nommées K0–K4 (≠ partitions réservées C1–C4) :
 *  K0 adaptation complète sans réorganisation ; K1 adaptation, opérateur figé (diagnostic) ; K2 réorganisation structurelle (détection sans oracle + révision ;
 *  seules les unités signalées/créées apprennent ; opérateur figé) ; K3 adaptation + réorganisation (tout plastique) ; K4 oracle de réorganisation (tout plastique) ;
 *  K4f même oracle avec la plasticité de K2. Mécanismes de détection/révision recopiés de Seg09 (paramétrés par W″). Critères : consunit2/v2/CRITERES_VALIDITE.md.
 */
public final class Seg10 {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    static final int A = 0, B = 1, C = 2, Dt = 3, NONE = 4; static final String[] TN = { "a_invalide", "b_subdiviser", "c_fusionner", "d_contexte", "aucun" };
    static final int NI = 2, ND = 2, MID_N1 = 12, MID_N2 = 13, MID_B1 = 14, MID_B2 = 15, MID_F0 = 16;

    // ================================================================ monde changé W″
    static final class World { final Seg05 W; final boolean[] on; final List<Seg09.Code> inv = new ArrayList<>(); final Map<String, Integer> idx = new HashMap<>(); int maxLen = 1;
        int mA = -1, mB = -1, kB; int[] cA, cB; Seg09.Code N1, N2, B1, B2; final int[] mC1 = new int[NI], mC2 = new int[NI], mD = new int[ND]; final int[][] c1 = new int[NI][], c2 = new int[NI][];
        final Seg09.Code[] F = new Seg09.Code[NI]; final int[][] eD = new int[ND][3]; final int[] cls = new int[AbsWorld.NM]; final List<Integer> unaffected = new ArrayList<>();
        boolean sealed = false; long queries = 0, rejected = 0, accepted = 0;
        World(Seg05 W, long seed, boolean[] on) { this.W = W; this.on = on.clone(); for (int attempt = 0; attempt < 400; attempt++) { Random r = new Random(seed * 97 + 5 + attempt * 1000003L); if (tryBuild(r, W.w.lex)) return; } throw new IllegalStateException("monde changé introuvable"); }
        int[] code0(int m) { return W.w.lex.code.get(W.w.lex.variants.get(m).get(0)); }
        boolean tryBuild(Random r, AbsWorld.Lex lx) { inv.clear(); idx.clear(); unaffected.clear(); Arrays.fill(cls, 0); maxLen = 1;
            List<Integer> ms = new ArrayList<>(); for (int m = 0; m < AbsWorld.NM; m++) ms.add(m); Collections.shuffle(ms, r);
            mB = -1; mA = -1; for (int m : ms) if (mB < 0 && code0(m).length >= 4) mB = m; for (int m : ms) if (mA < 0 && m != mB && code0(m).length >= 3) mA = m; if (mA < 0 || mB < 0) return false;
            List<Integer> rest = new ArrayList<>(); for (int m : ms) if (m != mA && m != mB) rest.add(m);
            for (int i = 0; i < NI; i++) { mC1[i] = rest.get(2 * i); mC2[i] = rest.get(2 * i + 1); } for (int j = 0; j < ND; j++) mD[j] = rest.get(2 * NI + j);
            for (int k = 2 * NI + ND; k < rest.size(); k++) unaffected.add(rest.get(k)); // 4 motifs non affectés
            cls[unaffected.get(0)] = 1; cls[unaffected.get(1)] = 1; cls[unaffected.get(2)] = 2; // classe 0 : tout autre précédent (début, motifs affectés, 4e non affecté)
            cA = code0(mA); cB = code0(mB); kB = cB.length / 2;
            int[] n2 = Arrays.copyOf(Arrays.copyOfRange(cA, 2, cA.length), cA.length - 1); n2[n2.length - 1] = r.nextInt(AbsWorld.NL);
            N1 = new Seg09.Code(Arrays.copyOfRange(cA, 0, 2), MID_N1, 1 + r.nextInt(5)); N2 = new Seg09.Code(n2, MID_N2, 1 + r.nextInt(5));
            int e1, e2 = -1, tries = 0; do { e1 = 1 + r.nextInt(5); for (int g = 0; g < 6; g++) if (AbsWorld.COMP[e1][g] == lx.effect[mB]) e2 = g; } while (e2 <= 0 && tries++ < 50); if (e2 <= 0) return false;
            B1 = new Seg09.Code(Arrays.copyOfRange(cB, 0, kB), MID_B1, e1); B2 = new Seg09.Code(Arrays.copyOfRange(cB, kB, cB.length), MID_B2, e2);
            for (int i = 0; i < NI; i++) { c1[i] = code0(mC1[i]); c2[i] = code0(mC2[i]); int comp = AbsWorld.COMP[lx.effect[mC1[i]]][lx.effect[mC2[i]]]; int g; do g = r.nextInt(6); while (g == comp);
                int[] fs = new int[c1[i].length + c2[i].length]; System.arraycopy(c1[i], 0, fs, 0, c1[i].length); System.arraycopy(c2[i], 0, fs, c1[i].length, c2[i].length); F[i] = new Seg09.Code(fs, MID_F0 + i, g); }
            for (int j = 0; j < ND; j++) { eD[j][0] = lx.effect[mD[j]]; do eD[j][1] = r.nextInt(6); while (eD[j][1] == eD[j][0]); do eD[j][2] = r.nextInt(6); while (eD[j][2] == eD[j][0] || eD[j][2] == eD[j][1]); }
            for (int ci = 0; ci < lx.code.size(); ci++) { int m = lx.motifOfCode.get(ci); if (m < 0) continue; if ((on[A] && m == mA) || (on[B] && m == mB)) continue; addCode(new Seg09.Code(lx.code.get(ci), m, lx.effect[m])); }
            if (on[A]) { if (idx.containsKey(Arrays.toString(N2.s)) || idx.containsKey(Arrays.toString(N1.s))) return false; addCode(N1); addCode(N2); } if (on[B]) { if (idx.containsKey(Arrays.toString(B1.s)) || idx.containsKey(Arrays.toString(B2.s))) return false; addCode(B1); addCode(B2); }
            if (on[C]) for (int i = 0; i < NI; i++) { if (idx.containsKey(Arrays.toString(F[i].s))) return false; addCode(F[i]); }
            Set<String> seen = new HashSet<>(); for (Seg09.Code c : inv) if (!seen.add(Arrays.toString(c.s))) return false; return true; }
        void addCode(Seg09.Code c) { idx.put(Arrays.toString(c.s), inv.size()); inv.add(c); maxLen = Math.max(maxLen, c.s.length); }
        int dIndex(int mid) { for (int j = 0; j < ND; j++) if (mD[j] == mid) return j; return -1; }
        int clsOf(int prevMid) { return prevMid >= 0 && prevMid < AbsWorld.NM ? cls[prevMid] : 0; }
        int effIn(Seg09.Code c, int prevMid) { int j = on[Dt] ? dIndex(c.mid) : -1; if (j >= 0) return eD[j][clsOf(prevMid)]; return c.eff; }
        int exec(int s, int[] L, int from, int to) { queries++; int i = from, prev = -1; while (i < to) { Seg09.Code c = longest(L, i, to); if (c == null) { i++; prev = -1; continue; } s = AbsWorld.COMP[s][effIn(c, prev)]; prev = c.mid; i += c.s.length; } return s; }
        Seg09.Code longest(int[] L, int i, int to) { for (int len = Math.min(maxLen, to - i); len >= 1; len--) { Integer k = idx.get(Arrays.toString(Arrays.copyOfRange(L, i, i + len))); if (k != null) return inv.get(k); } return null; }
        boolean isF(Seg09.Code c) { for (Seg09.Code f : F) if (c == f) return true; return false; }
        Set<Integer> events(int[] L) { Set<Integer> ev = new HashSet<>(); int i = 0, prev = -1; while (i < L.length) { Seg09.Code c = longest(L, i, L.length); if (c == null) { i++; prev = -1; continue; }
                if (c == N1 || c == N2) ev.add(A); if (c == B1 || c == B2) ev.add(B); if (on[C] && isF(c)) ev.add(C); if (on[Dt] && dIndex(c.mid) >= 0 && clsOf(prev) != 0) ev.add(Dt); prev = c.mid; i += c.s.length; } return ev; }
        static final class Stream { int[] L; int intended; List<Seg09.Code> seq = new ArrayList<>(); Set<Integer> ev; }
        Stream stream(Random r, int kmin, int kmax, int force) { AbsWorld.Lex lx = W.w.lex; if (force >= 0 && force < 4 && !on[force]) throw new IllegalArgumentException("type inactif");
            for (int guard = 0; guard < 20000; guard++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, kmin, kmax)); int K = e.K; int[] mo = e.motifs.clone(); int[] vc = e.variantCode.clone();
                if (force == A || force == B) { int p = r.nextInt(K); mo[p] = force == A ? mA : mB; vc[p] = lx.variants.get(mo[p]).get(0); }
                if (force == C) { if (K < 2) continue; int p = r.nextInt(K - 1), i = r.nextInt(NI); mo[p] = mC1[i]; mo[p + 1] = mC2[i]; vc[p] = lx.variants.get(mC1[i]).get(0); vc[p + 1] = lx.variants.get(mC2[i]).get(0); }
                if (force == Dt) { if (K < 2) continue; int p = 1 + r.nextInt(K - 1), j = r.nextInt(ND), want = 1 + r.nextInt(2); List<Integer> sl = new ArrayList<>(); for (int m = 0; m < AbsWorld.NM; m++) if (cls[m] == want) sl.add(m);
                    mo[p - 1] = sl.get(r.nextInt(sl.size())); mo[p] = mD[j]; vc[p - 1] = lx.variants.get(mo[p - 1]).get(r.nextInt(lx.variants.get(mo[p - 1]).size())); vc[p] = lx.variants.get(mD[j]).get(r.nextInt(lx.variants.get(mD[j]).size())); }
                Stream st = new Stream(); List<Integer> letters = new ArrayList<>();
                for (int k = 0; k < K; k++) { int m = mo[k]; List<Seg09.Code> parts = new ArrayList<>();
                    if (on[A] && m == mA) { int pat = r.nextInt(3); if (pat != 1) parts.add(N1); if (pat != 0) parts.add(N2); }
                    else if (on[B] && m == mB) { int pat = r.nextInt(3); if (pat != 1) parts.add(B1); if (pat != 0) parts.add(B2); }
                    else parts.add(new Seg09.Code(lx.code.get(vc[k]), m, lx.effect[m]));
                    for (Seg09.Code c : parts) { st.seq.add(c); for (int x : c.s) letters.add(x); } }
                st.L = letters.stream().mapToInt(x -> x).toArray(); st.ev = events(st.L);
                if (force >= 0 && force < 4 && !st.ev.equals(Collections.singleton(force))) continue; if (force == NONE && !st.ev.isEmpty()) continue;
                List<String> want = new ArrayList<>(); int s = 0, prev = -1;
                for (int k = 0; k < st.seq.size(); k++) { Seg09.Code c = st.seq.get(k); int fi = -1; if (on[C] && k + 1 < st.seq.size()) for (int i = 0; i < NI; i++) if (Arrays.equals(c.s, c1[i]) && Arrays.equals(st.seq.get(k + 1).s, c2[i])) fi = i;
                    if (fi >= 0) { s = AbsWorld.COMP[s][F[fi].eff]; prev = F[fi].mid; want.add(Arrays.toString(F[fi].s)); k++; continue; } s = AbsWorld.COMP[s][effIn(c, prev)]; prev = c.mid; want.add(Arrays.toString(c.s)); }
                List<String> got = new ArrayList<>(); int i = 0; boolean amb = false; while (i < st.L.length) { Seg09.Code c = longest(st.L, i, st.L.length); if (c == null) { amb = true; break; } got.add(Arrays.toString(c.s)); i += c.s.length; }
                if (amb || !got.equals(want)) { rejected++; continue; } accepted++; st.intended = s; return st; }
            throw new IllegalStateException("flux"); }
        /** flux d'entraînement : moitié naturel, moitié avec un événement injecté (densité de Seg09, non réduite). */
        Stream trainStream(Random r) { List<Integer> act = new ArrayList<>(); for (int t = 0; t < 4; t++) if (on[t]) act.add(t); return stream(r, 1, 4, act.isEmpty() || r.nextBoolean() ? -1 : act.get(r.nextInt(act.size()))); }
        Seg05.Item t1(Random r) { Seg05.Item it = new Seg05.Item(); it.L = trainStream(r).L; it.x0 = r.nextInt(6); it.from = 0; it.to = it.L.length; it.target = exec(it.x0, it.L, 0, it.L.length); return it; }
        Seg05.Item t2(Seg05.Model m, Random r) { Seg05.Item it = new Seg05.Item(); it.L = trainStream(r).L; int[] sp = m.span(it.L, r); it.from = sp[0]; it.to = sp[1]; it.x0 = r.nextInt(6); it.target = exec(it.x0, it.L, it.from, it.to); it.t2 = true; return it; }
        // ---------------- oracle (évaluation, K4/K4f seulement)
        List<int[]> changedCodes() { List<int[]> l = new ArrayList<>(); AbsWorld.Lex lx = W.w.lex; List<int[]> ms = new ArrayList<>(); if (on[A]) ms.add(new int[] { mA }); if (on[B]) ms.add(new int[] { mB }); if (on[C]) { ms.add(mC1); ms.add(mC2); } if (on[Dt]) ms.add(mD);
            for (int[] g : ms) for (int m : g) for (int ci : lx.variants.get(m)) l.add(lx.code.get(ci)); return l; }
        boolean affected(int[] s) { if (sealed) throw new IllegalStateException("liste oracle demandée par une condition non oracle"); for (int[] c : changedCodes()) if (Seg09.World.contains(s, c) || (s.length >= 2 && Seg09.World.contains(c, s))) return true; return false; }
        List<int[]> oracleUnits() { if (sealed) throw new IllegalStateException("oracle scellé"); List<int[]> l = new ArrayList<>(); for (Seg09.Code c : inv) l.add(c.s);
            if (on[Dt]) { AbsWorld.Lex lx = W.w.lex; for (int j = 0; j < ND; j++) for (int sm = 0; sm < AbsWorld.NM; sm++) if (cls[sm] != 0) for (int ci : lx.variants.get(sm)) for (int di : lx.variants.get(mD[j])) { int[] a = lx.code.get(ci), b = lx.code.get(di); int[] p = new int[a.length + b.length]; System.arraycopy(a, 0, p, 0, a.length); System.arraycopy(b, 0, p, a.length, b.length); l.add(p); } }
            return l; }
        String describe() { StringBuilder sb = new StringBuilder("mA=" + mA + " N1=" + Arrays.toString(N1.s) + " N2=" + Arrays.toString(N2.s) + " | mB=" + mB + " B1=" + Arrays.toString(B1.s) + " B2=" + Arrays.toString(B2.s));
            for (int i = 0; i < NI; i++) sb.append(" | idiome").append(i).append(" ").append(mC1[i]).append("·").append(mC2[i]).append(" F=e").append(F[i].eff); for (int j = 0; j < ND; j++) sb.append(" | contexte mD").append(j).append("=").append(mD[j]).append(" e=").append(Arrays.toString(eD[j]));
            sb.append(" | non_affectes=").append(unaffected).append(" classes=").append(Arrays.toString(cls)).append(" | types=").append(Arrays.toString(on)); return sb.toString(); } }

    // ================================================================ mécanismes (recopiés de Seg09, paramétrés par W″)
    final Seg05 W; final World V; long detQ = 0, expQ = 0, repQ = 0; boolean freezeOp = false; int nAb = 0, nMg = 0, nSp = 0, nDm = 0, nMod = 0;
    Seg10(Seg05 W, World V) { this.W = W; this.V = V; }
    Set<Integer> activeSet(Seg05.Model m) { Set<Integer> s = new HashSet<>(); for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x)) s.add(x); return s; }
    boolean isolatedCorrect(Seg05.Model m, int u, Random rb) { int[] s = m.lib.seq.get(u); for (int x0 = 0; x0 < 6; x0++) if (m.predict(x0, s, 0, s.length, rb) != V.exec(x0, s, 0, s.length)) return false; return true; }
    void adapt(Seg05.Model m, int upd, Random r, int stepOffset, Set<Integer> plastic) { for (int st = 0; st < upd; st++) { m.psU.zeroGrad(); m.psO.zeroGrad(); int n = 0;
            for (int b = 0; b < 32; b++) { Seg05.Item it = V.t1(r); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            for (int b = 0; b < 16; b++) { Seg05.Item it = V.t2(m, r); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            double lr = 1e-3 * Math.min(1.0, (stepOffset + st + 1) / 100.0); double[] saved = plastic == null ? null : m.U.E.v.clone(); Seg05.step(m.psU, n, lr); if (!freezeOp) Seg05.step(m.psO, n, lr); else m.psO.zeroGrad();
            if (saved != null) for (int u = 0; u < m.lib.seq.size(); u++) if (!plastic.contains(u)) System.arraycopy(saved, u * Seg05.D, m.U.E.v, u * Seg05.D, Seg05.D); } }
    Set<Integer> detect(Seg05.Model m, Random r, int nStreams) { Map<Integer, int[]> c = new HashMap<>(); Map<String, int[]> lac = new HashMap<>(); Map<String, int[]> lacSeq = new HashMap<>(); Random rb = new Random(r.nextLong());
        for (int i = 0; i < nStreams; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { int st = k == 0 ? 0 : ends.get(k - 1); int en = ends.get(k);
                if (m.lib.isLetter(u[k])) { int k2 = k; while (k2 + 1 < u.length && m.lib.isLetter(u[k2 + 1])) k2++; en = ends.get(k2); if (en - st >= 2) { int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); detQ += 2; int pred = m.predict(pre, L, st, en, rb); int[] key = Arrays.copyOfRange(L, st, en); String ks = Arrays.toString(key); lacSeq.put(ks, key); int[] cc = lac.computeIfAbsent(ks, z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } k = k2; continue; }
                int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); detQ += 2; int pred = m.predict(pre, L, st, en, rb); int[] cc = c.computeIfAbsent(u[k], z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } }
        Set<Integer> f = new HashSet<>(); for (Map.Entry<Integer, int[]> e : c.entrySet()) if (e.getValue()[0] >= 3 && e.getValue()[1] >= Math.max(1, (int) Math.ceil(0.25 * e.getValue()[0]))) f.add(e.getKey());
        for (Map.Entry<String, int[]> e : lac.entrySet()) { int[] v = e.getValue(); if (v[0] < 3 || v[1] < Math.max(1, (int) Math.ceil(0.25 * v[0]))) continue; int[] ls = lacSeq.get(e.getKey());
            for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; int[] s = m.lib.seq.get(x); if (s.length <= ls.length) continue; if (Seg09.commonEdge(s, ls) >= 2) f.add(x); } }
        return f; }
    Map<Integer, int[]> consistency(Seg05.Model m, Random r, int n, Map<Integer, Map<Integer, int[]>> byPrev) { Map<Integer, int[]> res = new HashMap<>(); for (int i = 0; i < n; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { if (m.lib.isLetter(u[k])) continue; int st = k == 0 ? 0 : ends.get(k - 1), en = ends.get(k); int pre = V.exec(x0, L, 0, st); int[] s = m.lib.seq.get(u[k]); boolean ok = V.exec(pre, s, 0, s.length) == V.exec(x0, L, 0, en); expQ += 2;
                int[] c = res.computeIfAbsent(u[k], z -> new int[2]); c[0]++; if (!ok) c[1]++; if (byPrev != null) { int prev = k == 0 ? -1 : u[k - 1]; int[] cp = byPrev.computeIfAbsent(u[k], z -> new HashMap<>()).computeIfAbsent(prev, z -> new int[2]); cp[0]++; if (!ok) cp[1]++; } } } return res; }
    List<Seg05.Item> valSet(Seg05.Model m, long seed, int n) { Random r = new Random(seed); List<Seg05.Item> v = new ArrayList<>(); for (int i = 0; i < n; i++) v.add(V.t1(r)); for (int i = 0; i < n; i++) v.add(V.t2(m, r)); return v; }
    String revise(Seg05.Model m, long seed, Set<Integer> restrict, Set<Integer> created) { Random r = new Random(seed); int ab = 0, mg = 0, sp = 0, dm = 0, mod = 0;
        List<Seg05.Item> val = valSet(m, seed * 7 + 1, 80); expQ += val.size(); double[][] u = W.utilities(m, val);
        for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x) || (restrict != null && !restrict.contains(x))) continue; if (u[0][x] + u[1][x] <= 0) { m.lib.abandon(x); ab++; } }
        Map<String, int[]> pc = new HashMap<>(); for (int i = 0; i < 300; i++) { int[] L = V.trainStream(r).L; int[] us = m.lib.parse(L, 0, L.length, null, -1); for (int k = 0; k + 1 < us.length; k++) { String key = us[k] + "," + us[k + 1]; int[] c = pc.computeIfAbsent(key, z -> new int[3]); c[0]++; c[1] = us[k]; c[2] = us[k + 1]; } }
        List<int[]> ps = new ArrayList<>(pc.values()); ps.sort((p, q) -> q[0] - p[0]);
        for (int[] p : ps) { if (mg >= 8 || p[0] < 5) break; if (restrict != null && !(restrict.contains(p[1]) || restrict.contains(p[2]) || created.contains(p[1]) || created.contains(p[2]))) continue; int len = m.lib.seq.get(p[1]).length + m.lib.seq.get(p[2]).length; if (len > 8) continue; int[] s = new int[len]; System.arraycopy(m.lib.seq.get(p[1]), 0, s, 0, m.lib.seq.get(p[1]).length); System.arraycopy(m.lib.seq.get(p[2]), 0, s, m.lib.seq.get(p[1]).length, m.lib.seq.get(p[2]).length); if (m.lib.idx.containsKey(Arrays.toString(s))) continue; created.add(m.lib.merge(p[1], p[2])); mg++; }
        Map<Integer, Map<Integer, int[]>> byPrev = new HashMap<>(); Map<Integer, int[]> cons = consistency(m, r, 200, byPrev);
        for (Map.Entry<Integer, int[]> en : cons.entrySet()) { int x = en.getKey(); int[] c = en.getValue(); if (restrict != null && !restrict.contains(x)) continue; if (c[0] < 4 || c[1] < Math.max(1, c[0] / 4)) continue; sp++; int[] s = m.lib.seq.get(x);
            for (int k = 1; k < s.length; k++) for (int[] h : new int[][] { Arrays.copyOfRange(s, 0, k), Arrays.copyOfRange(s, k, s.length) }) { if (h.length < 2) continue; Integer e = m.lib.idx.get(Arrays.toString(h)); if (e == null) created.add(m.lib.add(h, "subdivision")); else m.lib.keep(e); }
            Set<Integer> good = new HashSet<>(); for (Map.Entry<Integer, int[]> pe : byPrev.get(x).entrySet()) if (pe.getValue()[1] == 0) good.add(pe.getKey()); if (!good.isEmpty() && good.size() < byPrev.get(x).size()) { m.lib.revise(x, good); dm++; } }
        Random rb = new Random(seed + 3); for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x) || (restrict != null && !restrict.contains(x))) continue; if (!isolatedCorrect(m, x, rb)) { expQ += 12; Random ri = new Random(seed * 31 + x); for (int k = 0; k < Seg05.D; k++) m.U.E.v[x * Seg05.D + k] = ri.nextGaussian() * 0.1; mod++; } }
        nAb += ab; nMg += mg; nSp += sp; nDm += dm; nMod += mod; return "abandons=" + ab + " fusions=" + mg + " subdivisions=" + sp + " domaines=" + dm + " representations_modifiees=" + mod; }

    // ================================================================ évaluations (vérité de W″ ; non comptées dans les coûts)
    double accType(Seg05.Model m, int t, int N, long seed) { long q = V.queries; Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0; for (int i = 0; i < N; i++) { World.Stream s = V.stream(r, 2, 4, t); int x0 = r.nextInt(6); if (m.predict(x0, s.L, 0, s.L.length, rb) == V.exec(x0, s.L, 0, s.L.length)) ok++; } V.queries = q; return (double) ok / N; }
    Set<Integer> wrongUnits(Seg05.Model m, long seed) { long q0 = expQ; Map<Integer, int[]> cons = consistency(m, new Random(seed), 300, null); expQ = q0; Set<Integer> w = new HashSet<>(); Random rb = new Random(seed + 9);
        for (int x : activeSet(m)) { int[] c = cons.get(x); if ((c != null && c[1] > 0) || !isolatedCorrect(m, x, rb)) w.add(x); } return w; }
    /** coût de composition : nombre moyen d'applications de l'opérateur par flux naturel de W″ (= nombre d'unités du découpage). */
    double compCost(Seg05.Model m, long seed) { Random r = new Random(seed); long q = V.queries; double s = 0; int n = 300; for (int i = 0; i < n; i++) { int[] L = V.stream(r, 1, 4, -1).L; s += m.lib.parse(L, 0, L.length, null, -1).length; } V.queries = q; return s / n; }
    static double drift(double[] a, double[] b, int from, int to) { double d = 0, n = 0; for (int i = from; i < to; i++) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; } return Math.sqrt(d / Math.max(1e-12, n)); }
    static double[] flat(ParamStore ps) { int n = 0; for (Param p : ps.all()) n += p.v.length; double[] x = new double[n]; int k = 0; for (Param p : ps.all()) { System.arraycopy(p.v, 0, x, k, p.v.length); k += p.v.length; } return x; }

    static final String[] CONDS = { "K0", "K1", "K2", "K3", "K4", "K4f" };
    /** une condition, budget total B (3 rondes de B/3), courbe d'exactitude par type tous les `chunk` mises à jour. */
    static String run(String cond, Seg05 W, World V, Seg09.Snap base, long init, long lex, int Btot, int nEval) { long t0 = System.currentTimeMillis(); Seg05.Model m = Seg09.restore(W, base, init); Seg10 z = new Seg10(W, V);
        z.freezeOp = cond.equals("K1") || cond.equals("K2") || cond.equals("K4f"); StringBuilder out = new StringBuilder(); int per = Btot / 3, chunk = Math.min(150, per);
        Set<Integer> before = z.activeSet(m); Random rb0 = new Random(5); Map<Integer, Boolean> aff = new HashMap<>(), corrB = new HashMap<>(); for (int u : before) { aff.put(u, V.affected(m.lib.seq.get(u))); corrB.put(u, z.isolatedCorrect(m, u, rb0)); }
        double[] U0 = m.U.E.v.clone(), O0 = flat(m.psO); int libBefore = m.lib.seq.size();
        double[] pre = new double[5]; for (int t = 0; t < 5; t++) pre[t] = (t < 4 && !V.on[t]) ? Double.NaN : z.accType(m, t, nEval, 7100 + t);
        Set<Integer> plasticOracle = null;
        if (cond.equals("K4") || cond.equals("K4f")) { for (int u : before) if (aff.get(u)) m.lib.abandon(u); for (int[] s : V.oracleUnits()) m.lib.add(s, "oracle"); if (cond.equals("K4f")) { plasticOracle = new HashSet<>(); for (int u = libBefore; u < m.lib.seq.size(); u++) plasticOracle.add(u); } }
        Random r = new Random(init * 7 + lex + 99); Set<Integer> created = new HashSet<>(); int tp = 0, fp = 0, fn = 0; StringBuilder rounds = new StringBuilder(), curve = new StringBuilder(); int done = 0; int[] reach = new int[5]; Arrays.fill(reach, -1);
        for (int k = 0; k < 3; k++) { String rev = "-"; Set<Integer> plastic = plasticOracle;
            if (cond.equals("K2") || cond.equals("K3")) { V.sealed = true; Set<Integer> flagged = z.detect(m, new Random(lex * 1000 + init * 10 + k), 150); V.sealed = false;
                Set<Integer> target = z.wrongUnits(m, 8800 + k); for (int u : z.activeSet(m)) { boolean t = target.contains(u), f = flagged.contains(u); if (t && f) tp++; else if (f) fp++; else if (t) fn++; }
                V.sealed = true; rev = z.revise(m, lex * 1000 + init * 10 + k, flagged, created); V.sealed = false;
                if (cond.equals("K2")) { plastic = new HashSet<>(flagged); plastic.addAll(created); for (int u = libBefore; u < m.lib.seq.size(); u++) plastic.add(u); } }
            for (int c = 0; c < per; c += chunk) { z.adapt(m, chunk, r, 3000 + done, plastic); done += chunk; curve.append("COURBE maj=").append(done);
                for (int t = 0; t < 5; t++) { if (t < 4 && !V.on[t]) continue; double a = z.accType(m, t, nEval, 7200 + t); curve.append(" ").append(TN[t]).append("=").append(f3(a)); if (reach[t] < 0 && a >= 0.90) reach[t] = done; } curve.append('\n'); }
            rounds.append(" | R").append(k + 1).append(" ").append(rev); }
        Set<Integer> wrong = z.wrongUnits(m, 9900); int nA = 0, aOk = 0, aAb = 0, aWr = 0, nU = 0, uOk = 0, uAb = 0; double dU = 0;
        for (int u : before) { boolean act = m.lib.active.get(u), ok = act && !wrong.contains(u);
            if (aff.get(u)) { nA++; if (ok) aOk++; else if (!act) aAb++; else aWr++; } else if (corrB.get(u)) { nU++; if (ok) uOk++; else if (!act) uAb++; dU += drift(m.U.E.v, U0, u * Seg05.D, (u + 1) * Seg05.D); } }
        double[] post = new double[5]; for (int t = 0; t < 5; t++) post[t] = (t < 4 && !V.on[t]) ? Double.NaN : z.accType(m, t, nEval, 7200 + t);
        out.append("COND ").append(cond).append(" init=").append(init).append(" lex=").append(lex).append(" budget=").append(Btot).append(" maj_par_ronde=").append(per).append('\n');
        out.append("EXACTITUDE_PAR_TYPE avant→après"); for (int t = 0; t < 5; t++) out.append(" ").append(TN[t]).append("=").append(f3(pre[t])).append("→").append(f3(post[t])); out.append('\n');
        out.append("MAJ_POUR_0.90"); for (int t = 0; t < 5; t++) out.append(" ").append(TN[t]).append("=").append(reach[t] < 0 ? ">" + Btot : String.valueOf(reach[t])); out.append('\n');
        out.append(curve);
        out.append("UNITES_AFFECTEES n=").append(nA).append(" correctes=").append(aOk).append(" abandonnees=").append(aAb).append(" fausses_actives=").append(aWr).append(" | NON_AFFECTEES_CORRECTES_AVANT n=").append(nU).append(" conservees_correctes=").append(uOk).append(" abandonnees=").append(uAb).append(" taux_conservation=").append(f3(uOk / (double) Math.max(1, nU))).append('\n');
        out.append("COUT_REPRESENTATION unites_actives=").append(z.activeSet(m).size()).append(" (avant ").append(before.size()).append(") derive_vecteurs_non_affectes=").append(f3(dU / Math.max(1, nU))).append(" derive_operateur=").append(f3(drift(flat(m.psO), O0, 0, O0.length))).append('\n');
        out.append("COUT_COMPOSITION applications_operateur_par_flux=").append(f3(z.compCost(m, 4242))).append('\n');
        out.append("COUT_REORGANISATION abandons=").append(z.nAb).append(" fusions=").append(z.nMg).append(" subdivisions=").append(z.nSp).append(" domaines=").append(z.nDm).append(" representations_modifiees=").append(z.nMod).append(" requetes_detection=").append(z.detQ).append(" requetes_experiences=").append(z.expQ).append('\n');
        out.append("REPARATION_STRUCTURELLE").append(repairs(m, V)).append('\n');
        if (cond.equals("K2") || cond.equals("K3")) out.append("DETECTION vp=").append(tp).append(" fp=").append(fp).append(" manques=").append(fn).append(" rappel=").append(f3(tp / (double) Math.max(1, tp + fn))).append(" precision=").append(f3(tp / (double) Math.max(1, tp + fp))).append(" |").append(rounds).append('\n');
        out.append("SECS ").append((System.currentTimeMillis() - t0) / 1000).append('\n'); return out.toString(); }
    static String repairs(Seg05.Model m, World V) { StringBuilder sb = new StringBuilder(); java.util.function.Predicate<int[]> has = s -> { Integer u = m.lib.idx.get(Arrays.toString(s)); return u != null && m.lib.active.get(u); };
        if (V.on[A]) sb.append(" a: N1=").append(has.test(V.N1.s)).append(" N2=").append(has.test(V.N2.s)).append(" cA_abandonne=").append(!has.test(V.cA));
        if (V.on[B]) sb.append(" b: B1=").append(has.test(V.B1.s)).append(" B2=").append(has.test(V.B2.s));
        if (V.on[C]) { sb.append(" c:"); for (int i = 0; i < NI; i++) sb.append(" F").append(i).append("=").append(has.test(V.F[i].s)); }
        if (V.on[Dt]) { boolean seal = V.sealed; V.sealed = false; int pairs = 0, tot = 0; for (int[] p : V.oracleUnits()) if (!V.idx.containsKey(Arrays.toString(p))) { tot++; if (has.test(p)) pairs++; } V.sealed = seal; int dom = 0; for (int j = 0; j < ND; j++) for (int ci : V.W.w.lex.variants.get(V.mD[j])) { Integer u = m.lib.idx.get(Arrays.toString(V.W.w.lex.code.get(ci))); if (u != null && m.lib.domain.get(u) != null) dom++; } sb.append(" d: paires_contexte=").append(pairs).append("/").append(tot).append(" domaines_cD_revises=").append(dom); }
        return sb.toString(); }

    /** usage : Seg10 <conds> <init> <lex> <maj_construction> <N> <budget_total> [nEval=200] */
    public static void main(String[] a) { long t0 = System.currentTimeMillis(); String[] conds = a[0].split(","); long init = Long.parseLong(a[1]), lex = Long.parseLong(a[2]); int upd = Integer.parseInt(a[3]), N = Integer.parseInt(a[4]), Btot = Integer.parseInt(a[5]); int nEval = a.length > 6 ? Integer.parseInt(a[6]) : 200;
        Seg05 W = new Seg05(lex); World V = new World(W, lex * 11 + init, new boolean[] { true, true, true, true }); System.out.println("CONSUNIT2_V2 init=" + init + " lex=" + lex + " construction=" + upd + " N=" + N + " | " + V.describe());
        Seg05.Model m = new Seg08(W).build(init, lex, upd, N); Seg09.Snap base = Seg09.snap(m); System.out.println("CONSTRUCTION secs=" + (System.currentTimeMillis() - t0) / 1000 + " unites_actives=" + new Seg10(W, V).activeSet(m).size());
        for (String c : conds) { System.out.print(run(c, W, V, base, init, lex, Btot, nEval)); System.out.flush(); } System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
