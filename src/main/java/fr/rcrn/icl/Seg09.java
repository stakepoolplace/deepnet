package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.lang.reflect.Field;
import java.util.*;

/**
 * V21 — CONS-UNIT2 (PRÉPARATION, PREPARATION_V21_CONSUNIT2.md) : changements STRUCTURELS du monde de SEG-05 / CONS-UNIT, pour lesquels l'adaptation des représentations
 * sans réorganisation ne devrait pas suffire. Seg05 / Seg06 / Seg08 ne sont pas modifiés : le monde changé (W') est un exécuteur et un générateur propres à cette classe,
 * et les mécanismes de révision de Seg06/Seg08 sont recopiés ici en version paramétrée par W'.
 *
 * Monde changé W' (inventaire de mots de code, appariement le plus long, exécution robuste) ; 5 motifs distincts tirés par graine :
 *  (a) INVALIDE  : le mot cA du motif mA n'est plus une unité : il est remplacé par N1 = cA[0:2] et N2 = cA[2:]+w (deux unités nouvelles, effets nouveaux) qui apparaissent
 *                  seules ou adjacentes ; adjacentes, la chaîne cA chevauche une vraie frontière → l'unité cA doit être ABANDONNÉE (et N1, N2 construites) ;
 *  (b) SUBDIVISER : le mot cB du motif mB se comporte comme deux unités B1 = cB[0:k], B2 = cB[k:] d'effets distincts (B1∘B2 = ancien effet), présentes seules ou adjacentes ;
 *  (c) FUSIONNER : la suite c1 c2 (mots de mC1, mC2) a un effet propre non décomposable (idiome F) ; c1 et c2 gardent leur effet ailleurs ;
 *  (d) CONTEXTE  : l'effet de mD dépend du motif précédent (ensemble S) ;
 *  (e) les autres motifs sont inchangés : leurs unités doivent être CONSERVÉES.
 * Conditions : CT (adaptation seule, opérateur compris ; référence de validité), CTU (adaptation des seules représentations d'unités, opérateur figé), C0 (réorganisation globale), C1 (locale guidée par l'erreur), C2 (C1 + rejeu revérifié),
 *  C4 (adapter d'abord, réviser seulement ce qui reste faux), CO (C1 avec la liste exacte des unités affectées : oracle), REF (bibliothèque oracle de W' : référence privilégiée de résolubilité).
 * La liste des unités affectées n'est accessible que par affected() (oracle) ; le monde « scellé » lève une exception si une condition non oracle l'interroge.
 */
public final class Seg09 {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    static final int A = 0, B = 1, C = 2, Dt = 3, NONE = 4; static final String[] TN = { "a_invalide", "b_subdiviser", "c_fusionner", "d_contexte", "aucun" };
    static final int MID_N1 = 12, MID_N2 = 13, MID_B1 = 14, MID_B2 = 15, MID_F = 16;

    // ================================================================ monde changé
    static final class Code { final int[] s; final int mid, eff; Code(int[] s, int mid, int eff) { this.s = s; this.mid = mid; this.eff = eff; } }
    static final class World { final Seg05 W; final boolean[] on; final List<Code> inv = new ArrayList<>(); final Map<String, Integer> idx = new HashMap<>(); int maxLen = 1;
        int mA = -1, mB = -1, mC1 = -1, mC2 = -1, mD = -1, eD2 = -1, kB; int[] cA, cB, c1, c2; Code N1, N2, B1, B2, F; final Set<Integer> S = new HashSet<>(); boolean sealed = false; long queries = 0, rejected = 0, accepted = 0;
        World(Seg05 W, long seed, boolean[] on) { this.W = W; this.on = on.clone(); AbsWorld.Lex lx = W.w.lex;
            for (int attempt = 0; attempt < 200; attempt++) { Random r = new Random(seed * 97 + 5 + attempt * 1000003L); if (tryBuild(r, lx)) return; }
            throw new IllegalStateException("monde changé introuvable"); }
        int[] code0(int m) { return W.w.lex.code.get(W.w.lex.variants.get(m).get(0)); }
        boolean tryBuild(Random r, AbsWorld.Lex lx) { inv.clear(); idx.clear(); S.clear(); maxLen = 1;
            List<Integer> ms = new ArrayList<>(); for (int m = 0; m < AbsWorld.NM; m++) ms.add(m); Collections.shuffle(ms, r);
            mB = -1; mA = -1; for (int m : ms) if (mB < 0 && code0(m).length >= 4) mB = m; for (int m : ms) if (mA < 0 && m != mB && code0(m).length >= 3) mA = m; if (mA < 0 || mB < 0) return false;
            List<Integer> rest = new ArrayList<>(); for (int m : ms) if (m != mA && m != mB) rest.add(m); mC1 = rest.get(0); mC2 = rest.get(1); mD = rest.get(2);
            List<Integer> others = rest.subList(3, rest.size()); for (int i = 0; i < others.size(); i++) if (i % 2 == 0) S.add(others.get(i));
            cA = code0(mA); cB = code0(mB); c1 = code0(mC1); c2 = code0(mC2); kB = cB.length / 2;
            int[] n2 = Arrays.copyOf(Arrays.copyOfRange(cA, 2, cA.length), cA.length - 1); n2[n2.length - 1] = r.nextInt(AbsWorld.NL);
            N1 = new Code(Arrays.copyOfRange(cA, 0, 2), MID_N1, 1 + r.nextInt(5)); N2 = new Code(n2, MID_N2, 1 + r.nextInt(5));
            int e1; int e2 = -1; int tries = 0; do { e1 = 1 + r.nextInt(5); for (int g = 0; g < 6; g++) if (AbsWorld.COMP[e1][g] == lx.effect[mB]) e2 = g; } while ((e2 <= 0) && tries++ < 50); if (e2 <= 0) return false;
            B1 = new Code(Arrays.copyOfRange(cB, 0, kB), MID_B1, e1); B2 = new Code(Arrays.copyOfRange(cB, kB, cB.length), MID_B2, e2);
            int comp = AbsWorld.COMP[lx.effect[mC1]][lx.effect[mC2]]; int g; do g = r.nextInt(6); while (g == comp); int[] fs = new int[c1.length + c2.length]; System.arraycopy(c1, 0, fs, 0, c1.length); System.arraycopy(c2, 0, fs, c1.length, c2.length); F = new Code(fs, MID_F, g);
            do eD2 = r.nextInt(6); while (eD2 == lx.effect[mD]);
            for (int ci = 0; ci < lx.code.size(); ci++) { int m = lx.motifOfCode.get(ci); if (m < 0) continue; if ((on[A] && m == mA) || (on[B] && m == mB)) continue; addCode(new Code(lx.code.get(ci), m, lx.effect[m])); }
            if (on[A]) { if (idx.containsKey(Arrays.toString(N2.s))) return false; addCode(N1); addCode(N2); } if (on[B]) { addCode(B1); addCode(B2); } if (on[C]) addCode(F);
            Set<String> seen = new HashSet<>(); for (Code c : inv) if (!seen.add(Arrays.toString(c.s))) return false; // chaînes distinctes (l'inventaire n'est pas sans préfixe : appariement le plus long ; flux ambigus rejetés à la génération)
            return true; }
        static boolean isPrefix(int[] a, int[] b) { if (a.length > b.length) return false; for (int i = 0; i < a.length; i++) if (a[i] != b[i]) return false; return true; }
        void addCode(Code c) { idx.put(Arrays.toString(c.s), inv.size()); inv.add(c); maxLen = Math.max(maxLen, c.s.length); }
        int effIn(Code c, int prevMid) { if (on[Dt] && c.mid == mD && S.contains(prevMid)) return eD2; return c.eff; }
        /** exécution robuste : appariement le plus long dans l'inventaire de W' ; lettre sans appariement ignorée. */
        int exec(int s, int[] L, int from, int to) { queries++; int i = from, prev = -1; while (i < to) { Code c = longest(L, i, to); if (c == null) { i++; prev = -1; continue; } s = AbsWorld.COMP[s][effIn(c, prev)]; prev = c.mid; i += c.s.length; } return s; }
        Code longest(int[] L, int i, int to) { for (int len = Math.min(maxLen, to - i); len >= 1; len--) { Integer k = idx.get(Arrays.toString(Arrays.copyOfRange(L, i, i + len))); if (k != null) return inv.get(k); } return null; }
        /** événements actifs dans un flux (types de changement réellement en jeu). */
        Set<Integer> events(int[] L) { Set<Integer> ev = new HashSet<>(); int i = 0, prev = -1; while (i < L.length) { Code c = longest(L, i, L.length); if (c == null) { i++; prev = -1; continue; }
                if (c == N1 || c == N2) ev.add(A); if (c == B1 || c == B2) ev.add(B); if (c == F) ev.add(C); if (on[Dt] && c.mid == mD && S.contains(prev)) ev.add(Dt); prev = c.mid; i += c.s.length; } return ev; }
        static final class Stream { int[] L; int intended; List<Code> seq = new ArrayList<>(); Set<Integer> ev; }
        /** flux de W' : flux de base ; force ∈ {−1 naturel, 0–3 injecte exactement ce type, 4 aucun événement}. intended = composition des codes prévus (vérité du générateur). */
        Stream stream(Random r, int kmin, int kmax, int force) { AbsWorld.Lex lx = W.w.lex;
            for (int guard = 0; guard < 10000; guard++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, kmin, kmax)); int K = e.K; int[] mo = e.motifs.clone(); int[] vc = e.variantCode.clone();
                if (force >= 0 && force < 4 && !on[force]) throw new IllegalArgumentException("type inactif");
                if (force == A || force == B) { int p = r.nextInt(K); mo[p] = force == A ? mA : mB; vc[p] = lx.variants.get(mo[p]).get(0); }
                if (force == C) { if (K < 2) continue; int p = r.nextInt(K - 1); mo[p] = mC1; mo[p + 1] = mC2; vc[p] = lx.variants.get(mC1).get(0); vc[p + 1] = lx.variants.get(mC2).get(0); }
                if (force == Dt) { if (K < 2) continue; int p = 1 + r.nextInt(K - 1); List<Integer> sl = new ArrayList<>(S); mo[p - 1] = sl.get(r.nextInt(sl.size())); mo[p] = mD; vc[p - 1] = lx.variants.get(mo[p - 1]).get(0); vc[p] = lx.variants.get(mD).get(0); }
                Stream st = new Stream(); List<Integer> letters = new ArrayList<>();
                for (int k = 0; k < K; k++) { int m = mo[k]; List<Code> parts = new ArrayList<>();
                    if (on[A] && m == mA) { int pat = r.nextInt(3); if (pat != 1) parts.add(N1); if (pat != 0) parts.add(N2); }
                    else if (on[B] && m == mB) { int pat = r.nextInt(3); if (pat != 1) parts.add(B1); if (pat != 0) parts.add(B2); }
                    else parts.add(new Code(lx.code.get(vc[k]), m, lx.effect[m]));
                    for (Code c : parts) { st.seq.add(c); for (int x : c.s) letters.add(x); } }
                st.L = letters.stream().mapToInt(x -> x).toArray(); st.ev = events(st.L);
                if (force >= 0 && force < 4 && !st.ev.equals(Collections.singleton(force))) continue; if (force == NONE && !st.ev.isEmpty()) continue;
                // composition prévue : idiome F si c1 suivi immédiatement de c2 ; contexte de mD ; sinon effets des codes
                List<String> want = new ArrayList<>(); int s = 0, prev = -1; for (int k = 0; k < st.seq.size(); k++) { Code c = st.seq.get(k); if (on[C] && Arrays.equals(c.s, c1) && k + 1 < st.seq.size() && Arrays.equals(st.seq.get(k + 1).s, c2)) { s = AbsWorld.COMP[s][F.eff]; prev = MID_F; want.add(Arrays.toString(F.s)); k++; continue; } s = AbsWorld.COMP[s][effIn(c, prev)]; prev = c.mid; want.add(Arrays.toString(c.s)); }
                // flux ambigu (le découpage le plus long de W' diffère du découpage prévu) : rejeté
                List<String> got = new ArrayList<>(); int i = 0; boolean amb = false; while (i < st.L.length) { Code c = longest(st.L, i, st.L.length); if (c == null) { amb = true; break; } got.add(Arrays.toString(c.s)); i += c.s.length; }
                if (amb || !got.equals(want)) { rejected++; continue; } accepted++;
                st.intended = s; return st; }
            throw new IllegalStateException("flux"); }
        /** flux d'entraînement de W' : moitié naturel, moitié avec un événement injecté (types actifs). */
        Stream trainStream(Random r) { List<Integer> act = new ArrayList<>(); for (int t = 0; t < 4; t++) if (on[t]) act.add(t); return stream(r, 1, 4, act.isEmpty() || r.nextBoolean() ? -1 : act.get(r.nextInt(act.size()))); }
        Seg05.Item t1(Random r) { Seg05.Item it = new Seg05.Item(); it.L = trainStream(r).L; it.x0 = r.nextInt(6); it.from = 0; it.to = it.L.length; it.target = exec(it.x0, it.L, 0, it.L.length); return it; }
        Seg05.Item t2(Seg05.Model m, Random r) { Seg05.Item it = new Seg05.Item(); it.L = trainStream(r).L; int[] sp = m.span(it.L, r); it.from = sp[0]; it.to = sp[1]; it.x0 = r.nextInt(6); it.target = exec(it.x0, it.L, it.from, it.to); it.t2 = true; return it; }
        // ---------------- oracle (évaluation et condition CO seulement)
        List<int[]> changedCodes() { List<int[]> l = new ArrayList<>(); AbsWorld.Lex lx = W.w.lex; for (int m : new int[] { mA, mB, mC1, mC2, mD }) { int t = m == mA ? A : m == mB ? B : (m == mC1 || m == mC2) ? C : Dt; if (!on[t]) continue; for (int ci : lx.variants.get(m)) l.add(lx.code.get(ci)); } return l; }
        /** unité affectée (vérité du générateur) : contient un mot de code d'un motif changé, ou en est un fragment (≥ 2 lettres). */
        boolean affected(int[] s) { if (sealed) throw new IllegalStateException("liste oracle demandée par une condition non oracle"); for (int[] c : changedCodes()) { if (contains(s, c) || (s.length >= 2 && contains(c, s))) return true; } return false; }
        static boolean contains(int[] big, int[] small) { for (int i = 0; i + small.length <= big.length; i++) { boolean ok = true; for (int j = 0; j < small.length; j++) if (big[i + j] != small[j]) { ok = false; break; } if (ok) return true; } return false; }
        /** bibliothèque oracle de W' : inventaire + paires (code de S)·(code de mD) qui portent l'effet contextuel. */
        List<int[]> oracleUnits() { List<int[]> l = new ArrayList<>(); for (Code c : inv) l.add(c.s); if (on[Dt]) { AbsWorld.Lex lx = W.w.lex; for (int sm : S) for (int ci : lx.variants.get(sm)) for (int di : lx.variants.get(mD)) { int[] a = lx.code.get(ci), b = lx.code.get(di); int[] p = new int[a.length + b.length]; System.arraycopy(a, 0, p, 0, a.length); System.arraycopy(b, 0, p, a.length, b.length); l.add(p); } } return l; }
        String describe() { return "mA=" + mA + " cA=" + Arrays.toString(cA) + " N1=" + Arrays.toString(N1.s) + "/e" + N1.eff + " N2=" + Arrays.toString(N2.s) + "/e" + N2.eff + " | mB=" + mB + " cB=" + Arrays.toString(cB) + " B1=" + Arrays.toString(B1.s) + "/e" + B1.eff + " B2=" + Arrays.toString(B2.s) + "/e" + B2.eff
            + " | mC1=" + mC1 + " mC2=" + mC2 + " F=" + Arrays.toString(F.s) + "/e" + F.eff + " | mD=" + mD + " S=" + S + " eD=" + W.w.lex.effect[mD] + " eD'=" + eD2 + " | types=" + Arrays.toString(on); } }

    // ================================================================ instantané complet du modèle (paramètres, moments d'Adam, bibliothèque)
    static final class Snap { List<double[]> v = new ArrayList<>(), m1 = new ArrayList<>(), m2 = new ArrayList<>(); int stepU, stepO; List<int[]> seq = new ArrayList<>(); List<Boolean> act = new ArrayList<>(); List<Set<Integer>> dom = new ArrayList<>(); List<String> orig = new ArrayList<>(); }
    static Object get(Object o, String f) { try { Field x = o.getClass().getDeclaredField(f); x.setAccessible(true); return x.get(o); } catch (Exception e) { throw new RuntimeException(e); } }
    static void setInt(Object o, String f, int v) { try { Field x = o.getClass().getDeclaredField(f); x.setAccessible(true); x.setInt(o, v); } catch (Exception e) { throw new RuntimeException(e); } }
    static Snap snap(Seg05.Model m) { Snap s = new Snap(); for (ParamStore ps : new ParamStore[] { m.psU, m.psO }) for (Param p : ps.all()) { s.v.add(p.v.clone()); s.m1.add(((double[]) get(p, "m1")).clone()); s.m2.add(((double[]) get(p, "m2")).clone()); }
        s.stepU = (int) get(m.psU, "step"); s.stepO = (int) get(m.psO, "step"); for (int u = 0; u < m.lib.seq.size(); u++) { s.seq.add(m.lib.seq.get(u)); s.act.add(m.lib.active.get(u)); Set<Integer> d = m.lib.domain.get(u); s.dom.add(d == null ? null : new HashSet<>(d)); s.orig.add(m.lib.origin.get(u)); } return s; }
    static Seg05.Model restore(Seg05 W, Snap s, long init) { Seg05.Model m = new Seg05.Model(W, "S2", init); int k = 0; for (ParamStore ps : new ParamStore[] { m.psU, m.psO }) for (Param p : ps.all()) { System.arraycopy(s.v.get(k), 0, p.v, 0, p.v.length); System.arraycopy(s.m1.get(k), 0, (double[]) get(p, "m1"), 0, p.v.length); System.arraycopy(s.m2.get(k), 0, (double[]) get(p, "m2"), 0, p.v.length); k++; }
        setInt(m.psU, "step", s.stepU); setInt(m.psO, "step", s.stepO); for (int u = 0; u < s.seq.size(); u++) { int id = m.lib.add(s.seq.get(u), s.orig.get(u)); if (id != u) throw new IllegalStateException("ordre de bibliothèque"); m.lib.active.set(u, s.act.get(u)); m.lib.revise(u, s.dom.get(u)); } return m; }

    // ================================================================ mécanismes (recopiés de Seg06/Seg08, paramétrés par W')
    final Seg05 W; final World V; long detQ = 0, expQ = 0, repQ = 0; boolean freezeOp = false; // CTU : seules les représentations d'unités s'adaptent (opérateur, x0 et tête figés)
    Seg09(Seg05 W, World V) { this.W = W; this.V = V; }
    Set<Integer> activeSet(Seg05.Model m) { Set<Integer> s = new HashSet<>(); for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x)) s.add(x); return s; }
    boolean isolatedCorrect(Seg05.Model m, int u, Random rb) { int[] s = m.lib.seq.get(u); for (int x0 = 0; x0 < 6; x0++) if (m.predict(x0, s, 0, s.length, rb) != V.exec(x0, s, 0, s.length)) return false; return true; }
    void adapt(Seg05.Model m, int upd, Random r, int stepOffset, List<Seg05.Item> replay, Set<Integer> plastic) { for (int st = 0; st < upd; st++) { m.psU.zeroGrad(); m.psO.zeroGrad(); int n = 0;
            for (int b = 0; b < 32; b++) { Seg05.Item it = V.t1(r); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            for (int b = 0; b < 16; b++) { Seg05.Item it = V.t2(m, r); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            if (replay != null && !replay.isEmpty()) for (int b = 0; b < 16; b++) { Seg05.Item it = replay.get(r.nextInt(replay.size())); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            double lr = 1e-3 * Math.min(1.0, (stepOffset + st + 1) / 100.0); double[] saved = plastic == null ? null : m.U.E.v.clone(); Seg05.step(m.psU, n, lr); if (!freezeOp) Seg05.step(m.psO, n, lr);
            if (saved != null) for (int u = 0; u < m.lib.seq.size(); u++) if (!plastic.contains(u)) System.arraycopy(saved, u * Seg05.D, m.U.E.v, u * Seg05.D, Seg05.D); } }
    /** détection SANS oracle : (i) unités dont la prédiction isolée après le préfixe diffère de la conséquence observée ; (ii) lacunes (suites de lettres en repli) mal prédites →
     *  unités dont la lacune est un préfixe ou un suffixe (candidates à subdivision). Expériences comptées. */
    Set<Integer> detect(Seg05.Model m, Random r, int nStreams) { Map<Integer, int[]> c = new HashMap<>(); Map<String, int[]> lac = new HashMap<>(); Map<String, int[]> lacSeq = new HashMap<>(); Random rb = new Random(r.nextLong());
        for (int i = 0; i < nStreams; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { int st = k == 0 ? 0 : ends.get(k - 1); int en = ends.get(k);
                if (m.lib.isLetter(u[k])) { int k2 = k; while (k2 + 1 < u.length && m.lib.isLetter(u[k2 + 1])) k2++; en = ends.get(k2); if (en - st >= 2) { int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); detQ += 2; int pred = m.predict(pre, L, st, en, rb); int[] key = Arrays.copyOfRange(L, st, en); String ks = Arrays.toString(key); lacSeq.put(ks, key); int[] cc = lac.computeIfAbsent(ks, z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } k = k2; continue; }
                int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); detQ += 2; int pred = m.predict(pre, L, st, en, rb); int[] cc = c.computeIfAbsent(u[k], z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } }
        Set<Integer> f = new HashSet<>(); for (Map.Entry<Integer, int[]> e : c.entrySet()) if (e.getValue()[0] >= 3 && e.getValue()[1] >= Math.max(1, (int) Math.ceil(0.25 * e.getValue()[0]))) f.add(e.getKey());
        for (Map.Entry<String, int[]> e : lac.entrySet()) { int[] v = e.getValue(); if (v[0] < 3 || v[1] < Math.max(1, (int) Math.ceil(0.25 * v[0]))) continue; int[] ls = lacSeq.get(e.getKey());
            for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; int[] s = m.lib.seq.get(x); if (s.length <= ls.length) continue;
                if (commonEdge(s, ls) >= 2) f.add(x); } }
        return f; }
    static int commonEdge(int[] s, int[] l) { int p = 0; while (p < s.length && p < l.length && s[p] == l[p]) p++; int q = 0; while (q < s.length && q < l.length && s[s.length - 1 - q] == l[l.length - 1 - q]) q++; return Math.max(p, q); }
    /** cohérence (vérité d'exécution de W') : conséquence en contexte vs application isolée après le préfixe ; par unité [occurrences, incohérentes] et par unité précédente. */
    Map<Integer, int[]> consistency(Seg05.Model m, Random r, int n, Map<Integer, Map<Integer, int[]>> byPrev) { Map<Integer, int[]> res = new HashMap<>(); for (int i = 0; i < n; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { if (m.lib.isLetter(u[k])) continue; int st = k == 0 ? 0 : ends.get(k - 1), en = ends.get(k); int pre = V.exec(x0, L, 0, st); int[] s = m.lib.seq.get(u[k]); boolean ok = V.exec(pre, s, 0, s.length) == V.exec(x0, L, 0, en); expQ += 2;
                int[] c = res.computeIfAbsent(u[k], z -> new int[2]); c[0]++; if (!ok) c[1]++; if (byPrev != null) { int prev = k == 0 ? -1 : u[k - 1]; int[] cp = byPrev.computeIfAbsent(u[k], z -> new HashMap<>()).computeIfAbsent(prev, z -> new int[2]); cp[0]++; if (!ok) cp[1]++; } } } return res; }
    List<Seg05.Item> valSet(Seg05.Model m, long seed, int n) { Random r = new Random(seed); List<Seg05.Item> v = new ArrayList<>(); for (int i = 0; i < n; i++) v.add(V.t1(r)); for (int i = 0; i < n; i++) v.add(V.t2(m, r)); return v; }
    /** révision : restrict = null → GLOBALE (toutes les unités) ; sinon LOCALE (unités signalées + unités créées par la révision). Mêmes opérations dans les deux cas :
     *  abandon (utilité ≤ 0), fusion (paires adjacentes fréquentes impliquant une unité concernée), subdivision et révision du domaine (incohérence en contexte), modification de la représentation. */
    String revise(Seg05.Model m, long seed, Set<Integer> restrict, Set<Integer> created) { Random r = new Random(seed); int ab = 0, mg = 0, sp = 0, dm = 0, mod = 0;
        List<Seg05.Item> val = valSet(m, seed * 7 + 1, 80); double[][] u = W.utilities(m, val);
        for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x) || (restrict != null && !restrict.contains(x))) continue; if (u[0][x] + u[1][x] <= 0) { m.lib.abandon(x); ab++; } }
        Map<String, int[]> pc = new HashMap<>(); for (int i = 0; i < 300; i++) { int[] L = V.trainStream(r).L; int[] us = m.lib.parse(L, 0, L.length, null, -1); for (int k = 0; k + 1 < us.length; k++) { String key = us[k] + "," + us[k + 1]; int[] c = pc.computeIfAbsent(key, z -> new int[3]); c[0]++; c[1] = us[k]; c[2] = us[k + 1]; } }
        List<int[]> ps = new ArrayList<>(pc.values()); ps.sort((p, q) -> q[0] - p[0]);
        for (int[] p : ps) { if (mg >= 8 || p[0] < 5) break; if (restrict != null && !(restrict.contains(p[1]) || restrict.contains(p[2]) || created.contains(p[1]) || created.contains(p[2]))) continue; int len = m.lib.seq.get(p[1]).length + m.lib.seq.get(p[2]).length; if (len > 8) continue; int[] s = new int[len]; System.arraycopy(m.lib.seq.get(p[1]), 0, s, 0, m.lib.seq.get(p[1]).length); System.arraycopy(m.lib.seq.get(p[2]), 0, s, m.lib.seq.get(p[1]).length, m.lib.seq.get(p[2]).length); if (m.lib.idx.containsKey(Arrays.toString(s))) continue; created.add(m.lib.merge(p[1], p[2])); mg++; }
        Map<Integer, Map<Integer, int[]>> byPrev = new HashMap<>(); Map<Integer, int[]> cons = consistency(m, r, 200, byPrev);
        for (Map.Entry<Integer, int[]> en : cons.entrySet()) { int x = en.getKey(); int[] c = en.getValue(); if (restrict != null && !restrict.contains(x)) continue; if (c[0] < 4 || c[1] < Math.max(1, c[0] / 4)) continue; sp++; int[] s = m.lib.seq.get(x);
            for (int k = 1; k < s.length; k++) for (int[] h : new int[][] { Arrays.copyOfRange(s, 0, k), Arrays.copyOfRange(s, k, s.length) }) { if (h.length < 2) continue; Integer e = m.lib.idx.get(Arrays.toString(h)); if (e == null) created.add(m.lib.add(h, "subdivision")); else m.lib.keep(e); }
            Set<Integer> good = new HashSet<>(); for (Map.Entry<Integer, int[]> pe : byPrev.get(x).entrySet()) if (pe.getValue()[1] == 0) good.add(pe.getKey()); if (!good.isEmpty() && good.size() < byPrev.get(x).size()) { m.lib.revise(x, good); dm++; } }
        Random rb = new Random(seed + 3); for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x) || (restrict != null && !restrict.contains(x))) continue; if (!isolatedCorrect(m, x, rb)) { Random ri = new Random(seed * 31 + x); for (int k = 0; k < Seg05.D; k++) m.U.E.v[x * Seg05.D + k] = ri.nextGaussian() * 0.1; mod++; } }
        return "abandons=" + ab + " fusions=" + mg + " subdivisions=" + sp + " domaines=" + dm + " representations_modifiees=" + mod + " requetes_validation=" + val.size(); }
    List<Seg05.Item> verified(List<Seg05.Item> buf) { List<Seg05.Item> v = new ArrayList<>(); for (Seg05.Item it : buf) { repQ++; if (V.exec(it.x0, it.L, it.from, it.to) == it.target) v.add(it); } return v; }

    // ================================================================ évaluations (vérité de W')
    double accType(Seg05.Model m, int t, int N, long seed) { Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0; for (int i = 0; i < N; i++) { World.Stream s = V.stream(r, 2, 4, t); int x0 = r.nextInt(6); if (m.predict(x0, s.L, 0, s.L.length, rb) == V.exec(x0, s.L, 0, s.L.length)) ok++; } return (double) ok / N; }
    /** unité correcte dans W' : cohérente en contexte sur ses occurrences (vérité) et prédiction isolée correcte. */
    Set<Integer> wrongUnits(Seg05.Model m, long seed) { long q0 = expQ; Map<Integer, int[]> cons = consistency(m, new Random(seed), 300, null); expQ = q0; /* évaluation : non comptée */ Set<Integer> w = new HashSet<>(); Random rb = new Random(seed + 9);
        for (int x : activeSet(m)) { int[] c = cons.get(x); if ((c != null && c[1] > 0) || !isolatedCorrect(m, x, rb)) w.add(x); } return w; }

    // ================================================================ exécution d'une condition
    static String run(String cond, Seg05 W, World V, Snap base, long init, long lex, int perRound, boolean quiet) { long t0 = System.currentTimeMillis(); Seg05.Model m = restore(W, base, init); Seg08 s8 = new Seg08(W); Seg09 z = new Seg09(W, V); z.freezeOp = cond.equals("CTU"); StringBuilder out = new StringBuilder();
        Set<Integer> before = z.activeSet(m); Random rb0 = new Random(5); Map<Integer, Boolean> aff = new HashMap<>(), corrB = new HashMap<>(); for (int u : before) { aff.put(u, V.affected(m.lib.seq.get(u))); corrB.put(u, s8.isolatedCorrect(m, u, rb0)); }
        List<Seg05.Item> replay = null; if (cond.equals("C2")) replay = z.verified(s8.buffer(m, lex * 3 + init, 1000, 40));
        double[] pre = new double[5]; for (int t = 0; t < 5; t++) pre[t] = (t < 4 && !V.on[t]) ? Double.NaN : z.accType(m, t, 150, 7100 + t);
        if (cond.equals("REF")) { for (int u : before) if (aff.get(u)) m.lib.abandon(u); for (int[] s : V.oracleUnits()) m.lib.add(s, "oracle"); }
        Random r = new Random(init * 7 + lex + 99); Set<Integer> created = new HashSet<>(); int tp = 0, fp = 0, fn = 0; StringBuilder rounds = new StringBuilder();
        for (int k = 0; k < 3; k++) { String rev = "-"; Set<Integer> plastic = null;
            boolean local = cond.equals("C1") || cond.equals("C2") || cond.equals("CO") || (cond.equals("C4") && k > 0);
            if (local) { Set<Integer> flagged; if (cond.equals("CO")) { flagged = new HashSet<>(); for (int u : z.activeSet(m)) if (V.affected(m.lib.seq.get(u))) flagged.add(u); } else { V.sealed = true; flagged = z.detect(m, new Random(lex * 1000 + init * 10 + k), 150); V.sealed = false; }
                Set<Integer> target = z.wrongUnits(m, 8800 + k); for (int u : z.activeSet(m)) { boolean t = target.contains(u), f = flagged.contains(u); if (t && f) tp++; else if (f) fp++; else if (t) fn++; }
                if (!cond.equals("CO")) V.sealed = true; rev = z.revise(m, lex * 1000 + init * 10 + k, flagged, created); V.sealed = false; plastic = new HashSet<>(flagged); plastic.addAll(created); for (int u = 0; u < m.lib.seq.size(); u++) if (!before.contains(u)) plastic.add(u); }
            if (cond.equals("C0")) { V.sealed = true; rev = z.revise(m, lex * 1000 + init * 10 + k, null, created); V.sealed = false; }
            z.adapt(m, perRound, r, 3000 + k * perRound, replay, plastic); rounds.append(" | R").append(k + 1).append(" ").append(rev); }
        Random rb = new Random(5); Set<Integer> wrong = z.wrongUnits(m, 9900); int nA = 0, aOk = 0, aAb = 0, aWr = 0, nU = 0, uOk = 0, uAb = 0;
        for (int u : before) { boolean act = m.lib.active.get(u), ok = act && !wrong.contains(u);
            if (aff.get(u)) { nA++; if (ok) aOk++; else if (!act) aAb++; else aWr++; } else if (corrB.get(u)) { nU++; if (ok) uOk++; else if (!act) uAb++; } }
        double[] post = new double[5]; for (int t = 0; t < 5; t++) post[t] = (t < 4 && !V.on[t]) ? Double.NaN : z.accType(m, t, 200, 7200 + t);
        out.append("COND ").append(cond).append(" init=").append(init).append(" lex=").append(lex).append(" maj_par_ronde=").append(perRound).append('\n');
        out.append("EXACTITUDE_PAR_TYPE avant→après"); for (int t = 0; t < 5; t++) out.append(" ").append(TN[t]).append("=").append(f3(pre[t])).append("→").append(f3(post[t])); out.append('\n');
        out.append("UNITES_AFFECTEES n=").append(nA).append(" correctes=").append(aOk).append(" abandonnees=").append(aAb).append(" fausses_actives=").append(aWr).append(" | UNITES_NON_AFFECTEES_CORRECTES_AVANT n=").append(nU).append(" conservees_correctes=").append(uOk).append(" abandonnees=").append(uAb).append(" taux_conservation=").append(f3(uOk / (double) Math.max(1, nU))).append('\n');
        out.append("REPARATION_STRUCTURELLE").append(repairs(m, V)).append('\n');
        out.append("DETECTION (cibles = unites fausses au moment de la detection) vp=").append(tp).append(" fp=").append(fp).append(" manques=").append(fn).append(" rappel=").append(f3(tp / (double) Math.max(1, tp + fn))).append(" precision=").append(f3(tp / (double) Math.max(1, tp + fp))).append('\n');
        if (!quiet) out.append("RONDES").append(rounds).append('\n');
        out.append("COUTS requetes_detection=").append(z.detQ).append(" requetes_experiences_revision=").append(z.expQ).append(" requetes_rejeu=").append(z.repQ).append(" secs=").append((System.currentTimeMillis() - t0) / 1000).append('\n'); return out.toString(); }
    static String repairs(Seg05.Model m, World V) { StringBuilder sb = new StringBuilder(); java.util.function.Predicate<int[]> has = s -> { Integer u = m.lib.idx.get(Arrays.toString(s)); return u != null && m.lib.active.get(u); };
        if (V.on[A]) sb.append(" a: N1=").append(has.test(V.N1.s)).append(" N2=").append(has.test(V.N2.s)).append(" cA_abandonne=").append(!has.test(V.cA));
        if (V.on[B]) sb.append(" b: B1=").append(has.test(V.B1.s)).append(" B2=").append(has.test(V.B2.s));
        if (V.on[C]) sb.append(" c: F=").append(has.test(V.F.s));
        if (V.on[Dt]) { int pairs = 0; for (int[] p : V.oracleUnits()) if (p.length > V.maxLen || !V.idx.containsKey(Arrays.toString(p))) if (has.test(p)) pairs++; boolean dom = false; for (int ci : V.W.w.lex.variants.get(V.mD)) { Integer u = m.lib.idx.get(Arrays.toString(V.W.w.lex.code.get(ci))); if (u != null && m.lib.domain.get(u) != null) dom = true; } sb.append(" d: paires_S_cD=").append(pairs).append(" domaine_cD_revise=").append(dom); }
        return sb.toString(); }

    /** usage : Seg09 <conds séparées par des virgules> <init> <lex> <maj_construction> <N> <maj_par_ronde> [types abcd, défaut 1111] */
    public static void main(String[] a) { long t0 = System.currentTimeMillis(); String[] conds = a[0].split(","); long init = Long.parseLong(a[1]), lex = Long.parseLong(a[2]); int upd = Integer.parseInt(a[3]), N = Integer.parseInt(a[4]), per = Integer.parseInt(a[5]);
        boolean[] on = { true, true, true, true }; if (a.length > 6) for (int t = 0; t < 4; t++) on[t] = a[6].charAt(t) == '1';
        Seg05 W = new Seg05(lex); World V = new World(W, lex * 11 + init, on); System.out.println("CONSUNIT2 init=" + init + " lex=" + lex + " construction=" + upd + " N=" + N + " | " + V.describe());
        Seg05.Model m = new Seg08(W).build(init, lex, upd, N); Snap base = snap(m); System.out.println("CONSTRUCTION secs=" + (System.currentTimeMillis() - t0) / 1000 + " unites_actives=" + new Seg09(W, V).activeSet(m).size());
        for (String c : conds) System.out.print(run(c, W, V, base, init, lex, per, false)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
