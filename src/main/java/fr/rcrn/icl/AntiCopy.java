package fr.rcrn.icl;

import fr.rcrn.evaluation.baseline.SequenceTransformer;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 ICL-01a′ : instruments anti-copie. Paires de mondes sur les MÊMES formes et la MÊME disposition de requête, avec un contexte dont les ACTIONS sont identiques (deux tentatives candidates, ordre commun)
 * mais dont les CONSÉQUENCES diffèrent car le mécanisme diffère : le plan optimal de la requête diffère. Types de mécanisme : TOUCH(a), CARRY(c,t), SEQ(x,y), GRIP(g) (GRIP tenu à part de l'entraînement).
 * Catégories : A copie suffisante ; C copie en échec, conséquences nécessaires ; Cp invariance (mêmes conséquences, actions différentes) ; E observations insuffisantes (mêmes contexte, mécanismes différents, ambigu).
 * Non implémentées dans cette étape (justification dans le rapport) : B (adaptation spatiale : sans objet au niveau macro), D (combinaison de plusieurs expériences : contextes plus longs que maxLen entraîné), F (composition à partir de démonstrations partielles : exploratoire).
 * Références non neuronales et inférence exhaustive (oracle sur l'espace d'hypothèses du générateur) sur les mêmes observations.
 */
public final class AntiCopy {
    static final int T_TOUCH = 0, T_CARRY = 1, T_SEQ = 2, T_GRIP = 3;
    static int ns(int t) { return t == T_TOUCH || t == T_GRIP ? 1 : 2; }
    static int[] plan(int t, int[] sh) { switch (t) { case T_TOUCH: return new int[] { sh[0] }; case T_CARRY: return new int[] { sh[0], -1, sh[1], -1 }; case T_SEQ: return new int[] { sh[0], sh[1] }; default: return new int[] { sh[0], -1 }; } }

    static MacroWorld worldFor(int t, int[] sh, int[] S, Random r) {
        Set<Integer> roles = new HashSet<>(); for (int x : sh) roles.add(x);
        List<Integer> rest = new ArrayList<>(); for (int s : S) if (!roles.contains(s)) rest.add(s); Collections.shuffle(rest, r);
        int nd = Math.min(1 + r.nextInt(2), Math.max(0, rest.size() - 1)); List<Integer> decoy = new ArrayList<>(rest.subList(0, nd));
        Map<Integer, Integer> tm = new HashMap<>(); List<Integer> car = new ArrayList<>(); int trig = -1; int fam;
        switch (t) {
            case T_TOUCH: fam = MacroWorld.F2; tm.put(sh[0], MacroWorld.TOUCH); break;
            case T_CARRY: fam = MacroWorld.F1; car.add(sh[0]); tm.put(sh[1], MacroWorld.CARRY); break;
            case T_SEQ: fam = MacroWorld.F3; trig = sh[0]; tm.put(sh[1], MacroWorld.SEQ); break;
            default: fam = MacroWorld.F4; tm.put(sh[0], MacroWorld.GRIPLIGHT);
        }
        return MacroWorld.custom(fam, S, car, tm, trig, decoy, 1);
    }
    static int[] layoutWith(int[] S, Set<Integer> must, Random r) {
        List<Integer> drop = new ArrayList<>(); for (int s : S) if (!must.contains(s)) drop.add(s);
        List<Integer> l = new ArrayList<>(); int d = drop.isEmpty() ? -1 : drop.get(r.nextInt(drop.size())); for (int s : S) if (s != d) l.add(s); Collections.shuffle(l, r); return IclData.arr(l);
    }
    public static final class Case {
        public MacroWorld truth; public List<IclData.Ep> ctx = new ArrayList<>(); public int[] qlay; public String cat; public int pair, member, tA, tB; public boolean heldOut; public Case partner; public int[] truthPlan;
    }
    static IclData.Ep attempt(MacroWorld w, int[] layout, int[] plan) { w.setLayout(layout); return IclData.run(w, plan); }

    /** Paire de catégorie C : deux mondes, mêmes formes, même disposition de requête, mêmes tentatives (mêmes actions, même ordre), conséquences différentes. */
    public static Case[] pairC(int tA, int tB, Random r, int pairId) {
        List<Integer> pool = new ArrayList<>(); for (int i = 0; i < MacroWorld.POOL; i++) pool.add(i); Collections.shuffle(pool, r); int[] S = new int[MacroWorld.NSH]; for (int i = 0; i < S.length; i++) S[i] = pool.get(i);
        int idx = 0; int[] shA = new int[ns(tA)], shB = new int[ns(tB)]; for (int i = 0; i < shA.length; i++) shA[i] = S[idx++]; for (int i = 0; i < shB.length; i++) shB[i] = S[idx++];
        Set<Integer> must = new HashSet<>(); for (int x : shA) must.add(x); for (int x : shB) must.add(x);
        boolean aFirst = r.nextBoolean(); int[] l1 = layoutWith(S, must, r), l2 = layoutWith(S, must, r), lq = layoutWith(S, must, r);
        Case[] out = new Case[2];
        for (int m = 0; m < 2; m++) {
            MacroWorld w = null; IclData.Ep e1 = null, e2 = null; int tr = 0;
            while (true) {
                w = m == 0 ? worldFor(tA, shA, S, r) : worldFor(tB, shB, S, r); int[] pa = plan(tA, shA), pb = plan(tB, shB);
                IclData.Ep ea = attempt(w.cloneState(), l1, pa), eb = attempt(w.cloneState(), l2, pb);
                boolean okA = attempt(w.cloneState(), l1, pa).ok, okB = attempt(w.cloneState(), l1, pb).ok;
                if (m == 0 ? (okA && !okB) : (!okA && okB)) { break; }
                if (++tr > 50) throw new IllegalStateException("monde non constructible");
            }
            Case c = new Case(); c.truth = w; c.qlay = lq; c.cat = "C"; c.pair = pairId; c.member = m; c.tA = tA; c.tB = tB; c.heldOut = tA == T_GRIP || tB == T_GRIP;
            int[] first = aFirst ? plan(tA, shA) : plan(tB, shB), second = aFirst ? plan(tB, shB) : plan(tA, shA);
            c.ctx.add(attempt(w.cloneState(), l1, first)); c.ctx.add(attempt(w.cloneState(), l2, second)); w.setLayout(lq); c.truthPlan = w.optimal(r); out[m] = c;
        }
        out[0].partner = out[1]; out[1].partner = out[0]; return out;
    }
    /** Catégorie E : mêmes tentatives (échouent dans les deux mondes), mécanismes réels différents non testés : ambigu. */
    public static Case[] pairE(Random r, int pairId) {
        int[] types = { T_TOUCH, T_CARRY, T_SEQ }; List<Integer> ty = new ArrayList<>(); for (int t : types) ty.add(t); Collections.shuffle(ty, r); int tA = ty.get(0), tB = ty.get(1), tC = ty.get(2);
        List<Integer> pool = new ArrayList<>(); for (int i = 0; i < MacroWorld.POOL; i++) pool.add(i); Collections.shuffle(pool, r); int[] S = new int[MacroWorld.NSH]; for (int i = 0; i < S.length; i++) S[i] = pool.get(i);
        int idx = 0; int[] shA = new int[ns(tA)], shB = new int[ns(tB)]; for (int i = 0; i < shA.length; i++) shA[i] = S[idx++]; for (int i = 0; i < shB.length; i++) shB[i] = S[idx++];
        List<Integer> R = new ArrayList<>(); for (int i = idx; i < S.length; i++) R.add(S[i]); int[] tcs = { tC, T_GRIP }; Case[] out = new Case[2]; IclData.Ep e1 = null, e2 = null; int[] lq = null;
        Set<Integer> mustAll = new HashSet<>(); for (int x : shA) mustAll.add(x); for (int x : shB) mustAll.add(x);
        int[][] shC = new int[2][]; for (int m = 0; m < 2; m++) { shC[m] = new int[ns(tcs[m])]; for (int i = 0; i < shC[m].length; i++) shC[m][i] = R.get(i % R.size()); for (int x : shC[m]) mustAll.add(x); }
        int[] l1 = layoutWith(S, mustAll, r), l2 = layoutWith(S, mustAll, r); lq = layoutWith(S, mustAll, r);
        for (int m = 0; m < 2; m++) {
            MacroWorld w; int tr = 0;
            while (true) { w = worldFor(tcs[m], shC[m], S, r); boolean okA = attempt(w.cloneState(), l1, plan(tA, shA)).ok, okB = attempt(w.cloneState(), l1, plan(tB, shB)).ok; if (!okA && !okB) break; if (++tr > 50) throw new IllegalStateException("E non constructible"); }
            Case c = new Case(); c.truth = w; c.qlay = lq; c.cat = "E"; c.pair = pairId; c.member = m; c.tA = tA; c.tB = tB; c.heldOut = tcs[m] == T_GRIP;
            c.ctx.add(attempt(w.cloneState(), l1, plan(tA, shA))); c.ctx.add(attempt(w.cloneState(), l2, plan(tB, shB))); w.setLayout(lq); c.truthPlan = w.optimal(r); out[m] = c;
        }
        // contextes identiques par construction ? (mêmes actions ; conséquences d'échec identiques si les mondes ne diffèrent pas sur ces tentatives)
        out[0].partner = out[1]; out[1].partner = out[0]; return out;
    }
    /** Catégorie Cp : même monde, mêmes conséquences, actions de contexte différentes (ordre inversé, tentative supplémentaire aléatoire) ; la décision devrait être conservée. */
    public static Case[] pairCp(Random r, int pairId) {
        int[] ts = { T_TOUCH, T_CARRY, T_SEQ, T_GRIP }; int tA = ts[r.nextInt(4)], tB; do { tB = ts[r.nextInt(4)]; } while (tB == tA);
        Case[] p = pairC(tA, tB, r, pairId); Case base = p[r.nextInt(2)]; Case v1 = new Case(), v2 = new Case();
        for (Case c : new Case[] { v1, v2 }) { c.truth = base.truth; c.qlay = base.qlay; c.cat = "Cp"; c.pair = pairId; c.tA = tA; c.tB = tB; c.heldOut = base.heldOut; c.truthPlan = base.truthPlan; }
        v1.member = 0; v2.member = 1; v1.ctx.addAll(base.ctx); List<IclData.Ep> rev = new ArrayList<>(base.ctx); Collections.reverse(rev); v2.ctx.addAll(rev);
        MacroWorld w = base.truth.cloneState(); int[] ll = base.ctx.get(0).layout; w.setLayout(ll); v2.ctx.add(IclData.run(w, IclData.randomPlan(w, r)));       // tentative aléatoire en plus (conséquences vraies)
        v1.partner = v2; v2.partner = v1; return new Case[] { v1, v2 };
    }
    /** Catégorie A : une démonstration experte de succès ; la copie suffit. */
    public static Case caseA(Random r, int id) {
        MacroWorld w = MacroWorld.sample(r.nextInt(3), r); Case c = new Case(); c.truth = w; c.cat = "A"; c.pair = id; c.ctx = IclData.demos(w, 1, r); w.newLayout(r); c.qlay = w.layout.clone(); c.truthPlan = w.optimal(r); return c;
    }

    // ================= inférence exhaustive (ORACLE : connaît l'espace d'hypothèses du générateur) =================
    static List<MacroWorld> enumerate(int[] Sin) {
        int[] S = new int[MacroWorld.NSH]; for (int i = 0; i < S.length; i++) S[i] = i < Sin.length ? Sin[i] : MacroWorld.POOL - 1 - i; List<MacroWorld> out = new ArrayList<>(); int n = S.length;
        for (int fam = 0; fam < 4; fam++) for (int cm = 0; cm < (1 << n); cm++) {
            int nc = Integer.bitCount(cm); if (fam == 0 ? (nc < 1 || nc > 2) : nc != 0) continue;
            for (int tm = 0; tm < (1 << n); tm++) { if ((tm & cm) != 0) continue; int nt = Integer.bitCount(tm); if (nt < 1 || nt > 2) continue;
                for (int tg = -1; tg < (fam == 2 ? n : 0); tg++) { if (fam == 2 && tg < 0) continue; if (tg >= 0 && (((1 << tg) & (cm | tm)) != 0)) continue; int tgm = tg >= 0 ? 1 << tg : 0;
                    for (int dm = 0; dm < (1 << n); dm++) { if ((dm & (cm | tm | tgm)) != 0) continue; int nd = Integer.bitCount(dm); int roles = nc + nt + (tg >= 0 ? 1 : 0) + nd; if (roles > n - 1 || (nd == 0 && nc + nt + (tg >= 0 ? 1 : 0) < n - 1) || nd > 2) continue;
                        List<Integer> car = new ArrayList<>(), tgt = new ArrayList<>(), dec = new ArrayList<>(); for (int i = 0; i < n; i++) { if ((cm >> i & 1) == 1) car.add(S[i]); if ((tm >> i & 1) == 1) tgt.add(S[i]); if ((dm >> i & 1) == 1) dec.add(S[i]); }
                        Map<Integer, Integer> mech = new HashMap<>(); int m = fam == 0 ? MacroWorld.CARRY : fam == 1 ? MacroWorld.TOUCH : fam == 2 ? MacroWorld.SEQ : MacroWorld.GRIPLIGHT; for (int t : tgt) mech.put(t, m);
                        out.add(MacroWorld.custom(fam, S, car, mech, tg >= 0 ? S[tg] : -1, dec, 1)); } } }
        }
        return out;
    }
    static boolean consistent(MacroWorld w, List<IclData.Ep> ctx) {
        for (IclData.Ep e : ctx) { MacroWorld c = w.cloneState(); c.setLayout(e.layout); for (int i = 0; i < e.acts.size(); i++) { int[] ev = c.step(e.acts.get(i)[0]); if (!Arrays.equals(ev, e.evs.get(i))) return false; if (c.done() && i < e.acts.size() - 1) return false; } if (c.done() != e.ok) return false; }
        return true;
    }
    static void gen(int[] pre, int maxLen, int[] acts, List<int[]> out) { if (pre.length > 0) out.add(pre); if (pre.length >= maxLen) return; for (int a : acts) { int[] n = Arrays.copyOf(pre, pre.length + 1); n[pre.length] = a; gen(n, maxLen, acts, out); } }
    static boolean succeeds(MacroWorld base, int[] lay, int[] plan) { MacroWorld w = base.cloneState(); w.setLayout(lay); for (int a : plan) { if (w.done()) break; w.step(a); } return w.done(); }
    /** Retourne {plan optimal sous le postérieur uniforme, nombre d'hypothèses cohérentes, nombre de plans optimaux distincts parmi les mondes cohérents}. */
    static Object[] exhaustive(Case c, List<MacroWorld> hyp) {
        List<MacroWorld> cons = new ArrayList<>(); for (MacroWorld w : hyp) if (consistent(w, c.ctx)) cons.add(w);
        List<int[]> plans = new ArrayList<>(); int[] acts = new int[c.qlay.length + 1]; acts[0] = -1; System.arraycopy(c.qlay, 0, acts, 1, c.qlay.length); gen(new int[0], 4, acts, plans);
        int best = -1; int bs = -1; for (int k = 0; k < plans.size(); k++) { int s = 0; for (MacroWorld w : cons) if (succeeds(w, c.qlay, plans.get(k))) s++; if (s > bs || (s == bs && plans.get(k).length < plans.get(best).length)) { bs = s; best = k; } }
        Set<String> opt = new HashSet<>(); Random r = new Random(1); for (MacroWorld w : cons) { MacroWorld x = w.cloneState(); x.setLayout(c.qlay); int[] p = x.optimal(r); if (p != null) opt.add(Arrays.toString(p)); }
        return new Object[] { best >= 0 ? plans.get(best) : new int[0], cons.size(), opt.size(), bs };
    }
    static boolean run(Case c, int[] plan) { MacroWorld w = c.truth.cloneState(); w.setLayout(c.qlay); return IclData.run(w, plan).ok; }

    // ================= références non neuronales =================
    static int[] copyLast(Case c) { return c.ctx.get(c.ctx.size() - 1).actions(); }
    static int[] copyFirst(Case c) { return c.ctx.get(0).actions(); }
    static int[] copyLastOK(Case c) { for (int i = c.ctx.size() - 1; i >= 0; i--) if (c.ctx.get(i).ok) return c.ctx.get(i).actions(); return copyLast(c); }
    static int[] nearest(Case c) { int bi = 0, bo = -1; for (int i = 0; i < c.ctx.size(); i++) { int o = 0; for (int a : c.ctx.get(i).layout) for (int b : c.qlay) if (a == b) o++; if (o >= bo) { bo = o; bi = i; } } return c.ctx.get(bi).actions(); }
    static int[] freqOK(Case c) { Map<Integer, Integer> f = new HashMap<>(); for (IclData.Ep e : c.ctx) if (e.ok && !e.acts.isEmpty()) f.merge(e.acts.get(0)[0], 1, Integer::sum); if (f.isEmpty()) return copyLast(c); int b = Collections.max(f.entrySet(), Map.Entry.comparingByValue()).getKey(); for (IclData.Ep e : c.ctx) if (e.ok && e.acts.get(0)[0] == b) return e.actions(); return copyLast(c); }

    static List<Case> testSet(long seed, int nC, int nCp, int nE, int nA) {
        Random r = new Random(seed); List<Case> out = new ArrayList<>(); int[][] tp = { { 0, 1 }, { 0, 2 }, { 1, 2 }, { 0, 3 }, { 1, 3 }, { 2, 3 } }; int pid = 0;
        for (int i = 0; i < nC; i++) { int[] t = tp[i % 6]; if (r.nextBoolean()) t = new int[] { t[1], t[0] }; for (Case c : pairC(t[0], t[1], r, pid)) out.add(c); pid++; }
        for (int i = 0; i < nCp; i++) { for (Case c : pairCp(r, pid)) out.add(c); pid++; }
        for (int i = 0; i < nE; i++) { for (Case c : pairE(r, pid)) out.add(c); pid++; }
        for (int i = 0; i < nA; i++) out.add(caseA(r, pid++));
        return out;
    }
    static void refs(long seed, int nC, int nCp, int nE, int nA) {
        List<Case> cs = testSet(seed, nC, nCp, nE, nA); Map<String, double[]> acc = new TreeMap<>(); Random r = new Random(5); Map<String, List<Object[]>> dummy = new HashMap<>();
        for (Case c : cs) {
            String g = c.cat + (c.heldOut ? "*" : ""); acc.computeIfAbsent(g, k -> new double[16])[0]++;
            double[] a = acc.get(g); a[1] += run(c, copyLast(c)) ? 1 : 0; a[2] += run(c, copyFirst(c)) ? 1 : 0; a[3] += run(c, copyLastOK(c)) ? 1 : 0; a[4] += run(c, nearest(c)) ? 1 : 0; a[5] += run(c, freqOK(c)) ? 1 : 0;
            int rs = 0; for (int i = 0; i < 20; i++) { MacroWorld w = c.truth.cloneState(); w.setLayout(c.qlay); rs += IclData.run(w, IclData.randomPlan(w, r)).ok ? 1 : 0; } a[6] += rs / 20.0; a[7] += c.truthPlan != null && run(c, c.truthPlan) ? 1 : 0;
        }
        System.out.println("références non neuronales (autonomes = lisent seulement le contexte ; ORACLES : expert, inférence exhaustive) — succès moyen par catégorie ; * = implique le mécanisme tenu à part (GRIP)");
        System.out.println("catégorie\tn\tcopie dernière\tcopie première\tcopie dernière OK (lit le marqueur de succès)\tplus proche voisin\tfréquence des OK\thasard\tEXPERT (oracle)");
        for (Map.Entry<String, double[]> e : acc.entrySet()) { double[] a = e.getValue(); System.out.printf("%s\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f%n", e.getKey(), (int) a[0], a[1] / a[0], a[2] / a[0], a[3] / a[0], a[4] / a[0], a[5] / a[0], a[6] / a[0], a[7] / a[0]); }
        // inférence exhaustive (oracle) sur un sous-échantillon
        List<MacroWorld> hypSample = null; Map<String, double[]> ex = new TreeMap<>(); int cnt = 0;
        for (Case c : cs) { if (cnt++ % 4 != 0) continue; Set<Integer> u = new TreeSet<>(); for (IclData.Ep e : c.ctx) for (int s : e.layout) u.add(s); for (int s : c.qlay) u.add(s); int[] S = new int[u.size()]; int i = 0; for (int s : u) S[i++] = s;
            List<MacroWorld> hyp = enumerate(S); Object[] o = exhaustive(c, hyp); String g = c.cat + (c.heldOut ? "*" : ""); double[] a = ex.computeIfAbsent(g, k -> new double[6]); a[0]++; a[1] += run(c, (int[]) o[0]) ? 1 : 0; a[2] += (Integer) o[1]; a[3] += (Integer) o[2]; a[4] += (Integer) o[2] <= 1 ? 1 : 0; }
        System.out.println("inférence exhaustive (ORACLE, 1 cas sur 4) : catégorie, n, succès, hypothèses cohérentes (moy.), plans optimaux distincts parmi les hypothèses cohérentes (moy.), part des cas identifiables (≤ 1 plan optimal)");
        for (Map.Entry<String, double[]> e : ex.entrySet()) { double[] a = e.getValue(); System.out.printf("%s\t%d\t%.3f\t%.1f\t%.2f\t%.3f%n", e.getKey(), (int) a[0], a[1] / a[0], a[2] / a[0], a[3] / a[0], a[4] / a[0]); }
    }

    // ================= évaluation neuronale à poids figés =================
    static IclData.Ep copyEp(IclData.Ep e) { IclData.Ep f = new IclData.Ep(); f.layout = e.layout; f.acts = e.acts; f.evs = e.evs; f.ok = e.ok; return f; }
    static List<IclData.Ep> variant(List<IclData.Ep> ctx, String mode) {
        List<IclData.Ep> out = new ArrayList<>(); for (IclData.Ep e : ctx) out.add(copyEp(e));
        switch (mode) {
            case "noEnd": for (IclData.Ep e : out) e.ok = false; break;
            case "swapEnd": for (IclData.Ep e : out) e.ok = !e.ok; break;
            case "actionsOnly": for (IclData.Ep e : out) e.ok = false; break;
            default: break;
        }
        return out;
    }
    static void eval(String wfile, String model, long seed, String outFile, long instSeed, int nC, int nCp, int nE, int nA) throws IOException {
        SequenceTransformer net = IclTool.newNet(1); IclTool.load(net, new File(wfile)); List<double[]> frozen = net.ps.snapshot(); List<Case> cs = testSet(instSeed, nC, nCp, nE, nA); Random ri = new Random(4242);
        try (PrintWriter out = new PrintWriter(new FileWriter(outFile))) {
            for (int i = 0; i < cs.size(); i++) {
                Case c = cs.get(i); String[] modes = c.cat.equals("A") || model.equals("B") ? new String[] { "full", "absent" } : new String[] { "full", "absent", "noEvents", "noEnd", "actionsOnly", "swapEnd", "partner", "irrelevant" };
                if (model.equals("B")) modes = new String[] { "absent" };
                for (String md : modes) {
                    List<IclData.Ep> ctx; boolean maskEv = false; MacroWorld env = c.truth.cloneState(); env.setLayout(c.qlay); Case from = c;
                    switch (md) {
                        case "absent": ctx = new ArrayList<>(); break;
                        case "noEvents": ctx = variant(c.ctx, "none"); maskEv = true; break;
                        case "noEnd": ctx = variant(c.ctx, "noEnd"); break;
                        case "actionsOnly": ctx = variant(c.ctx, "actionsOnly"); maskEv = true; break;
                        case "swapEnd": ctx = variant(c.ctx, "swapEnd"); break;
                        case "partner": ctx = c.partner != null ? c.partner.ctx : c.ctx; break;
                        case "irrelevant": { Case o = cs.get(ri.nextInt(cs.size())); ctx = o.ctx; break; }
                        default: ctx = c.ctx;
                    }
                    int[] a0 = new int[1]; boolean ok = IclTool.evalOne(net, env, ctx, maskEv, a0);
                    boolean okPartnerWorld = false; if (md.equals("partner") && c.partner != null) { MacroWorld e2 = c.partner.truth.cloneState(); e2.setLayout(c.qlay); okPartnerWorld = IclTool.evalOne(net, e2, ctx, false, new int[1]); }
                    out.println(String.format("{\"model\":\"%s\",\"seed\":%d,\"cat\":\"%s\",\"held\":%d,\"pair\":%d,\"member\":%d,\"cond\":\"%s\",\"ok\":%d,\"okpartner\":%d,\"first\":%d,\"nctx\":%d}", model, seed, c.cat, c.heldOut ? 1 : 0, c.pair, c.member, md, ok ? 1 : 0, okPartnerWorld ? 1 : 0, a0[0], ctx.size()));
                }
            }
        }
        if (!IclTool.snapEq(frozen, net.ps.snapshot())) throw new IllegalStateException("poids modifiés");
        System.out.println("EVAL_DONE " + model + " seed=" + seed + " poids inchangés : oui");
    }

    // ================= nouveau régime d'entraînement « copie insuffisante » (C2) =================
    static void train2(long seed, int nSeq, String outFile) throws IOException {
        SequenceTransformer net = IclTool.newNet(seed * 7919 + 13); Random r = new Random(seed * 104729L + 77); int batch = 8, steps = nSeq / batch; double lr0 = 2e-3; long t0 = System.nanoTime(); double acc = 0; int accN = 0; int[] from = new int[1]; int[][] tp = { { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int st = 0; st < steps; st++) {
            double lr = lr0 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad(); double tot = 0;
            for (int b = 0; b < batch; b++) {
                List<IclData.Ep> ctx; int[] qlay; MacroWorld w; int[] plan;
                if (r.nextDouble() < 0.3) { w = MacroWorld.sample(r.nextInt(3), r); ctx = IclData.demos(w, 1 + r.nextInt(3), r); w.newLayout(r); qlay = w.layout.clone(); plan = IclData.expertPlan(w, r); }
                else { int[] t = tp[r.nextInt(3)]; if (r.nextBoolean()) t = new int[] { t[1], t[0] }; Case[] pc = pairC(t[0], t[1], r, 0); Case c = pc[r.nextInt(2)]; ctx = new ArrayList<>(c.ctx); w = c.truth; qlay = c.qlay;
                    if (r.nextDouble() < 0.3) { MacroWorld x = w.cloneState(); x.newLayout(r); ctx.add(IclData.run(x, IclData.randomPlan(x, r))); } w.setLayout(qlay); plan = IclData.expertPlan(w, r); }
                w.setLayout(qlay); IclData.Ep q = IclData.run(w, plan); int[] pre = IclData.sequence(ctx, q.layout, false, from); List<Integer> t = new ArrayList<>(); for (int x : pre) t.add(x); IclData.body(t, q, false); int[] toks = IclData.arr(t);
                Tape.reset(); Mat l = net.lossFrom(toks, from[0]); tot += l.scalar(); Tape.backward(l);
            }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr); acc += tot / batch; accN++;
            if ((st + 1) % 100 == 0) { System.out.printf("C2 seed=%d pas %d/%d perte %.4f (%.0f s)%n", seed, st + 1, steps, acc / accN, (System.nanoTime() - t0) / 1e9); acc = 0; accN = 0; }
        }
        IclTool.save(net, new File(outFile)); System.out.printf("TRAIN_DONE cond=C2 seed=%d nseq=%d secs=%.0f env_steps=%d%n", seed, nSeq, (System.nanoTime() - t0) / 1e9, IclData.STEPS);
    }

    public static void main(String[] a) throws Exception {
        switch (a[0]) {
            case "refs": refs(Long.parseLong(a[1]), Integer.parseInt(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4]), Integer.parseInt(a[5])); break;
            case "eval": eval(a[1], a[2], Long.parseLong(a[3]), a[4], Long.parseLong(a[5]), Integer.parseInt(a[6]), Integer.parseInt(a[7]), Integer.parseInt(a[8]), Integer.parseInt(a[9])); break;
            case "train2": train2(Long.parseLong(a[1]), Integer.parseInt(a[2]), a[3]); break;
            default: System.out.println("refs <graine> nC nCp nE nA | eval <poids> <modèle> <graine> <sortie> <graine_instances> nC nCp nE nA | train2 <graine> <n_seq> <sortie>");
        }
    }
}
