package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V21 — EWC-01 : pilote comportemental borné de consolidation (PREREGISTRATION_V21_EWC01.md). Chaîne de trois tâches A → B → C sur capacités élémentaires déjà maîtrisées (instrument relation × opération et diagnostics IDENT/REL_ID),
 * Transformer plat de référence (RelComp2.FlatM, 118 917 paramètres), réglage COMP3 (lot 32, lr 1e-3 constant, échauffement 100 pas par étape). Mécanisme générique : fr.rcrn.neural.ad.Consolidation.
 * Conditions : E0 aucune ; E1 L2 uniforme (Fisher = 1, mêmes enregistrements/normalisation que EWC) ; E2 EWC classique (un enregistrement par tâche) ; E3 Online EWC (γ) ; E4 Fisher permutée (même distribution de valeurs, association détruite) ;
 * E5 rejeu sans EWC (50 % du lot) ; E6 rejeu + EWC classique ; J apprentissage conjoint (plafond, accès aux anciennes données).
 * Fisher : SAMPLED (cibles tirées de la prédictive du modèle), unité SEQUENCE (une ligne supervisée par exemple : identique à TOKEN), 1000 exemples frais de la tâche, normalisée par sa moyenne (Fisher moyenne = 1 ; λ comparable entre E1/E2/E3/E4).
 */
public final class RelEwc {
    static final class Task { String name; RelComp2.Src src; List<RelComp2.Ex> stopEval = new ArrayList<>(), test = new ArrayList<>(); }
    static List<int[]> nonId() { List<int[]> l = new ArrayList<>(); for (int[] c : RelComp.cells(RelComp.part("D1"), false)) if (c[1] != RelComp.ID) l.add(c); return l; }
    static Task task(String name) {
        Task t = new Task(); t.name = name;
        if (name.equals("IDENT")) t.src = RelComp2::ident;
        else { List<int[]> cs = name.equals("NONID_D1") ? nonId() : RelComp2.cellsOf(name); t.src = r -> { int[] c = cs.get(r.nextInt(cs.size())); return RelComp2.fromInst(RelComp.gen(r, c[0], c[1]), false); }; }
        Random a = new Random(1000 + name.hashCode()), b = new Random(2000 + name.hashCode()); for (int i = 0; i < 400; i++) t.stopEval.add(t.src.next(a)); for (int i = 0; i < 800; i++) t.test.add(t.src.next(b)); return t;
    }
    static String[] chain(String c) {
        switch (c) { case "P1": return new String[] { "LT_ID", "SUC_ID", "NONID_D1" }; case "P2": return new String[] { "IDENT", "REL_ID", "NONID_D1" }; default: throw new IllegalArgumentException(c); }
    }
    static final class Run {
        String cond; double lambda, gamma; long seed; int capA = 60000, capB = 80000, capC = 120000, batch = 32; double lr = 1e-3; PrintStream out = System.out;
    }
    static Consolidation.FisherData fdata(RelComp2.M m, List<RelComp2.Ex> ex) {
        return new Consolidation.FisherData() { public int size() { return ex.size(); } public Mat logits(int i) { return m.logits(ex.get(i).tok); } public int[] rows(int i) { return new int[] { 0 }; } public int[] observed(int i) { return new int[] { ex.get(i).target }; } };
    }
    static List<RelComp2.Ex> draw(Task t, int n, long seed) { Random r = new Random(seed); List<RelComp2.Ex> l = new ArrayList<>(); for (int i = 0; i < n; i++) l.add(t.src.next(r)); return l; }
    static double[] accs(RelComp2.M m, Task[] ts) { double[] a = new double[ts.length]; for (int i = 0; i < ts.length; i++) a[i] = RelComp2.accEx(m, ts[i].test); return a; }
    static double norm(List<double[]> a, List<double[]> b) { double s = 0; for (int k = 0; k < a.size(); k++) for (int i = 0; i < a.get(k).length; i++) { double d = a.get(k)[i] - b.get(k)[i]; s += d * d; } return Math.sqrt(s); }
    /** Entraîne jusqu'à maîtrise (exactitude ≥ 0,97 sur stopEval, contrôle toutes les 5 120 exemples) ou plafond. Retourne le nombre d'exemples. */
    static int stage(RelComp2.M m, RelComp2.Src src, List<Task> mastery, int cap, Run c, Consolidation cons, List<RelComp2.Ex> replay, Random r) {
        int ex = 0, st = 0; while (ex < cap) {
            m.ps.zeroGrad(); double l = c.lr * Math.min(1.0, (st + 1) / 100.0);
            for (int b = 0; b < c.batch; b++) { RelComp2.Ex e = (replay != null && !replay.isEmpty() && b % 2 == 1) ? replay.get(r.nextInt(replay.size())) : src.next(r); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target })); }
            m.ps.scaleGrad(1.0 / c.batch); if (cons != null) { cons.addGradient(); } m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(l); ex += c.batch; st++;
            if (st % 160 == 0) { boolean ok = true; for (Task t : mastery) if (RelComp2.accEx(m, t.stopEval) < 0.97) ok = false; if (ok) break; }
        } return ex;
    }
    static RelComp2.Src mix(List<Task> ts) { return r -> ts.get(r.nextInt(ts.size())).src.next(r); }
    static Consolidation makeCons(RelComp2.M m, Run c) {
        Consolidation k = new Consolidation(m.ps).lambda(c.lambda).normalization(Consolidation.Norm.MEAN);
        switch (c.cond) { case "E3": k.mode(Consolidation.Mode.ONLINE, c.gamma); break; default: k.mode(Consolidation.Mode.CLASSIC, 1.0); }
        return k;
    }
    static void consolidate(RelComp2.M m, Consolidation k, Run c, Task t, int idx) {
        if (k == null) return; Map<String, double[]> F = k.estimateFisher(fdata(m, draw(t, 1000, 31 + idx)), 1000, Consolidation.Estimator.SAMPLED, Consolidation.Unit.SEQUENCE, 5 + idx);
        if (c.cond.equals("E1")) F = k.uniformFisher(); else if (c.cond.equals("E4")) F = k.permutedFisher(F, 77 + idx); k.consolidate(F, t.name);
    }
    static String fmt(double[] a) { StringBuilder s = new StringBuilder("["); for (int i = 0; i < a.length; i++) s.append(String.format(i == 0 ? "%.3f" : ",%.3f", a[i])); return s + "]"; }
    /** Chevauchement de Fisher (Kirkpatrick et al. 2017, annexe 4.3) pour des Fisher diagonales : normalisation à trace unitaire, d² = ½ Σ (√f̂1 − √f̂2)², chevauchement = 1 − d². */
    static double overlap(Map<String, double[]> a, Map<String, double[]> b) { double sa = 0, sb = 0; for (double[] x : a.values()) for (double v : x) sa += v; for (double[] x : b.values()) for (double v : x) sb += v; double d2 = 0; for (String k : a.keySet()) for (int i = 0; i < a.get(k).length; i++) { double u = Math.sqrt(a.get(k)[i] / sa), v = Math.sqrt(b.get(k)[i] / sb); d2 += (u - v) * (u - v); } return 1 - 0.5 * d2; }
    /** Pertinence fonctionnelle de la Fisher (addendum §12) : bruit gaussien d'écart-type égal (0,1 × RMS des poids) appliqué à la fraction q des paramètres de plus forte Fisher / de plus faible Fisher / tirés au hasard ; chute d'exactitude sur la tâche. */
    static String perturbTest(RelComp2.M m, Task t, Map<String, double[]> F, long seed) {
        List<Param> ps = new ArrayList<>(); Set<Param> ids = Collections.newSetFromMap(new IdentityHashMap<>()); for (Param p : m.ps.all()) if (ids.add(p)) ps.add(p); int n = 0; double rms = 0; for (Param p : ps) { n += p.v.length; for (double v : p.v) rms += v * v; } rms = Math.sqrt(rms / n);
        double[] f = new double[n]; Param[] owner = new Param[n]; int[] off = new int[n]; int k = 0; for (Param p : ps) for (int i = 0; i < p.v.length; i++) { f[k] = F.get(p.name)[i]; owner[k] = p; off[k] = i; k++; }
        Integer[] ord = new Integer[n]; for (int i = 0; i < n; i++) ord[i] = i; Arrays.sort(ord, (x, y) -> Double.compare(f[y], f[x])); double base = RelComp2.accEx(m, t.test); StringBuilder sb = new StringBuilder(String.format("base=%.3f", base)); double sigma = 0.1 * rms;
        for (double q : new double[] { 0.01, 0.05 }) { int cnt = (int) (q * n); for (String kind : new String[] { "top", "bottom", "random" }) { int[] idx = new int[cnt]; if (kind.equals("top")) for (int i = 0; i < cnt; i++) idx[i] = ord[i]; else if (kind.equals("bottom")) for (int i = 0; i < cnt; i++) idx[i] = ord[n - 1 - i]; else { Random rr = new Random(seed); Set<Integer> chosen = new HashSet<>(); while (chosen.size() < cnt) chosen.add(rr.nextInt(n)); int j = 0; for (int x : chosen) idx[j++] = x; }
            double[] saved = new double[cnt]; Random rn = new Random(seed + 1); for (int i = 0; i < cnt; i++) { saved[i] = owner[idx[i]].v[off[idx[i]]]; owner[idx[i]].v[off[idx[i]]] += sigma * rn.nextGaussian(); } double a = RelComp2.accEx(m, t.test); for (int i = 0; i < cnt; i++) owner[idx[i]].v[off[idx[i]]] = saved[i]; sb.append(String.format(" %s%.0f%%=%.3f", kind, q * 100, a)); } } return sb.toString();
    }
    static Map<String, Object> run(String chainName, Run c) {
        Map<String, double[]> fisherA = null; String[] names = chain(chainName); Task[] ts = new Task[3]; for (int i = 0; i < 3; i++) ts[i] = task(names[i]); RelComp2.M m = new RelComp2.FlatM(64, 3, 128, c.seed * 7919 + 13); Random r = new Random(c.seed * 104729L + 11); long t0 = System.nanoTime();
        boolean useCons = c.cond.equals("E1") || c.cond.equals("E2") || c.cond.equals("E3") || c.cond.equals("E4") || c.cond.equals("E6"); boolean useReplay = c.cond.equals("E5") || c.cond.equals("E6"); Consolidation k = useCons ? makeCons(m, c) : null; Map<String, Object> res = new LinkedHashMap<>();
        c.out.printf("CHAIN %s cond=%s lambda=%g gamma=%g seed=%d params=%d%n", chainName, c.cond, c.lambda, c.gamma, c.seed, m.params()); List<RelComp2.Ex> replay = new ArrayList<>(); int[] caps = { c.capA, c.capB, c.capC };
        if (c.cond.equals("J")) {
            for (int s = 1; s < 3; s++) { List<Task> seen = new ArrayList<>(Arrays.asList(ts).subList(0, s + 1)); m = new RelComp2.FlatM(64, 3, 128, c.seed * 7919 + 13); int ex = stage(m, mix(seen), seen, caps[s] + caps[0], c, null, null, r); c.out.printf("STAGE J%d tasks=%d examples=%d acc=%s secs=%.0f%n", s, s + 1, ex, fmt(accs(m, ts)), (System.nanoTime() - t0) / 1e9); res.put("J" + s, accs(m, ts)); res.put("Jex" + s, ex); }
            return res;
        }
        for (int s = 0; s < 3; s++) {
            List<double[]> before = m.ps.snapshot(); long ts0 = System.nanoTime(); int ex = stage(m, ts[s].src, Collections.singletonList(ts[s]), caps[s], c, s == 0 ? null : k, useReplay && s > 0 ? replay : null, r); double[] a = accs(m, ts); double disp = norm(before, m.ps.snapshot());
            c.out.printf("STAGE %d task=%s examples=%d mastered=%b acc=%s disp=%.3f secs=%.0f penalty=%.4g mem=%d%n", s, names[s], ex, a[s] >= 0.97, fmt(a), disp, (System.nanoTime() - ts0) / 1e9, k == null ? 0.0 : k.penalty(), k == null ? 0 : k.memoryDoubles());
            res.put("acc" + s, a); res.put("ex" + s, ex); res.put("disp" + s, disp); if (a[s] < 0.97) { c.out.println("NON_MAITRISEE stage " + s + " : conservation non mesurable pour la suite"); }
            if (c.cond.equals("E0") && s == 0) { Consolidation q = new Consolidation(m.ps); Map<String, double[]> FA = q.estimateFisher(fdata(m, draw(ts[0], 1000, 31)), 1000, Consolidation.Estimator.SAMPLED, Consolidation.Unit.SEQUENCE, 5); c.out.println("PERTURB_A " + perturbTest(m, ts[0], FA, 99)); fisherA = FA; }
            if (c.cond.equals("E0") && s == 1) { Consolidation q = new Consolidation(m.ps); Map<String, double[]> FB = q.estimateFisher(fdata(m, draw(ts[1], 1000, 32)), 1000, Consolidation.Estimator.SAMPLED, Consolidation.Unit.SEQUENCE, 6); c.out.printf("OVERLAP_FISHER_A_B(après B, Fisher A mesurée après A)=%.3f%n", overlap(fisherA, FB)); }
            if (s < 2) { consolidate(m, k, c, ts[s], s); if (useReplay) replay.addAll(draw(ts[s], 1000, 91 + s)); }
        }
        return res;
    }
    static void selftest() {
        // λ = 0 avec Consolidation active : trajectoire identique à E0 (même graine) sur un budget minuscule ; et E5 mélange bien du rejeu ; E1–E4 s'exécutent
        Run a = new Run(), b = new Run(); a.cond = "E0"; b.cond = "E2"; a.seed = b.seed = 3; a.capA = b.capA = 640; a.capB = b.capB = 640; a.capC = b.capC = 640; b.lambda = 0.0; b.out = a.out = new PrintStream(new ByteArrayOutputStream());
        RelComp2.M ma = null; // exécutions complètes minuscules : compare les exactitudes finales (déterministes)
        Map<String, Object> ra = run("P1", a), rb = run("P1", b); boolean same = Arrays.equals((double[]) ra.get("acc2"), (double[]) rb.get("acc2")) && ra.get("disp2").equals(rb.get("disp2")); System.out.println((same ? "PASS " : "FAIL ") + "EWC avec λ = 0 : trajectoire identique à E0 (déplacements et exactitudes égaux)");
        boolean allRun = true; for (String cnd : new String[] { "E1", "E2", "E3", "E4", "E5", "E6", "J" }) { Run x = new Run(); x.cond = cnd; x.seed = 3; x.lambda = 5; x.gamma = 0.9; x.capA = x.capB = x.capC = 640; x.out = new PrintStream(new ByteArrayOutputStream()); try { Map<String, Object> rr = run("P1", x); if (rr.isEmpty()) allRun = false; } catch (Exception e) { allRun = false; System.out.println("   " + cnd + " : " + e); } } System.out.println((allRun ? "PASS " : "FAIL ") + "toutes les conditions E1–E6 et J s'exécutent");
        Task t = task("LT_ID"); Random r = new Random(1); boolean cellsOk = true; for (int i = 0; i < 500; i++) { RelComp2.Ex e = t.src.next(r); RelComp.Inst q = RelComp.dec(e.tok, 0); if (q.op != RelComp.ID || q.rel > 2) cellsOk = false; } for (int i = 0; i < 500; i++) { RelComp2.Ex e = task("NONID_D1").src.next(r); RelComp.Inst q = RelComp.dec(e.tok, 0); if (q.op == RelComp.ID || RelComp.held(RelComp.part("D1"), q.rel, q.op)) cellsOk = false; } System.out.println((cellsOk ? "PASS " : "FAIL ") + "sources de tâches : LT_ID (relations LT, ID), NONID_D1 (cellules d'entraînement de D1 hors ID, aucune cellule tenue à part)");
    }
    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { selftest(); return; }
        Run c = new Run(); c.cond = a[2]; c.lambda = Double.parseDouble(a[3]); c.gamma = Double.parseDouble(a[4]); c.seed = Long.parseLong(a[5]); run(a[1], c);
    }
}
