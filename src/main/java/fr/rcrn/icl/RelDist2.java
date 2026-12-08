package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — REP-DIST-01 (PREREGISTRATION_V21_REPDIST01.md) : consolidation fonctionnelle par rejeu + distillation sur la chaîne P3 (IDENT → REL_ID → NONID_D1 → NONID_E1, + étape optionnelle IDENT_REV : règle d'IDENT inversée,
 * test de CORRECTION d'une connaissance déclarée erronée : les expériences d'IDENT sont retirées du tampon, les autres cibles restent). Budget de mises à jour identique (1 500 pas/étape).
 * Conditions : R0 sans consolidation ; R1u/R1d/R1p rejeu (étiquettes) uniforme / diversifié / priorisé par erreur (ε=0,5) ; R2 = R1u + distillation des logits (α=0,5) ; R3 = R1u + distillation de l'état caché (β=0,5) ; J conjoint.
 * R4 (rejeu + EWC) n'est PAS lancé : EWC-02 n'a trouvé aucun compromis exploitable. Usage : RelDist <cond> <graine> <perTask> <fracRejeu> [pas] [avecCorrection 0/1]
 */
public final class RelDist2 {
    static RelEwc.Task rev() { RelEwc.Task b = RelEwc.task("IDENT"), t = new RelEwc.Task(); t.name = "IDENT_REV"; t.src = RelDist2::identRev; Random a = new Random(11), c = new Random(12); for (int i = 0; i < 400; i++) t.stopEval.add(t.src.next(a)); for (int i = 0; i < 800; i++) t.test.add(t.src.next(c)); return t; }
    /** Règle révisée d'IDENT (REP-DIST-01 v2) : mêmes entrées ; l'indice k < 3 lit désormais la seconde table (y[k%3]) et k ≥ 3 la première (x[k%3]). Ex. à valeurs x[p] = y[p] exclus (non informatifs : les deux règles y coïncident). */
    static RelComp2.Ex identRev(Random r) { while (true) { RelComp2.Ex e = RelComp2.ident(r); int k = e.tok[8] - Rel.IDX0, p = k % 3; int xv = e.tok[2 + p], yv = e.tok[5 + p]; if (xv == yv) continue; RelComp2.Ex f = new RelComp2.Ex(); f.tok = e.tok; f.cands = e.cands; f.target = k < 3 ? yv : xv; return f; } }
    static RelComp2.Ex flip(RelComp2.Ex e) { RelComp2.Ex f = new RelComp2.Ex(); f.tok = e.tok; f.cands = e.cands; f.target = e.target == Rel.OK ? Rel.FAIL : Rel.OK; return f; }
    static double acc(ReplayDistill.DNet m, List<RelComp2.Ex> l) { return RelComp2.accEx(m, l); }
    /** Vérifications de définition de la tâche révisée (résolubilité symbolique, identifiabilité, absence de contradiction involontaire). */
    static void check() { Random r = new Random(5); int n = 3000, okRev = 0, okOld = 0, uniq = 0; Set<String> seen = new HashSet<>(); int contr = 0;
        for (int i = 0; i < n; i++) { RelComp2.Ex f = identRev(r); int k = f.tok[8] - Rel.IDX0, p = k % 3; int want = k < 3 ? f.tok[5 + p] : f.tok[2 + p]; if (f.target == want) okRev++; int old = k < 3 ? f.tok[2 + p] : f.tok[5 + p]; if (f.target == old) okOld++; boolean inCands = false; for (int c : f.cands) if (c == f.target) inCands = true; if (!inCands) contr++; if (seen.add(Arrays.toString(f.tok))) uniq++; }
        System.out.printf("CHECK regle_revisee_symbolique=%.3f ; regle_ancienne_sur_cibles_revisees=%.3f ; cible_hors_candidats=%d ; entrees_distinctes=%d/%d%n", (double) okRev / n, (double) okOld / n, contr, uniq, n);
        String[] others = { "REL_ID", "NONID_D1", "NONID_E1" }; for (String t : others) { RelEwc.Task k = RelRep.task(t); int clash = 0; for (int i = 0; i < 500; i++) { RelComp2.Ex e = k.src.next(r); if (e.tok.length == 10 && e.tok[1] == Rel.EF0 + 3) clash++; } System.out.printf("CHECK collision_de_format_avec_%s=%d/500%n", t, clash); }
        // conflit direct (mêmes jetons d'entrée, cibles différentes) entre IDENT et IDENT_REV : voulu, uniquement quand x[p] != y[p] ; les entrées x[p]==y[p] sont exclues d'IDENT_REV
        int both = 0; for (int i = 0; i < 2000; i++) { RelComp2.Ex e = RelComp2.ident(r); int k = e.tok[8] - Rel.IDX0, p = k % 3; if (e.tok[2 + p] == e.tok[5 + p]) both++; } System.out.printf("CHECK entrees_IDENT_ou_x[p]=y[p]_(non_informatives_pour_la_revision)=%d/2000%n", both); }
    public static void main(String[] a) {
        if (a[0].equals("check")) { check(); return; }
        String cond = a[0]; long seed = Long.parseLong(a[1]); int perTask = Integer.parseInt(a[2]); double frac = Double.parseDouble(a[3]); int steps = a.length > 4 ? Integer.parseInt(a[4]) : 1500; boolean corr = a.length > 5 && a[5].equals("1"); int batch = 32;
        String[] chain = corr ? new String[] { "IDENT", "REL_ID", "NONID_D1", "NONID_E1", "IDENT_REV" } : new String[] { "IDENT", "REL_ID", "NONID_D1", "NONID_E1" }; int S = chain.length;
        RelEwc.Task[] ts = new RelEwc.Task[S]; for (int i = 0; i < S; i++) ts[i] = chain[i].equals("IDENT_REV") ? rev() : RelRep.task(chain[i]);
        ReplayDistill.DNet m = new ReplayDistill.DNet(64, 3, 128, seed * 7919 + 13); Random r = new Random(seed * 104729L + 23);
        ReplayDistill.Strat st0 = cond.equals("R1d") ? ReplayDistill.Strat.DIVERSE : cond.equals("R1p") ? ReplayDistill.Strat.PRIORITY : ReplayDistill.Strat.UNIFORM; ReplayDistill rp = new ReplayDistill(st0, 0.5);
        boolean useRep = cond.startsWith("R1") || cond.equals("R2") || cond.equals("R3"); double aL = cond.equals("R2") ? 0.5 : 0, aH = cond.equals("R3") ? 0.5 : 0; long t0 = System.nanoTime();
        System.out.printf("REPDIST cond=%s seed=%d perTask=%d frac=%.2f steps=%d params=%d correction=%b%n", cond, seed, perTask, frac, steps, m.params(), corr);
        for (int s = 0; s < S; s++) {
            long ts0 = System.nanoTime(); int firstOk = -1, newEx = 0; if (chain[s].equals("IDENT_REV")) rp.items.removeIf(it -> it.task.equals("IDENT")); int nrep = useRep && !rp.isEmpty() ? (int) Math.round(frac * batch) : 0;
            List<RelEwc.Task> seen = new ArrayList<>(); for (int i = 0; i <= s; i++) if (!(chain[i].equals("IDENT") && corr && s == S - 1)) seen.add(ts[i]);
            if (cond.equals("R1p") && !rp.isEmpty()) rp.refreshErrors(m);
            for (int st = 0; st < steps; st++) { m.ps.zeroGrad(); double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0);
                for (int b = 0; b < batch; b++) { Mat l; if (cond.equals("J")) { RelComp2.Ex e = seen.get(r.nextInt(seen.size())).src.next(r); Tape.reset(); l = Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target }); }
                    else if (b < nrep) { ReplayDistill.Item it = rp.sample(r); Tape.reset(); l = ReplayDistill.loss(m, it, 1.0, aL, aH); }
                    else { RelComp2.Ex e = ts[s].src.next(r); newEx++; Tape.reset(); l = Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target }); } Tape.backward(l); }
                m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr);
                if (firstOk < 0 && (st + 1) % 160 == 0 && acc(m, ts[s].stopEval) >= 0.97) firstOk = (st + 1) * batch; }
            double[] ac = new double[S]; for (int i = 0; i < S; i++) ac[i] = acc(m, ts[i].test);
            System.out.printf("STAGE %d task=%s updates=%d newExamples=%d firstMasteredAtExamples=%d acc=%s secs=%.0f stored=%d doubles=%d replayed=%d cells=%d%n", s, chain[s], steps, newEx, firstOk, RelEwc.fmt(ac), (System.nanoTime() - ts0) / 1e9, rp.items.size(), rp.storedDoubles(), rp.replayed, rp.cellsCovered());
            if (useRep && s < S - 1) { List<RelComp2.Ex> pool = RelEwc.draw(ts[s], perTask * 6, 91 + s * 7 + seed); rp.addTask(chain[s], pool, perTask, m, cond.equals("R2"), cond.equals("R3")); }
        }
        System.out.printf("TOTAL secs=%.0f stockage_doubles=%d relectures=%d%n", (System.nanoTime() - t0) / 1e9, rp.storedDoubles(), rp.replayed);
    }
}
