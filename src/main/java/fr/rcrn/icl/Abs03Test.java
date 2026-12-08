package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques d'ABS-01 P3 (Abs03). Ne teste aucune hypothèse scientifique. */
public final class Abs03Test {
    static int pass, fail; static StringBuilder log = new StringBuilder();
    static void check(boolean ok, String msg) { if (ok) pass++; else fail++; String l = (ok ? "PASS " : "FAIL ") + msg; System.out.println(l); log.append(l).append('\n'); }

    static double overfit(String arch, Abs03.Opt o, int steps) { AbsWorld w = new AbsWorld(17); Abs03.M m = new Abs03.M(arch, o, w, 1); Random r = new Random(3); List<AbsWorld.Ex> es = new ArrayList<>(); for (int i = 0; i < 16; i++) es.add(w.gen(r, 0, 1, 4));
        for (int st = 0; st < steps; st++) { m.ps.zeroGrad(); for (AbsWorld.Ex e : es) { Tape.reset(); Tape.backward(Abs03.loss(m, e, Abs03.wInter(o, 0))); } m.ps.scaleGrad(1.0 / es.size()); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(3e-3); }
        int ok = 0; for (AbsWorld.Ex e : es) if (m.predict(e) == e.answer) ok++; return ok / 16.0; }

    public static void selftest() {
        AbsWorld w = new AbsWorld(17);
        for (String arch : new String[] { "FLAT", "SHARED", "INDEP", "TREE" }) { Abs03.Opt o = new Abs03.Opt(); Abs03.M m = new Abs03.M(arch, o, w, 1); System.out.println("params " + arch + " = " + m.ps.count()); }
        // 1. fermeture : la sortie de Compose a la forme d'une entrée ; l'opérateur partagé est réutilisable sur son propre résultat
        { Abs03.Opt o = new Abs03.Opt(); Abs03.M m = new Abs03.M("SHARED", o, w, 1); Tape.reset(); AbsWorld.Ex e = w.gen(new Random(1), 0, 5, 5); Mat l0 = m.leaf(e, 0), l1 = m.leaf(e, 1); Mat z = m.compose(l0, l1, 0); Mat z2 = m.compose(z, m.leaf(e, 2), 1); check(z.r == 1 && z.c == Abs03.D && z2.c == Abs03.D && l0.c == z.c, "fermeture dimensionnelle : Compose(Compose(a,b),c) est défini ; sortie dans l'espace des entrées"); }
        // 2. paramètres partagés vs indépendants
        { Abs03.Opt o = new Abs03.Opt(); long ps = new Abs03.M("SHARED", o, w, 1).ps.count(), pi = new Abs03.M("INDEP", o, w, 1).ps.count(); check(pi > ps, "INDEP possède davantage de paramètres que SHARED (" + pi + " > " + ps + ")"); }
        // 3. pas de fuite : la prédiction ne dépend pas des états privilégiés
        for (String arch : new String[] { "FLAT", "SHARED", "TREE" }) { Abs03.Opt o = new Abs03.Opt(); Abs03.M m = new Abs03.M(arch, o, w, 2); AbsWorld.Ex e = w.gen(new Random(4), 0, 4, 4); Tape.reset(); Mat a = m.forward(e, false).finalLogits; double[] va = new double[6]; for (int j = 0; j < 6; j++) va[j] = a.get(0, j); int[] st = e.state.clone(); int ans = e.answer; Arrays.fill(e.state, 5); e.answer = 5; Tape.reset(); Mat b = m.forward(e, false).finalLogits; double d = 0; for (int j = 0; j < 6; j++) d += Math.abs(va[j] - b.get(0, j)); e.state = st; e.answer = ans; check(d < 1e-12, arch + " : sortie inchangée si les états/réponse privilégiés sont modifiés"); }
        // 4. surapprentissage de 16 exemples
        for (String arch : new String[] { "FLAT", "SHARED", "INDEP", "TREE" }) { Abs03.Opt o = new Abs03.Opt(); double a = overfit(arch, o, 400); check(a >= 0.99, arch + " : surapprentissage de 16 exemples (" + a + ")"); }
        // 5. oracle (enc exact + états exacts fournis) : le pas élémentaire est appris
        { Abs03.Opt o = new Abs03.Opt(); o.enc = "exact"; o.tf = true; Abs03.M m = new Abs03.M("SHARED", o, w, 1); Abs03.train(m, w, 1, 300); int ok = 0, n = 0; Random r = new Random(9); for (int i = 0; i < 300; i++) { AbsWorld.Ex e = w.gen(r, 0, 2, 2); Tape.reset(); Abs03.Res res = m.forward(e, true); n++; if (Abs03.argmax(res.finalLogits) == e.answer) ok++; } check((double) ok / n >= 0.99, "oracle (états exacts) : pas de composition élémentaire appris (" + (double) ok / n + ")"); }
        // 6. paires contrefactuelles : réponse différente, mêmes motifs
        { Abs03.Opt o = new Abs03.Opt(); Abs03.M m = new Abs03.M("SHARED", o, w, 1); double[] s = Abs03.swapCF(m, w, 4, 60, 1); check(s[0] == 60, "paires contrefactuelles : 60 paires strictes (même multiensemble de motifs, réponse différente)"); }
        // 7. équivalence : substitutions fonctionnellement équivalentes produisent des exemples valides
        { Random r = new Random(5); int bad = 0; for (int i = 0; i < 200; i++) { AbsWorld.Ex e = w.gen(r, 0, 3, 3); int[] ms = e.motifs.clone(); int k = r.nextInt(3); int c = -1; for (int t = 0; t < 40 && c < 0; t++) { int x = r.nextInt(AbsWorld.NM); if (x != ms[k] && w.lex.effect[x] == w.lex.effect[ms[k]]) c = x; } if (c < 0) continue; ms[k] = c; AbsWorld.Ex f = w.render(e.type, ms, new int[] { 0, 0, 0 }); if (f.answer != e.answer) bad++; } check(bad == 0, "substitution équivalente : réponse symbolique inchangée (" + bad + " violations)"); }
        // 8. longueurs hors entraînement générables (K=6, 8) et analysables
        { Random r = new Random(6); int bad = 0; for (int K : new int[] { 6, 8 }) for (int i = 0; i < 100; i++) { AbsWorld.Ex e = w.gen(r, 0, K, K); if (e.K != K || w.solve(e.tok) != e.answer) bad++; } check(bad == 0, "K=6 et K=8 générés et vérifiés par la référence symbolique"); }
        // 9. arbre : mêmes feuilles, repliement différent mais même cible finale
        { Abs03.Opt o = new Abs03.Opt(); Abs03.M m = new Abs03.M("TREE", o, w, 1); AbsWorld.Ex e = w.gen(new Random(8), 0, 6, 6); Tape.reset(); Abs03.Res r = m.forward(e, false); check(r.interLogits.size() == 4 && r.finalLogits.c == 6, "TREE K=6 : 4 nœuds intermédiaires (hors racine), logits finaux 6 classes (" + r.interLogits.size() + ")"); }
        String s = "RESUME " + pass + " PASS, " + fail + " FAIL"; System.out.println(s); log.append(s).append('\n');
    }
}
