package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — interface multiniveau (PRÉPARATION, directive §8 ; ARCHITECTURE_V21_MULTINIVEAU.md). Aucune expérience : contrat d'interface + contrôles techniques.
 * Niveau 1 (existant) : bibliothèque d'unités VALIDÉES (sélection/réorganisation fonctionnelles) + opérateur TREE (composition récursive exacte). Niveau 2 : AbsNet.HLevel réutilisé
 * (représentations, attention causale et objectif prédictif PROPRES), dont les entrées sont les vecteurs des unités validées du niveau 1.
 * Collaboration, sans remplacement : TREE calcule l'état fonctionnel par composition récursive ; le niveau 2 apprend une combinatoire AUTORÉGRESSIVE sur la suite d'unités
 * (prédire l'effet de l'unité suivante et l'état du préfixe) ; l'accord entre les deux est mesuré (et peut servir d'objectif de cohérence, désactivé par défaut).
 */
public final class MultiLevel {
    static final int D = AbsNet.D;

    /** Contrat du niveau inférieur : unités validées, découpage, vecteur d'unité, état fonctionnel par composition récursive. */
    interface Lower { int[] parse(int[] letters); boolean validated(int unit); int length(int unit); Mat unitVector(int unit); Mat treeState(int x0, int[] letters); int effectOf(int unit); }

    /** Adaptateur SEG-05 → Lower (le modèle et sa bibliothèque ne sont pas modifiés ; les vecteurs d'unités sont DÉTACHÉS : le niveau 2 n'écrit pas dans le niveau 1). */
    static final class SegLower implements Lower { final Seg05 W; final Seg05.Model m; SegLower(Seg05 W, Seg05.Model m) { this.W = W; this.m = m; }
        public int[] parse(int[] L) { return m.lib.parse(L, 0, L.length, null, -1); }
        public boolean validated(int u) { return m.lib.active.get(u); }
        public int length(int u) { return m.lib.seq.get(u).length; }
        public Mat unitVector(int u) { return m.leaf(u).detach(); }
        public Mat treeState(int x0, int[] L) { return m.forward(x0, L, 0, L.length, null, -1); }
        /** effet fonctionnel de l'unité (vérité d'exécution, utilisée comme CIBLE d'apprentissage du niveau 2 : l'expérience d'exécution, pas une étiquette du générateur). */
        public int effectOf(int u) { int[] s = m.lib.seq.get(u); return W.exec(0, s, 0, s.length); } }

    final ParamStore ps = new ParamStore(); final AbsNet.HLevel lv; final Linear nextEff, prefState; final Embedding x0e; boolean consistency = false;
    MultiLevel(long seed) { Random r = new Random(seed * 41 + 3); lv = new AbsNet.HLevel(ps, "L2", AbsNet.Group.EXACT, 2, 128, r); nextEff = new Linear(ps, "L2.next", D, 6, r); prefState = new Linear(ps, "L2.state", D, 6, r); x0e = new Embedding(ps, "L2.x0", 6, D, r); }
    static final class Out { Mat C; int[] units; }
    /** entrée du niveau 2 : [x0 ; unités du découpage] ; chaque unité est son propre segment (frontières EXACT à chaque position). */
    Out forward(Lower lo, int x0, int[] L) { int[] u = lo.parse(L); List<Mat> rows = new ArrayList<>(); rows.add(AbsNet.lnc(x0e.lookup(x0))); for (int v : u) rows.add(lo.unitVector(v)); Mat U = Ops.concatRows(rows);
        boolean[] ends = new boolean[U.r]; Arrays.fill(ends, true); AbsNet.HLevel.Out o = lv.fwd(U, AbsNet.Group.EXACT, ends, 1, 0, null, -1, null); Out r = new Out(); r.C = o.C; r.units = u; return r; }
    /** objectif prédictif propre au niveau 2 : à chaque position t, prédire l'état du préfixe (x0 ∘ unités ≤ t) et l'effet de l'unité suivante ; cohérence optionnelle avec TREE. */
    Mat loss(Lower lo, Seg05 W, int x0, int[] L) { Out o = forward(lo, x0, L); int n = o.units.length; int[] st = new int[n + 1], nx = new int[n]; int s = x0; st[0] = s;
        int[] us = o.units; int off = 0; for (int k = 0; k < n; k++) { int len = lo.length(us[k]); s = W.exec(s, L, off, off + len); off += len; st[k + 1] = s; nx[k] = lo.effectOf(us[k]); }
        Mat l = Ops.crossEntropyRows(prefState.forward(o.C), st); if (n > 0) l = Ops.add(l, Ops.crossEntropyRows(nextEff.forward(Ops.sliceRows(o.C, 0, n)), nx));
        if (consistency) { Mat tree = lo.treeState(x0, L).detach(); l = Ops.add(l, Ops.scale(Ops.sumAll(Ops.mul(Ops.sub(Ops.sliceRows(o.C, n, n + 1), tree), Ops.sub(Ops.sliceRows(o.C, n, n + 1), tree))), 0.1)); } return l; }
    int predictState(Lower lo, int x0, int[] L) { Tape.reset(); Out o = forward(lo, x0, L); Mat lg = prefState.forward(Ops.sliceRows(o.C, o.units.length, o.units.length + 1)); int b = 0; for (int j = 1; j < 6; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; return b; }
    /** accord niveau 2 (autorégressif) / TREE (récursif) sur l'état final, et exactitude de chacun. */
    double[] agreement(Lower lo, Seg05 W, Seg05.Model m, int N, long seed) { Random r = new Random(seed); int a2 = 0, at = 0, agree = 0; for (int i = 0; i < N; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(r, 0, 1, 4))); int x0 = r.nextInt(6); int tgt = W.exec(x0, L, 0, L.length); int p2 = predictState(lo, x0, L), pt = m.predict(x0, L, 0, L.length, null); if (p2 == tgt) a2++; if (pt == tgt) at++; if (p2 == pt) agree++; } return new double[] { a2 / (double) N, at / (double) N, agree / (double) N }; }
    void train(Lower lo, Seg05 W, int upd, long seed) { Random r = new Random(seed); for (int st = 0; st < upd; st++) { ps.zeroGrad(); for (int b = 0; b < 16; b++) { int[] L = Seg05.letters(W.trainable(W.w.gen(r, 0, 1, 4))); Tape.reset(); Tape.backward(loss(lo, W, r.nextInt(6), L)); } ps.scaleGrad(1.0 / 16); ps.clipGlobalNorm(1.0); ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 50.0)); } }
}
