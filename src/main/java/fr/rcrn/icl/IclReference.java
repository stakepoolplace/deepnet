package fr.rcrn.icl;

import java.util.*;

/** Références non neuronales sur les MÊMES 200 instances d'évaluation qu'IclTool.eval : expert (privilégié), politique aléatoire, apprenant adaptatif scripté (courbe de réussite par tentative). Ajouté après gel (nouveau fichier ; IclTool inchangé). */
public final class IclReference {
    public static void main(String[] a) {
        Random rt = new Random(987654); List<MacroWorld> inst = new ArrayList<>(); List<Integer> fams = new ArrayList<>();
        for (int i = 0; i < 120; i++) { int f = i % 3; inst.add(MacroWorld.sample(f, rt)); fams.add(f); } for (int i = 0; i < 40; i++) { inst.add(MacroWorld.sample(MacroWorld.F4, rt)); fams.add(MacroWorld.F4); } for (int i = 0; i < 40; i++) { inst.add(MacroWorld.sample(MacroWorld.F12, rt)); fams.add(MacroWorld.F12); }
        String[] grp = { "F1–F3", "F4", "F12" }; int NA = 6;
        double[][] learner = new double[3][NA]; double[] expert = new double[3], rnd = new double[3]; int[] n = new int[3];
        for (int i = 0; i < inst.size(); i++) {
            MacroWorld w = inst.get(i); int g = fams.get(i) <= 2 ? 0 : fams.get(i) == MacroWorld.F4 ? 1 : 2; n[g]++;
            Random r = new Random(1000003L * (i + 1)); w.newLayout(r); Random ra = new Random(77L * (i + 1)); IclData.Learner L = new IclData.Learner();
            MacroWorld e = w.cloneState(); expert[g] += IclData.run(e, IclData.expertPlan(e, ra)).ok ? 1 : 0;
            MacroWorld q = w.cloneState(); int ok = 0; for (int t = 0; t < 20; t++) { q.newLayout(ra); ok += IclData.run(q, IclData.randomPlan(q, ra)).ok ? 1 : 0; } rnd[g] += ok / 20.0;
            MacroWorld l = w.cloneState(); Random rl = new Random(5L * (i + 1)); for (int t = 0; t < NA; t++) { l.newLayout(rl); IclData.Ep ep = IclData.run(l, L.plan(l, rl)); L.observe(ep); learner[g][t] += ep.ok ? 1 : 0; }
        }
        for (int g = 0; g < 3; g++) { StringBuilder sb = new StringBuilder(); for (int t = 0; t < NA; t++) sb.append(String.format(" %.3f", learner[g][t] / n[g]));
            System.out.printf("%s (n=%d) : expert %.3f ; politique aléatoire %.3f ; apprenant scripté, succès par tentative 1..%d :%s%n", grp[g], n[g], expert[g] / n[g], rnd[g] / n[g], NA, sb); }
    }
}
