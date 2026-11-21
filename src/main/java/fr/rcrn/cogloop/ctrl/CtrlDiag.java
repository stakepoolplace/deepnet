package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.Needs;
import fr.rcrn.cogloop.env.eval.EvalMain;

import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * MVP 2b, etape 1 : DIAGNOSTIC sur la VALIDATION seulement (VAL_ID, VAL_CAL, VAL_MID = instances de validation de tailles 8-12, graine 5005).
 * Mesure, en execution libre, sur les etats visites par la politique : erreur par pas (action dans l'ensemble du solveur), decomposition
 * operation (start/abort/wait) vs pointeur, demarrages prematures (l'executeur les rejetterait), abandons evitables, progres a l'echeance.
 */
public final class CtrlDiag {
    private CtrlDiag() {}
    static final long LABEL_BUDGET = 20_000;
    static final int CAP = 150;

    static int op(int idx, int n) { return idx == 0 ? 0 : idx < 1 + 2 * n ? 1 : 2; }   // 0 WAIT, 1 START, 2 ABORT

    /** Instances de validation de tailles intermediaires (jamais utilisees pour l'entrainement ni le test). */
    public static List<Instance> valMid(Map<String, List<Instance>> sets, int count) {
        Set<Long> forb = new HashSet<>();
        for (List<Instance> l : sets.values()) for (Instance i : l) forb.add(i.signature);
        Generator.Spec sp = new Generator.Spec(Split.VALIDATION).sizes(8, 12).slack(DataSets.SLACK).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND, Family.INTREE);
        List<Instance> l = new ArrayList<>();
        for (int i = 0; i < count; i++) { Instance in = Generator.generate(sp, 5005L, i, forb); forb.add(in.signature); l.add(in); }
        return l;
    }

    record Ep(String id, int nNeeded, boolean success, int aborts, int rejected, int steps, int labelled, int opOk, int ptrOk, int ok, int startChosen, int startPremature,
              int abortChosen, int abortUnneeded, int waitChosen, int waitWrong, int teacherStart, int teacherAbort, int teacherWait, double progress, int finish, int deadline) {}

    static Ep runOne(CtrlNet net, Instance in) {
        final Statement st = in.statement(); final int n = st.tasks().size();
        final Observation[] cur = new Observation[1];
        final CtrlAgent[] ag = new CtrlAgent[1];
        final int[] c = new int[16]; final double[] prog = {0};
        ag[0] = new CtrlAgent(net, "diag").chooser((step, lg) -> {
            int best = -1;
            for (int j = 0; j < lg.length; j++) if (step.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
            best = Math.max(best, 0);
            StateView v = cur[0].state();
            Set<String> need = Needs.needed(st, v);
            int total = need.size();
            // progres : taches du but encore a faire
            prog[0] = total;
            if (c[0] < CAP) {
                c[0]++;
                Teacher.label(st, v, ag[0].builder(), step, LABEL_BUDGET);
                int o = op(best, n);
                if (o == 1) { c[6]++; if (step.ready != null && step.ready[best - 1] == 0) c[7]++; }
                if (o == 2) { c[8]++; String t = st.tasks().get(best - 1 - 2 * n).id(); if (!need.contains(t)) c[9]++; else if (step.target != null && step.target[best] == 0) c[15]++; }
                if (o == 0) { c[10]++; }
                if (step.target != null) {
                    c[1]++;
                    boolean[] tops = new boolean[3];
                    for (int j = 0; j < step.target.length; j++) if (step.target[j] > 0) tops[op(j, n)] = true;
                    if (tops[1]) c[12]++; if (tops[2]) c[13]++; if (tops[0]) c[14]++;
                    if (tops[o]) c[2]++;
                    if (step.target[best] > 0) { c[3]++; }
                    if (tops[o] && step.target[best] == 0) c[4]++;   // bonne operation, mauvais pointeur
                    if (o == 0 && !tops[0]) c[11]++;
                }
            }
            return best;
        });
        Agent w = new Agent() {
            public String name() { return "diag"; }
            public void begin(Statement s, long seed) { ag[0].begin(s, seed); }
            public Action act(Observation obs) { cur[0] = obs; return ag[0].act(Blind.of(obs)); }
        };
        EpisodeResult r = Episode.run(in.scenario, in.id, w, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return new Ep(in.id, in.nNeeded, r.success(), r.abortActions(), r.rejected(), c[0], c[1], c[2], c[3], c[3], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], prog[0], r.finishTime(), r.deadline());
    }

    public static void main(String[] a) throws Exception {
        List<Arm> arms = CtrlMain.arms(a[0]); int s0 = Integer.parseInt(a[1]), s1 = Integer.parseInt(a[2]);
        String tag = a.length > 3 ? a[3] : "2";
        Map<String, List<Instance>> sets = EvalMainSets.base();
        Map<String, List<Instance>> val = new LinkedHashMap<>();
        val.put("VAL_ID", sets.get("VAL_ID")); val.put("VAL_MID", valMid(sets, 60)); val.put("VAL_CAL", sets.get("VAL_CAL"));
        StringBuilder csv = new StringBuilder("version;jeu;reseau;tranche_nNeeded;episodes;succes;abandons_par_ep;rejets_par_ep;pas_etiquetes;acc_pas;op_ok;pointeur_ok_si_op_ok;demarrages_premat_sur_starts;abandons_non_necessaires_sur_abandons;abandons_necessaires_hors_plan;attentes_alors_que_plan_agit;starts_choisis;aborts_choisis\n");
        for (var e : val.entrySet()) for (int seed = s0; seed <= s1; seed++) for (Arm arm : arms) {
            CtrlNet net = CtrlMain.loadNet(arm, seed);
            ExecutorService ex = Executors.newFixedThreadPool(3);
            List<Future<Ep>> fs = new ArrayList<>();
            for (Instance in : e.getValue()) fs.add(ex.submit(() -> runOne(net, in)));
            List<Ep> eps = new ArrayList<>();
            for (var f : fs) eps.add(f.get());
            ex.shutdown();
            Map<String, List<Ep>> buckets = new LinkedHashMap<>();
            buckets.put("tout", eps);
            for (Ep p : eps) { String b = e.getKey().equals("VAL_CAL") ? (p.nNeeded() <= 16 ? "14-16" : "17-19") : e.getKey().equals("VAL_MID") ? (p.nNeeded() <= 10 ? "8-10" : "11-12") : "4-7"; buckets.computeIfAbsent(b, k -> new ArrayList<>()).add(p); }
            for (var b : buckets.entrySet()) {
                List<Ep> l = b.getValue(); double k = l.size();
                double lab = l.stream().mapToInt(Ep::labelled).sum(), opok = l.stream().mapToInt(Ep::opOk).sum(), ok = l.stream().mapToInt(Ep::ok).sum();
                double st = l.stream().mapToInt(Ep::startChosen).sum(), pre = l.stream().mapToInt(Ep::startPremature).sum(), ab = l.stream().mapToInt(Ep::abortChosen).sum(), abu = l.stream().mapToInt(Ep::abortUnneeded).sum();
                double abn = 0; // abandons de taches necessaires non demandes par le plan : approximation = abort choisi alors que la cible n'est pas ABORT
                double wr = l.stream().mapToInt(Ep::waitWrong).sum();
                csv.append(String.format(Locale.ROOT, "%s;%s;%s_s%d;%s;%d;%.3f;%.1f;%.1f;%.0f;%.3f;%.3f;%.3f;%.3f;%.3f;%.3f;%.0f;%.0f;%.0f%n", tag, e.getKey(), arm, seed, b.getKey(), l.size(),
                        l.stream().filter(Ep::success).count() / k, l.stream().mapToInt(Ep::aborts).sum() / k, l.stream().mapToInt(Ep::rejected).sum() / k, lab, ok / Math.max(1, lab), opok / Math.max(1, lab),
                        (ok) / Math.max(1, opok), pre / Math.max(1, st), abu / Math.max(1, ab), Double.NaN, wr, st, ab));
            }
            System.out.print(csv.substring(csv.lastIndexOf("\n", csv.length() - 2) + 1));
        }
        Files.writeString(CtrlMain.OUT.resolve("diag_" + tag + "_s" + s0 + "-" + s1 + ".csv"), csv.toString());
    }
}
