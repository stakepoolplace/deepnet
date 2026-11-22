package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.env.*;

import java.io.PrintWriter;
import java.util.*;
import java.util.concurrent.*;

/**
 * D2 : qualite reelle de la tete `hypo` sur TOUTES les START(i,m) candidates (masque bien forme) des etats visites par la politique,
 * contre la verite de l'executeur (startRejection == null). Usage : HypoMain version(2|2b) seedFrom seedTo.
 * Sorties : results/d2_candidates_<v>.csv.gz (une ligne par candidat), results/d2_states_<v>.csv (une ligne par decision).
 */
public final class HypoMain {
    public static void main(String[] a) throws Exception {
        String ver = a[0]; int s0 = Integer.parseInt(a[1]), s1 = Integer.parseInt(a[2]);
        Map<String, List<Instance>> sets = DiagIO.sets();
        try (PrintWriter c = DiagIO.gz(DiagIO.OUT.resolve("d2_candidates_" + ver + ".csv.gz")); PrintWriter d = DiagIO.txt(DiagIO.OUT.resolve("d2_decisions_" + ver + ".csv"))) {
            c.println("version;jeu;seed;instance;t;n;i;m;hypo_logit;ready;chosen_start");
            d.println("version;jeu;seed;instance;t;n;nStartCand;nReady;top1_hypo_ready;chosen_op;chosen_start_ready;chosen_is_top1_hypo");
            for (String set : List.of("VAL_ID", "VAL_CAL")) for (int s = s0; s <= s1; s++) {
                DiagNet net = DiagIO.model(ver, Arm.FULL, s);
                long t0 = System.currentTimeMillis();
                ExecutorService ex = Executors.newFixedThreadPool(3);
                List<Future<List<String>[]>> fs = new ArrayList<>();
                final int seed = s;
                for (Instance in : sets.get(set)) fs.add(ex.submit(() -> episode(ver, set, seed, net, in)));
                for (var f : fs) { var r = f.get(); r[0].forEach(c::println); r[1].forEach(d::println); }
                ex.shutdown();
                System.out.printf("D2 v%s %s s%d (%d s)%n", ver, set, s, (System.currentTimeMillis() - t0) / 1000);
            }
        }
    }

    @SuppressWarnings("unchecked")
    static List<String>[] episode(String ver, String set, int seed, DiagNet net, Instance in) {
        List<String> cand = new ArrayList<>(), dec = new ArrayList<>();
        final Statement st = in.statement(); final int n = st.tasks().size();
        PolicyAgent ag = new PolicyAgent(net, "POL", (full, step, out, chosen) -> {
            ExecState cur = ExecState.fromView(st, full.state());
            int nc = 0, nr = 0; int top = -1; double topScore = Double.NEGATIVE_INFINITY; boolean topReady = false;
            List<int[]> list = new ArrayList<>();
            for (int i = 0; i < n; i++) for (int m = 0; m < st.tasks().get(i).modes().size(); m++) {
                int j = 1 + 2 * i + m;
                if (!step.valid[j]) continue;
                boolean ready = cur.startRejection(i, m) == null;
                double sc = out.hypoLogits[2 * i + m];
                nc++; if (ready) nr++;
                if (sc > topScore) { topScore = sc; top = j; topReady = ready; }
                cand.add(String.format(Locale.ROOT, "%s;%s;%d;%s;%d;%d;%d;%d;%.5f;%d;%d", ver, set, seed, in.id, full.time, n, i, m, sc, ready ? 1 : 0, j == chosen ? 1 : 0));
            }
            boolean chosenStart = chosen >= 1 && chosen < 1 + 2 * n;
            boolean chosenReady = chosenStart && cur.startRejection((chosen - 1) / 2, (chosen - 1) % 2) == null;
            if (nc > 0) dec.add(String.format(Locale.ROOT, "%s;%s;%d;%s;%d;%d;%d;%d;%d;%s;%d;%d", ver, set, seed, in.id, full.time, n, nc, nr, topReady ? 1 : 0,
                    chosen == 0 ? "WAIT" : chosenStart ? "START" : "ABORT", chosenStart ? (chosenReady ? 1 : 0) : -1, chosenStart && chosen == top ? 1 : 0));
            return -1;
        });
        Episode.run(in.scenario, in.id, ag, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return new List[] { cand, dec };
    }
}
