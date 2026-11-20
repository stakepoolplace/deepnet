package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Évaluation d'un modèle sur des chaînes : exactitude de bout en bout (déroulement libre), exactitude par étape et par composante (forçage par la
 * trace de référence), décision CONTINUER / TERMINER, nombre d'étapes exécutées, arrêts prématurés, continuations inutiles, validité des
 * dépendances (chaque résultat dérive de la paire d'opérandes de référence), erreurs de pointeur. Aucune longueur n'est connue du modèle.
 */
public final class ChainEval {
    /** Accumulateur de moyennes par clé. */
    public static final class Agg {
        final Map<String, double[]> m = new TreeMap<>();
        public void add(String k, double v) { double[] a = m.computeIfAbsent(k, x -> new double[2]); a[0] += v; a[1]++; }
        public double mean(String k) { double[] a = m.get(k); return a == null || a[1] == 0 ? Double.NaN : a[0] / a[1]; }
        public double count(String k) { double[] a = m.get(k); return a == null ? 0 : a[1]; }
        public void into(Map<String, Double> out, String prefix) {
            for (Map.Entry<String, double[]> e : m.entrySet()) { out.put(prefix + "." + e.getKey(), e.getValue()[0] / e.getValue()[1]); out.put(prefix + "." + e.getKey() + ".n", e.getValue()[1]); }
        }
    }

    private static String expected(int ref, List<String> resultIds) {
        if (ref == GoldStep.NULL_REF) return "N0";
        return GoldStep.isResult(ref) ? (GoldStep.resultIndex(ref) < resultIds.size() ? resultIds.get(GoldStep.resultIndex(ref)) : "?") : "F" + ref;
    }

    static boolean computeStep(String skill) { return skill != null && !skill.equals("LOOKUP"); }

    /** Évalue un épisode ; les clés ajoutées à agg portent le préfixe donné. */
    public static void episode(CestReasoner rr, CestScenario sc, Agg agg, String p) { episode(rr, sc, (k, v) -> agg.add(p + "." + k, v)); }

    public static void episode(CestReasoner rr, CestScenario sc, java.util.function.BiConsumer<String, Double> out) {
        // ---- forçage : exactitude par étape et composante, décision CONTINUER/TERMINER par indice d'étape
        Tape.reset();
        CestReasoner.Episode tf = rr.run(sc, null, CestReasoner.Mode.TF, false);
        int t = 0;
        for (CestReasoner.StepTrace st : tf.steps) {
            boolean compute = computeStep(st.skillGold);
            boolean decision = computeStep(st.skillPred) == compute;
            out.accept("decision", decision ? 1.0 : 0.0);
            out.accept("dec.k" + (t + 1), decision ? 1.0 : 0.0);
            out.accept("A", st.aOk ? 1.0 : 0.0);
            out.accept("B", st.bOk ? 1.0 : 0.0);
            if (compute) {
                out.accept("op", st.opOk ? 1.0 : 0.0);
                out.accept("A.k" + (t + 1), st.aOk ? 1.0 : 0.0);
                out.accept("B.k" + (t + 1), st.bOk ? 1.0 : 0.0);
            }
            out.accept("stepExact", (st.skillOk && st.aOk && st.bOk && st.opOk) ? 1.0 : 0.0);
            t++;
        }
        // ---- déroulement libre
        Tape.reset();
        CestReasoner.Episode fr = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        int goalCompute = 0;
        for (GoldStep g : sc.gold) if (computeStep(g.skill)) goalCompute++;
        int exec = 0, depsN = 0, depsOk = 0;
        boolean ptrErr = false;
        for (int i = 0; i < fr.steps.size(); i++) {
            CestReasoner.StepTrace st = fr.steps.get(i);
            if (st.executed && computeStep(st.skillPred)) exec++;
            if (i < sc.gold.size() && computeStep(sc.gold.get(i).skill) && st.executed) {
                GoldStep g = sc.gold.get(i);
                boolean ok = st.aId.equals(expected(g.a, fr.resultIds)) && st.bId.equals(expected(g.b, fr.resultIds));
                depsN++;
                if (ok) depsOk++; else ptrErr = true;
            }
        }
        out.accept("e2e", fr.correct ? 1.0 : 0.0);
        out.accept("stepsExact", exec == goalCompute ? 1.0 : 0.0);
        out.accept("execSteps", (double) exec);
        out.accept("goalSteps", (double) goalCompute);
        out.accept("premature", exec < goalCompute ? 1.0 : 0.0);
        out.accept("unneeded", (exec > goalCompute || fr.executionError) ? 1.0 : 0.0);
        if (depsN > 0) out.accept("deps", (double) depsOk / depsN);
        out.accept("ptrErr", ptrErr ? 1.0 : 0.0);
    }

    public static Agg run(CestModel m, List<CestScenario> eps, String prefix) {
        CestReasoner rr = new CestReasoner(m);
        Agg a = new Agg();
        for (CestScenario sc : eps) episode(rr, sc, (k, v) -> a.add(k, v));          // clés SANS préfixe : le préfixe est ajouté par Agg.into
        Tape.reset();
        return a;
    }

    /** Décisions (compétence|A|B|opération) à chaque pas, sous forçage, avec une intervention éventuelle sur la pensée réifiée. */
    public static List<String> decisions(CestReasoner rr, CestScenario sc, ZoomBinding.Intervention iv) {
        rr.intervention = iv;
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.TF, false);
        List<String> out = new ArrayList<>();
        for (CestReasoner.StepTrace st : ep.steps) out.add(st.skillPred + "|" + st.aId + "|" + st.bId + "|" + st.opPred);
        rr.intervention = null;
        return out;
    }

    /** Exactitude de bout en bout sous intervention. */
    public static boolean freeCorrect(CestReasoner rr, CestScenario sc, ZoomBinding.Intervention iv) {
        rr.intervention = iv;
        Tape.reset();
        boolean ok = rr.run(sc, null, CestReasoner.Mode.FREE, false).correct;
        rr.intervention = null;
        return ok;
    }

    /** Réponse finale du déroulement libre (texte), ou « ERREUR » ; sert aux tests de stabilité de la conclusion. */
    public static String freeAnswer(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        return ep.finished && !ep.executionError && ep.answer != null ? ep.answer.toString() : "ERREUR";
    }

    /** Nombre d'étapes de calcul exécutées en déroulement libre. */
    public static int freeComputeSteps(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        int n = 0;
        for (CestReasoner.StepTrace st : ep.steps) if (st.executed && computeStep(st.skillPred)) n++;
        return n;
    }
}
