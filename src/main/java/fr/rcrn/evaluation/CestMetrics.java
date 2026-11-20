package fr.rcrn.evaluation;

import fr.rcrn.neural.CestModel;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.CestScenario;
import fr.rcrn.world.cest.CestSession;

import java.util.*;

/**
 * Métriques CEST, définies de façon OPÉRATIONNELLE :
 *  end_to_end_reasoning_accuracy   : déroulement LIBRE, réponse finale exacte (valeur typée ou nœud désigné) ;
 *  skill_activation_accuracy       : à chaque pas (états de la trace de référence), la compétence prédite = compétence de référence ;
 *  operation_selection_accuracy    : idem pour l'opération, sur les pas qui exigent une opération ;
 *  operand_selection_accuracy      : idem, les DEUX opérandes désignés sont ceux de la trace de référence ;
 *  contextual_attention_relevance  : masse d'attention (moyenne des deux pointeurs) placée sur les opérandes de référence ;
 *  context_emergence_accuracy      : épisodes réussis ET ayant construit au moins un nœud contextuel (fonctionnel, pas de nom attendu) ;
 *  context_composition_accuracy    : épisodes à >= 2 pas réussis dont un contexte a été composé à partir d'un contexte réifié antérieur ;
 *  context_return_accuracy         : épisodes imbriqués réussis, retour à la racine de la pile, tous les résultats conservés ;
 *  context_reuse_accuracy          : épisodes de TEST de session de convention réussis (contexte construit dans la démonstration).
 */
public final class CestMetrics {
    private CestMetrics() { }

    public static final class Result {
        public int episodes, correct, finished, errors, ctxEpisodes, ctxCorrect, compositionEligible, compositionCorrect, nestedN, nestedReturn;
        public int tfSteps, skillOk, opSteps, opOk, bothOperandsOk;
        public double massWithCtx, massAblated;
        public int massN;
        public double steps, contextNodes, graphNodes, inferMillis;
        public int convTests, convCorrect, convOpOk;
        public final Map<String, int[]> byFamily = new LinkedHashMap<>();   // famille -> {réussis, total}
        public final List<Boolean> flags = new ArrayList<>();               // réussite de chaque épisode (ordre des sessions)
        public final Map<String, int[]> skillByFamily = new LinkedHashMap<>();
        public final Map<String, int[]> operandByFamily = new LinkedHashMap<>();   // {A et B corrects, pas}
        public final Map<String, int[]> opByFamily = new LinkedHashMap<>();       // {op correct, pas}

        public double rate(int a, int b) { return b == 0 ? Double.NaN : (double) a / b; }
        public double endToEnd() { return rate(correct, episodes); }
        public double skillAccuracy() { return rate(skillOk, tfSteps); }
        public double operationAccuracy() { return rate(opOk, opSteps); }
        public double operandAccuracy() { return rate(bothOperandsOk, tfSteps); }
        public double attentionRelevance() { return massN == 0 ? Double.NaN : massWithCtx / massN; }
        public double attentionRelevanceAblated() { return massN == 0 ? Double.NaN : massAblated / massN; }
        public double contextEmergence() { return rate(ctxCorrect, episodes); }
        public double contextComposition() { return rate(compositionCorrect, compositionEligible); }
        public double contextReturn() { return rate(nestedReturn, nestedN); }
        public double contextReuse() { return rate(convCorrect, convTests); }
        public double family(String f) { int[] c = byFamily.get(f); return c == null ? Double.NaN : (double) c[0] / c[1]; }
        public double operandFamily(String f) { int[] c = operandByFamily.get(f); return c == null ? Double.NaN : (double) c[0] / c[1]; }
        public double opFamily(String f) { int[] c = opByFamily.get(f); return c == null ? Double.NaN : (double) c[0] / c[1]; }
        public double skillFamily(String f) { int[] c = skillByFamily.get(f); return c == null ? Double.NaN : (double) c[0] / c[1]; }
    }

    /**
     * @param useMemory  la mémoire de contextes est active (variante D uniquement ; sans effet pour les autres)
     * @param diagnostics calcule aussi les mesures de forçage par la trace de référence (plus lent)
     */
    public static Result evaluate(CestModel model, List<CestSession> sessions, boolean useMemory, boolean diagnostics) {
        CestReasoner rr = new CestReasoner(model);
        Result r = new Result();
        long t0 = System.nanoTime();
        double steps = 0, ctxNodes = 0, nodes = 0;
        Runtime rt = Runtime.getRuntime();
        for (CestSession s : sessions) {
            Tape.reset();
            List<CestReasoner.Episode> free = rr.runSession(s, CestReasoner.Mode.FREE, useMemory, false);
            for (int i = 0; i < free.size(); i++) {
                CestScenario sc = s.episodes.get(i);
                CestReasoner.Episode e = free.get(i);
                r.episodes++;
                if (e.correct) r.correct++;
                r.flags.add(e.correct);
                if (e.finished) r.finished++;
                if (e.executionError) r.errors++;
                int[] f = r.byFamily.computeIfAbsent(sc.family, k -> new int[2]);
                f[1]++;
                if (e.correct) f[0]++;
                if (e.contextNodes > 0) { r.ctxEpisodes++; if (e.correct) r.ctxCorrect++; }
                if (sc.depth >= 2 || sc.gold.size() >= 3) {
                    r.compositionEligible++;
                    if (e.correct && e.composedFromContext) r.compositionCorrect++;
                }
                if (sc.family.equals("NESTED")) { r.nestedN++; if (e.correct && e.returnedToRoot && e.resultsPreserved) r.nestedReturn++; }
                if (sc.family.equals("CONV_TEST")) { r.convTests++; if (e.correct) r.convCorrect++; }
                steps += e.steps.size();
                ctxNodes += e.contextNodes;
                nodes += e.graph.nodeCount();
            }
            if (diagnostics) {
                Tape.reset();
                List<CestReasoner.Episode> tf = rr.runSession(s, CestReasoner.Mode.TF, useMemory, false);
                for (int i = 0; i < tf.size(); i++) {
                    CestScenario sc = s.episodes.get(i);
                    for (CestReasoner.StepTrace st : tf.get(i).steps) {
                        r.tfSteps++;
                        if (st.skillOk) r.skillOk++;
                        int[] sf = r.skillByFamily.computeIfAbsent(sc.family, k -> new int[2]);
                        sf[1]++;
                        if (st.skillOk) sf[0]++;
                        if (st.opGold != null && !st.opGold.equals("NONE")) { r.opSteps++; if (st.opOk) r.opOk++; }
                        if (st.aOk && st.bOk) r.bothOperandsOk++;
                        int[] of = r.operandByFamily.computeIfAbsent(sc.family, k -> new int[2]);
                        of[1]++;
                        if (st.aOk && st.bOk) of[0]++;
                        int[] pf = r.opByFamily.computeIfAbsent(sc.family, k -> new int[2]);
                        pf[1]++;
                        if (st.opOk) pf[0]++;
                        r.massWithCtx += (st.massGoldA + st.massGoldB) / 2;
                        r.massN++;
                    }
                }
                Tape.reset();
                List<CestReasoner.Episode> ab = rr.runSession(s, CestReasoner.Mode.TF, useMemory, true);
                for (CestReasoner.Episode e : ab) for (CestReasoner.StepTrace st : e.steps) r.massAblated += (st.massGoldA + st.massGoldB) / 2;
            }
        }
        Tape.reset();
        r.steps = steps / Math.max(1, r.episodes);
        r.contextNodes = ctxNodes / Math.max(1, r.episodes);
        r.graphNodes = nodes / Math.max(1, r.episodes);
        r.inferMillis = (System.nanoTime() - t0) / 1e6 / Math.max(1, r.episodes);
        return r;
    }
}
