package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;
import fr.rcrn.world.cest.GoalGenerator.GoalEpisode;

import java.util.*;
import java.util.function.BiConsumer;

/**
 * Métriques INDÉPENDANTES du modèle de la poursuite conditionnée par l'objectif (marchent pour tout {@link CestModel}, entraîné ou non).
 * La trace de référence ne sert qu'à NOTER ; en déroulement libre le modèle ne la voit jamais. Clés (moyennées par {@link ChainEval.Agg}) :
 *
 * Forçage (TF : à chaque pas le contexte est celui de la trace de référence) :
 *   dec      décision CONTINUER/ARRÊTER correcte, tous pas ;  next : pas de calcul (continuer correct) ;  stop : pas final (arrêter correct)
 *   A, B     opérande A / B exact (pas de calcul) ;  branch : l'opérande B appartient à la chaîne de l'objectif ;  op : opération exacte ;  stepExact
 *   tfAll    tous les pas de l'épisode exacts
 * Libre (FREE : le modèle décide seul de continuer ou d'arrêter) :
 *   e2e        réponse finale exacte ;  stopExact : arrêt exact (autant de pas de calcul que la trace, terminé, sans erreur)
 *   premature  arrêt prématuré (terminé avec moins de pas de calcul) ;  overrun : continuation inutile (plus de pas de calcul que nécessaire)
 *   execErr    erreur d'exécution ;  noStop : jamais arrêté (limite de pas atteinte)
 *   aFree, bFree, branchFree, opFree  exactitude des arguments / de la branche / de l'opération aux pas exécutés alignés sur la trace
 *   pathExact  arrêt exact ET tous les arguments exacts
 * Causal (méthode {@link #causal}) : cf.rename.*, cf.perm.*, cf.add.*, cf.remove.*, cf.move.*.
 */
public final class StopMetrics {
    private StopMetrics() { }

    private static String expected(int ref, List<String> resultIds) {
        if (ref == GoldStep.NULL_REF) return "N0";
        return GoldStep.isResult(ref) ? (GoldStep.resultIndex(ref) < resultIds.size() ? resultIds.get(GoldStep.resultIndex(ref)) : "?") : "F" + ref;
    }

    private static boolean inChain(String id, Set<Integer> chain) {
        if (id == null || !id.startsWith("F")) return false;
        try { return chain.contains(Integer.parseInt(id.substring(1))); } catch (NumberFormatException e) { return false; }
    }

    /** Évalue un épisode (forçage puis déroulement libre). */
    public static void episode(CestReasoner rr, GoalEpisode ge, BiConsumer<String, Double> out) {
        CestScenario sc = ge.sc();
        Set<Integer> chain = ge.chainFacts();
        // ---------------------------------------------------------------- forçage
        Tape.reset();
        CestReasoner.Episode tf = rr.run(sc, null, CestReasoner.Mode.TF, false);
        boolean all = tf.steps.size() == sc.gold.size();
        for (CestReasoner.StepTrace st : tf.steps) {
            boolean compute = ChainEval.computeStep(st.skillGold);
            boolean decision = ChainEval.computeStep(st.skillPred) == compute;
            out.accept("dec", decision ? 1.0 : 0.0);
            if (compute) {
                out.accept("next", decision ? 1.0 : 0.0);
                out.accept("A", st.aOk ? 1.0 : 0.0);
                out.accept("B", st.bOk ? 1.0 : 0.0);
                out.accept("branch", inChain(st.bId, chain) ? 1.0 : 0.0);
                out.accept("op", st.opOk ? 1.0 : 0.0);
            } else {
                out.accept("stop", decision ? 1.0 : 0.0);
            }
            boolean ex = st.skillOk && st.aOk && st.bOk && st.opOk;
            out.accept("stepExact", ex ? 1.0 : 0.0);
            all &= ex;
        }
        out.accept("tfAll", all ? 1.0 : 0.0);
        // ---------------------------------------------------------------- libre
        Tape.reset();
        CestReasoner.Episode fr = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        int goalSteps = 0;
        for (GoldStep g : sc.gold) if (ChainEval.computeStep(g.skill)) goalSteps++;
        int exec = 0;
        boolean argsOk = true;
        for (int i = 0; i < fr.steps.size(); i++) {
            CestReasoner.StepTrace st = fr.steps.get(i);
            boolean computed = st.executed && ChainEval.computeStep(st.skillPred);
            if (computed) exec++;
            if (i < sc.gold.size() && ChainEval.computeStep(sc.gold.get(i).skill) && computed) {
                GoldStep g = sc.gold.get(i);
                boolean a = st.aId.equals(expected(g.a, fr.resultIds)), b = st.bId.equals(expected(g.b, fr.resultIds)), o = st.opPred.equals(g.op.name());
                out.accept("aFree", a ? 1.0 : 0.0);
                out.accept("bFree", b ? 1.0 : 0.0);
                out.accept("branchFree", inChain(st.bId, chain) ? 1.0 : 0.0);
                out.accept("opFree", o ? 1.0 : 0.0);
                argsOk &= a && b && o;
            }
        }
        boolean finished = fr.finished && !fr.executionError;
        boolean stopExact = finished && exec == goalSteps;
        out.accept("e2e", fr.correct ? 1.0 : 0.0);
        out.accept("stopExact", stopExact ? 1.0 : 0.0);
        out.accept("premature", (fr.finished && !fr.executionError && exec < goalSteps) ? 1.0 : 0.0);
        out.accept("overrun", exec > goalSteps ? 1.0 : 0.0);
        out.accept("execErr", fr.executionError ? 1.0 : 0.0);
        out.accept("noStop", (!fr.finished && !fr.executionError) ? 1.0 : 0.0);
        out.accept("pathExact", (stopExact && argsOk) ? 1.0 : 0.0);
        out.accept("execSteps", (double) exec);
        out.accept("goalSteps", (double) goalSteps);
    }

    // =================================================================================================== dépendance causale aux relations
    private static double bAcc(CestReasoner.Episode ep) {
        int n = 0, ok = 0;
        for (CestReasoner.StepTrace st : ep.steps) if (ChainEval.computeStep(st.skillGold)) { n++; if (st.bOk) ok++; }
        return n == 0 ? Double.NaN : (double) ok / n;
    }

    private static CestReasoner.Episode tf(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        return rr.run(sc, null, CestReasoner.Mode.TF, false);
    }

    private static CestReasoner.Episode free(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        return rr.run(sc, null, CestReasoner.Mode.FREE, false);
    }

    private static int computed(CestReasoner.Episode ep) {
        int n = 0;
        for (CestReasoner.StepTrace st : ep.steps) if (st.executed && ChainEval.computeStep(st.skillPred)) n++;
        return n;
    }

    private static String ans(CestReasoner.Episode ep) { return ep.finished && !ep.executionError && ep.answer != null ? ep.answer.toString() : "ERREUR"; }

    /**
     * Contrefactuels (la trace est recalculée par l'exécuteur, jamais par le modèle) :
     *  cf.rename.agree / cf.rename.e2e : identités NEW inédites -> mêmes décisions (A|B|op|compétence) en forçage ; réponse juste en libre (invariance attendue)
     *  cf.perm.followNew : B exact par rapport à la NOUVELLE trace après permutation des relations (forçage) ; cf.perm.agreeOld : accord des B avec l'ANCIENNE trace
     *     (faible = dépendance causale) ; cf.perm.e2eNew : réponse libre juste ; cf.perm.oldAns : la réponse libre est celle de l'ancienne trace (seulement si les deux réponses diffèrent)
     *  cf.add.agree : ajout de concepts sans relation -> même réponse et même nombre de pas
     *  cf.remove.stop / cf.remove.stop.kK : relation essentielle supprimée à la position K -> arrêt à la rupture (K pas exactement, réponse = résultat partiel) ; cf.remove.overrun : continue au-delà
     *  cf.move.agree : branche concurrente re-câblée -> mêmes décisions en forçage ET même réponse libre
     */
    public static void causal(CestReasoner rr, GoalEpisode ge, BiConsumer<String, Double> out) {
        CestScenario sc = ge.sc();
        long seed = 17 + sc.facts.size() * 31L + sc.follows.size();
        List<String> orig = ChainEval.decisions(rr, sc, null);
        CestReasoner.Episode origFree = null;
        CestScenario c1 = GoalCounterfactuals.renameToNew(sc);
        if (c1 != null) {
            out.accept("cf.rename.agree", ChainEval.decisions(rr, c1, null).equals(orig) ? 1.0 : 0.0);
            out.accept("cf.rename.e2e", free(rr, c1).correct ? 1.0 : 0.0);
        }
        CestScenario c2 = GoalCounterfactuals.permuteRelations(sc);
        if (c2 != null) {
            List<String> d2 = ChainEval.decisions(rr, c2, null);
            int same = 0, nb = 0;
            for (int i = 0; i < Math.min(d2.size(), orig.size()) && i < c2.gold.size() - 1; i++) {
                nb++;
                if (d2.get(i).split("\\|")[2].equals(orig.get(i).split("\\|")[2])) same++;
            }
            if (nb > 0) out.accept("cf.perm.agreeOld", (double) same / nb);
            double fb = bAcc(tf(rr, c2));
            if (!Double.isNaN(fb)) out.accept("cf.perm.followNew", fb);
            CestReasoner.Episode f2 = free(rr, c2);
            out.accept("cf.perm.e2eNew", f2.correct ? 1.0 : 0.0);
            if (!c2.answer.equals(sc.answer)) out.accept("cf.perm.oldAns", ans(f2).equals(sc.answer.toString()) ? 1.0 : 0.0);
        }
        CestScenario c3 = GoalCounterfactuals.addUnrelatedConcepts(sc, 2, seed);
        if (c3 != null) {
            origFree = free(rr, sc);
            CestReasoner.Episode f3 = free(rr, c3);
            out.accept("cf.add.agree", (ans(f3).equals(ans(origFree)) && computed(f3) == computed(origFree)) ? 1.0 : 0.0);
        }
        for (int k = 1; k < ge.length(); k++) {
            CestScenario c4 = GoalCounterfactuals.removeEssential(sc, k);
            if (c4 == null) continue;
            CestReasoner.Episode f4 = free(rr, c4);
            boolean stop = f4.finished && !f4.executionError && computed(f4) == k && f4.correct;
            out.accept("cf.remove.stop", stop ? 1.0 : 0.0);
            out.accept("cf.remove.stop.k" + k, stop ? 1.0 : 0.0);
            out.accept("cf.remove.overrun", computed(f4) > k ? 1.0 : 0.0);
        }
        CestScenario c5 = GoalCounterfactuals.moveCompetingBranch(sc, seed);
        if (c5 != null) {
            if (origFree == null) origFree = free(rr, sc);
            boolean dec = ChainEval.decisions(rr, c5, null).equals(orig);
            boolean sameAns = ans(free(rr, c5)).equals(ans(origFree));
            out.accept("cf.move.agree", (dec && sameAns) ? 1.0 : 0.0);
        }
    }

    /** Évalue une liste d'épisodes (même cellule) pour un modèle ; {@code withCausal} ajoute les contrefactuels. */
    public static ChainEval.Agg run(CestModel m, List<GoalEpisode> eps, boolean withCausal) {
        CestReasoner rr = new CestReasoner(m);
        ChainEval.Agg a = new ChainEval.Agg();
        for (GoalEpisode ge : eps) {
            episode(rr, ge, a::add);
            if (withCausal) causal(rr, ge, a::add);
        }
        Tape.reset();
        return a;
    }
}
