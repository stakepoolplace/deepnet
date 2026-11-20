package fr.rcrn.diagnostics;

import fr.rcrn.neural.CestModel;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.CestScenario;

import java.util.*;

/**
 * Évaluation SÉPARÉE des étages du raisonnement (forçage par la trace de référence : chaque étage est mesuré sans être pollué par les erreurs des autres) :
 *  1. extraction des arguments      : pointeur A / pointeur B désignent les opérandes de référence ;
 *  2. reconnaissance de la structure : compétence choisie (calcul / lecture = « faut-il encore calculer ? ») ; en libre : nombre de pas correct ;
 *  3. sélection de l'opération       : l'opération choisie, À OPÉRANDES DE RÉFÉRENCE DONNÉS ;
 *  4. calcul                          : exécuteur déterministe avec compétence/opération/opérandes de référence ;
 *  + bout-en-bout en déroulement libre.
 */
public final class Stages {
    public int episodes, steps, skillOk, aOk, bOk, opSteps, opOk, computeOk, freeOk, freeStepsOk;
    public final int[][] byStep = new int[6][5];   // [indice du pas][n, skill, A, B, op]

    public double skill() { return r(skillOk, steps); }
    public double ptrA() { return r(aOk, steps); }
    public double ptrB() { return r(bOk, steps); }
    public double op() { return r(opOk, opSteps); }
    public double compute() { return r(computeOk, episodes); }
    public double free() { return r(freeOk, episodes); }
    public double stepCount() { return r(freeStepsOk, episodes); }
    public double stepAcc(int t, int k) { return byStep[t][0] == 0 ? Double.NaN : (double) byStep[t][k] / byStep[t][0]; }
    private static double r(int a, int b) { return b == 0 ? Double.NaN : (double) a / b; }

    public static Stages run(CestModel m, List<CestScenario> eps, Set<String> zeroBlocks) { return run(m, eps, zeroBlocks, null); }

    /** @param ontology ontologie fournie au moteur de zoom (null = standard) ; sans effet pour les variantes sans zoom */
    public static Stages run(CestModel m, List<CestScenario> eps, Set<String> zeroBlocks, fr.rcrn.world.cest.CestOntology ontology) { return run(m, eps, zeroBlocks, ontology, Set.of()); }

    public static Stages run(CestModel m, List<CestScenario> eps, Set<String> zeroBlocks, fr.rcrn.world.cest.CestOntology ontology, Set<String> unfamiliar) {
        CestReasoner rr = new CestReasoner(m);
        rr.setUnfamiliar(unfamiliar);
        if (ontology != null) rr.ontology = ontology;
        rr.diagZero = zeroBlocks;
        Stages s = new Stages();
        for (CestScenario sc : eps) {
            s.episodes++;
            Tape.reset();
            CestReasoner.Episode tf = rr.run(sc, null, CestReasoner.Mode.TF, false);
            if (tf.correct) s.computeOk++;
            int t = 0;
            for (CestReasoner.StepTrace st : tf.steps) {
                s.steps++;
                if (st.skillOk) s.skillOk++;
                if (st.aOk) s.aOk++;
                if (st.bOk) s.bOk++;
                boolean needsOp = st.opGold != null && !st.opGold.equals("NONE");
                if (needsOp) { s.opSteps++; if (st.opOk) s.opOk++; }
                int[] b = s.byStep[Math.min(t, 5)];
                b[0]++;
                if (st.skillOk) b[1]++;
                if (st.aOk) b[2]++;
                if (st.bOk) b[3]++;
                if (st.opOk) b[4]++;
                t++;
            }
            Tape.reset();
            CestReasoner.Episode fr = rr.run(sc, null, CestReasoner.Mode.FREE, false);
            if (fr.correct) s.freeOk++;
            if (fr.steps.size() == sc.gold.size()) s.freeStepsOk++;
        }
        Tape.reset();
        return s;
    }
}
