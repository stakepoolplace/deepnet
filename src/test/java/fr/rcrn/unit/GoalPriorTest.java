package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Drapeaux de la suite (a priori dur, compteur d'atteignabilité), validation structurelle, statistiques de sélection. */
public class GoalPriorTest {
    private static CestModel model(double relEps, double focusEps, boolean reach, boolean ga) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 88;
        c.zoom = true; c.recursive = true; c.activeSet = true;
        c.goalAttention = ga; c.relEps = relEps; c.focusEps = focusEps; c.reachCount = reach;
        return new CestModel(c);
    }

    @Test
    public void epsilonsAreConstantsNotParametersAndDefaultsKeepHistoricalBehaviour() {
        assertEquals(model(1e-3, 1e-3, false, true).parameterCount(), model(1e-9, 1e-9, false, true).parameterCount(), "ε n'ajoute aucun paramètre");
        CestConfig c = new CestConfig();
        assertEquals(1e-3, c.relEps, 0.0);
        assertEquals(1e-3, c.focusEps, 0.0);
        assertFalse(c.reachCount);
        CestConfig k = c.copy();
        k.relEps = 1e-9; k.reachCount = true;
        assertEquals(1e-9, k.copy().relEps, 0.0);
        assertTrue(k.copy().reachCount);
        // mêmes poids initiaux quel que soit ε (les tirages ne changent pas)
        CestModel m1 = model(1e-3, 1e-3, false, true), m2 = model(1e-9, 1e-9, false, true);
        for (int i = 0; i < m1.ps.all().size(); i++) assertArrayEquals(m1.ps.all().get(i).v, m2.ps.all().get(i).v, 0.0);
    }

    @Test
    public void hardPriorBoundsTheInfluenceOfUnreachableNodesAtTheAttentionLevel() {
        // propriété EXACTE du module : avec requête et clés nulles, rapport de poids (inatteignable / atteignable) = ((rho0+eps)/(rho1+eps))^beta
        for (double eps : new double[] { 1e-3, 1e-9 }) {
            ParamStore ps = new ParamStore();
            fr.rcrn.focus.FocusAttention att = new fr.rcrn.focus.FocusAttention(ps, "a", 8, eps, new Random(1));
            for (Param p : ps.all()) if (p.name.endsWith(".wq") || p.name.endsWith(".wk")) java.util.Arrays.fill(p.v, 0.0);
            Mat K = new Mat(2, 8);
            for (int i = 0; i < K.v.length; i++) K.v[i] = Math.sin(i + 1.0);
            Mat rho = Mat.row(0.5, 0.0);                                  // nœud 0 atteignable, nœud 1 hors de portée
            Mat w = att.forward(new Mat(1, 8), K, rho, null).weights;
            double ratio = w.v[1] / w.v[0];
            assertEquals(Math.pow(eps / (0.5 + eps), att.beta()), ratio, 1e-12);
            assertTrue(eps > 1e-6 || ratio < 1e-8, "a priori dur : influence résiduelle négligeable");
        }
        // caractérisation (non une exigence) : sur le modèle complet, durcir la seule lecture de l'objectif ne réduit pas, à poids aléatoires, l'influence des distracteurs sur `pooled`
        CestGenerator g = new CestGenerator(3);
        CestScenario clean = g.chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.PHYS, 2));
        CestScenario withDistractors = g.chainFamily(new CestGenerator.ChainSpec(CestGenerator.Dom.PHYS, 2, 3, 0, 0, 0, false));
        double[] drift = new double[3];
        double[][] cfg = { { 1e-3, 1e-3 }, { 1e-9, 1e-3 }, { 1e-9, 1e-9 } };
        for (int c = 0; c < 3; c++) {
            CestModel base = model(1e-3, 1e-3, false, true), h = model(cfg[c][0], cfg[c][1], false, true);
            for (int i = 0; i < base.ps.all().size(); i++) System.arraycopy(base.ps.all().get(i).v, 0, h.ps.all().get(i).v, 0, base.ps.all().get(i).v.length);
            CestReasoner rr = new CestReasoner(h);
            Tape.reset();
            rr.run(clean, null, CestReasoner.Mode.TF, false);
            double[] p0 = rr.firstPooled.v.clone();
            Tape.reset();
            rr.run(withDistractors, null, CestReasoner.Mode.TF, false);
            double d = 0, n = 0;
            for (int i = 0; i < p0.length; i++) { d += (p0[i] - rr.firstPooled.v[i]) * (p0[i] - rr.firstPooled.v[i]); n += p0[i] * p0[i]; }
            drift[c] = Math.sqrt(d / (n + 1e-12));
        }
        System.out.println("GOALPRIOR dérive relative de pooled (distracteurs) : eps=(1e-3,1e-3) " + drift[0] + " ; (1e-9,1e-3) " + drift[1] + " ; (1e-9,1e-9) " + drift[2]);
        for (double x : drift) assertTrue(Double.isFinite(x));
    }

    @Test
    public void reachCountIgnoresModifiersThatAreNotReachableFromTheAccumulator() {
        CestModel m = model(1e-3, 1e-3, true, false);
        CestGenerator g = new CestGenerator(9);
        // le compteur d'atteignabilité rend la décision indépendante du NOMBRE de modificateurs hors de portée
        CestScenario base = g.chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.TEMP_NATIVE, 2));
        CestScenario noisy = Counterfactuals.addUnrelated(base, 3, 4);
        CestReasoner rr = new CestReasoner(m);
        assertEquals(ChainEval.decisions(rr, base, null), ChainEval.decisions(rr, noisy, null), "faits sans relation : décisions identiques avec le compteur d'atteignabilité");
        CestScenario competing = g.chainFamily(new CestGenerator.ChainSpec(CestGenerator.Dom.TEMP_NATIVE, 2, 0, 0, 2, 0, false));
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(m).run(competing, null, CestReasoner.Mode.TF, false);
        assertNotNull(ep.steps);
        // gradients exacts avec le drapeau
        CestSession s = CestSession.single(base);
        double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(new CestReasoner(m).runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
        assertTrue(e < 1e-4, "gradients (reachCount) : " + e);
    }

    @Test
    public void structuralValidationIsDisjointFromTestAndTrainingAndDeterministic() {
        List<CestScenario> v1 = SeedSelection.validationSet(6), v2 = SeedSelection.validationSet(6);
        assertEquals(v1.size(), v2.size());
        assertTrue(v1.size() >= 60);
        Set<String> taken = new HashSet<>(GoalGenerator.existingSignatures());
        for (List<GoalGenerator.GoalEpisode> l : GoalGenerator.build(List.of(GoalGenerator.Cond.STD), 20).values()) for (GoalGenerator.GoalEpisode e : l) taken.add(GoalGenerator.signature(e.sc()));
        for (int i = 0; i < v1.size(); i++) {
            assertEquals(GoalGenerator.signature(v1.get(i)), GoalGenerator.signature(v2.get(i)), "reproductible");
            assertFalse(taken.contains(GoalGenerator.signature(v1.get(i))), "épisode de validation présent dans le test ou l'entraînement");
        }
        assertTrue(SeedSelection.VAL_BASE > GoalGenerator.BASE_SEED + 1000, "plage de graines de validation distincte de celle du test");
        // le test ne recoupe pas non plus les corpus d'entraînement des graines 4 à 10
        Set<String> trainBig = new HashSet<>();
        for (long seed = 4; seed <= 10; seed++) for (CestSession s : new CestData(seed, 500, CestData.Regime.PHYSICAL_ONLY).train) for (CestScenario e : s.episodes) trainBig.add(GoalGenerator.signature(e));
        for (List<GoalGenerator.GoalEpisode> l : GoalGenerator.build(List.of(GoalGenerator.Cond.STD), 20).values()) for (GoalGenerator.GoalEpisode e : l) assertFalse(trainBig.contains(GoalGenerator.signature(e.sc())), "test présent dans l'entraînement d'une graine 4..10");
    }

    @Test
    public void statisticsAreCorrect() {
        double[] w = SeedSelection.wilson(8, 10);
        assertTrue(w[0] > 0.48 && w[0] < 0.50 && w[1] > 0.94 && w[1] < 0.96, Arrays.toString(w));
        assertEquals(1.0, SeedSelection.spearman(new double[] { 1, 2, 3, 4 }, new double[] { 10, 20, 30, 40 }), 1e-12);
        assertEquals(-1.0, SeedSelection.spearman(new double[] { 1, 2, 3, 4 }, new double[] { 4, 3, 2, 1 }), 1e-12);
        assertEquals(0.0, SeedSelection.wilson(0, 0)[0], 0.0);
    }
}
