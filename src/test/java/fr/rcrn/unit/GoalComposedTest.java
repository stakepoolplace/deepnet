package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Variante D = attention conditionnée par l'objectif (B) + sélection conjointe NEXT/STOP (C), composées : gradients exacts, cohérence, format des paramètres. */
public class GoalComposedTest {
    private static CestModel model(boolean ga, boolean js) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 77;
        c.zoom = true; c.recursive = true; c.activeSet = true;
        c.goalAttention = ga; c.jointStop = js;
        return new CestModel(c);
    }

    @Test
    public void parameterCountsAreAdditiveAndExistingParametersAreUnchanged() {
        long base = model(false, false).parameterCount(), b = model(true, false).parameterCount(), c = model(false, true).parameterCount(), d = model(true, true).parameterCount();
        assertEquals(base + (b - base) + (c - base), d, "les paramètres de B et de C s'ajoutent sans interaction");
        // les paramètres communs ont la même valeur initiale quelle que soit la variante (tirages antérieurs inchangés)
        CestModel m0 = model(false, false), m3 = model(true, true);
        for (int i = 0; i < m0.ps.all().size(); i++) assertArrayEquals(m0.ps.all().get(i).v, m3.ps.all().get(i).v, 0.0, "init identique : " + m0.ps.all().get(i).name);
    }

    @Test
    public void composedVariantHasExactGradientsAndConsistentJointDecisions() {
        CestModel m = model(true, true);
        CestReasoner rr = new CestReasoner(m);
        CestGenerator g = new CestGenerator(5);
        CestSession s = CestSession.single(g.chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.TEMP_NATIVE, 2)));
        double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
        assertTrue(e < 1e-4, "gradients de D : " + e);
        // en D, ni les comptes globaux (summary.*) ni le module de pooling classique ne reçoivent de gradient
        m.ps.zeroGrad();
        Tape.reset();
        Tape.backward(CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)));
        double summary = 0, rel = 0, js = 0;
        for (Param p : m.ps.all()) { double a = 0; for (double x : p.g) a += Math.abs(x); if (p.name.startsWith("summary")) summary += a; if (p.name.startsWith("focus.rel")) rel += a; if (p.name.startsWith("js.")) js += a; }
        assertEquals(0.0, summary, 0.0, "aucun compte global lu");
        assertTrue(rel > 0 && js > 0, "les deux mécanismes reçoivent du gradient");
        // déroulement libre : jamais d'exception, jamais de trace de référence lue
        for (int i = 0; i < 6; i++) {
            CestScenario sc = g.chainFamily(RecursiveTests2.spec(i));
            Tape.reset();
            CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
            assertNotNull(ep.steps);
        }
    }

    /** Petite aide locale (évite une dépendance au banc d'essai). */
    static final class RecursiveTests2 {
        static CestGenerator.ChainSpec spec(int i) {
            CestGenerator.Dom d = i % 2 == 0 ? CestGenerator.Dom.PHYS : CestGenerator.Dom.TEMP_NATIVE;
            return new CestGenerator.ChainSpec(d, 1 + i % 3, i % 2, 0, i % 3 == 2 ? 2 : 0, 0, false);
        }
    }
}
