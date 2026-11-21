package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * RB éteint (défaut) : comportement STRICTEMENT identique à celui d'avant l'ajout. Références capturées AVANT toute modification du code (commit 29edaed),
 * pour trois configurations : somme de contrôle d'initialisation (ordre des tirages et noms/formes de paramètres), pertes en entraînement, décisions libres.
 */
public class RoleBindingDefaultsTest {

    private static CestConfig cfg(int k) {
        CestConfig c = new CestConfig();
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 3;
        if (k == 0) { c.variant = CestConfig.Variant.C_EMERGENT; c.factored = true; c.slotMask = 0.3; }
        else { c.variant = CestConfig.Variant.A_INITIAL; c.zoom = true; c.recursive = true; c.activeSet = true; c.nameDropout = 0.5; c.goalAttention = (k == 2); }
        return c;
    }

    static final int[] PARAMS = { 21006, 20711, 20912 };
    static final double[] CHK = { 125.61183232800664, 269.9266159992458, 284.4611483275912 };
    static final double[][] LOSS = {
            { 9.843169163407966, 17.023430052943045, 7.936724025792064, 8.122931389238918 },
            { 10.17545210686831, 20.164250282545698, 7.789872542661783, 9.603148466773415 },
            { 10.16026328635103, 20.086297046718546, 7.773468267095628, 9.555967640682104 } };
    static final String[][] DEC = {
            { "COMPARISON/F0/F0/CONV,", "COMPARISON/F1/N0/ADD,", "COMPARISON/F1/N0/MUL,", "COMPARISON/F0/N0/MUL," },
            { "LOOKUP/F2/F2/CMP,", "LOOKUP/F4/F4/CMP,", "LOOKUP/F1/F1/CMP,", "LOOKUP/F2/F2/CMP," },
            { "LOOKUP/F2/F2/CMP,", "LOOKUP/F4/F4/CONV,", "LOOKUP/F1/F1/CMP,", "LOOKUP/F2/F2/CMP," } };

    @Test
    public void testDefaultFlagsAreOff() {
        CestConfig c = new CestConfig();
        assertFalse(c.roleBinding);
        assertTrue(c.roleRawTokens);
        assertNull(new CestModel(cfg(2)).roleBinder);
    }

    @Test
    public void testDefaultBehaviourIsIdenticalToTheReference() {
        for (int k = 0; k < 3; k++) {
            CestModel m = new CestModel(cfg(k));
            double chk = 0;
            int idx = 0;
            for (Param p : m.ps.all()) {
                assertFalse(p.name.startsWith("rb."), "aucun paramètre rb.* quand l'option est éteinte");
                for (int i = 0; i < p.v.length; i++) chk += p.v[i] * (1 + (idx++ % 7));
            }
            assertEquals(PARAMS[k], m.parameterCount(), "cfg" + k + " : nombre de paramètres");
            assertEquals(CHK[k], chk, 1e-9, "cfg" + k + " : somme de contrôle de l'initialisation (ordre des tirages)");
            CestGenerator g = new CestGenerator(77);
            List<CestScenario> sc = List.of(g.implicitPhys(CestGenerator.Surface.TRAIN), g.noCompute(CestGenerator.Surface.TRAIN), g.implicitTemp(CestGenerator.Surface.TRAIN, 2, false, false), g.nested(CestGenerator.Surface.TRAIN));
            CestReasoner rr = new CestReasoner(m);
            for (int i = 0; i < sc.size(); i++) {
                Tape.reset();
                assertEquals(LOSS[k][i], CestReasoner.sessionLoss(rr.runSession(CestSession.single(sc.get(i)), CestReasoner.Mode.TRAIN, true, false)).v[0], 1e-9, "cfg" + k + " perte " + i);
            }
            for (int i = 0; i < sc.size(); i++) {
                Tape.reset();
                CestReasoner.Episode e = rr.runSession(CestSession.single(sc.get(i)), CestReasoner.Mode.FREE, true, false).get(0);
                StringBuilder d = new StringBuilder();
                for (CestReasoner.StepTrace t : e.steps) d.append(t.skillPred + "/" + t.aId + "/" + t.bId + "/" + t.opPred + ",");
                assertEquals(DEC[k][i], d.toString(), "cfg" + k + " décisions " + i);
            }
            assertNull(rr.lastBinding);
        }
    }

    /** Modèles DÉJÀ entraînés (copiés en lecture dans experiments/roles/models) : chargement et décisions inchangés (références capturées avant la modification). */
    @Test
    public void testAlreadyTrainedModelsLoadAndDecideIdentically() throws Exception {
        File fb = new File("experiments/roles/models/transfer_Z0RW-GA-B2_physical_seed3.json"), fa = new File("experiments/roles/models/transfer_Z0RW-A2_physical_seed1.json");
        Assumptions.assumeTrue(fb.exists() && fa.exists(), "modèles de référence absents (non versionnés)");
        CestData data = new CestData(1, 500, CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> nc = new ArrayList<>();
        for (CestSession s : data.tests.get("IID")) for (CestScenario e : s.episodes) if (e.family.equals("NO_COMPUTE")) nc.add(e);
        String[] expect = { " I:F4+ I:F2+ L:F0- I:F2+ I:F2+ L:F2- I:F5+ I:F1+ L:F0- L:F5- L:F0- I:F2+", " I:F4+ I:F2+ L:F2+ I:F2+ I:F2+ L:F1+ I:F5+ I:F1+ L:F3+ L:F0+ L:F5+ I:F2+" };
        int[] params = { 146352, 143247 };
        File[] files = { fb, fa };
        for (int q = 0; q < 2; q++) {
            CestModel m = CestModelSerializer.load(files[q]);
            assertEquals(params[q], m.parameterCount());
            assertFalse(m.cfg.roleBinding);
            CestReasoner rr = new CestReasoner(m);
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < 12; i++) {
                CestReasoner.Episode e = rr.runSession(CestSession.single(nc.get(i)), CestReasoner.Mode.FREE, true, false).get(0);
                sb.append(" " + nc.get(i).goalConcept.substring(5, 6) + ":" + e.answerNode + (e.correct ? "+" : "-"));
            }
            assertEquals(expect[q], sb.toString());
        }
    }
}
