package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.Concept;
import fr.rcrn.diagnostics.StopProbes;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Tests DÉTERMINISTES de la construction des scénarios de sonde de la décision CONTINUER / TERMINER et de l'inactivité des crochets de diagnostic. */
public class StopProbesTest {
    private static final CestGenerator.Dom[] DOMS = { CestGenerator.Dom.PHYS, CestGenerator.Dom.TEMP_NATIVE };

    private static boolean isMod(CestFact f) { return CestVocabulary.WORD_OP.containsKey(f.predicate); }

    private static int modsWithAfterTarget(CestScenario s) {
        Set<Integer> srcs = new HashSet<>();
        for (int[] f : s.follows) srcs.add(f[0]);
        return srcs.size();
    }

    @Test
    public void probesAreDeterministicAndKeepTheReferenceTrace() {
        for (CestGenerator.Dom d : DOMS) for (StopProbes.Kind k : StopProbes.Kind.values()) for (int r = 0; r <= 2; r++) {
            StopProbes.Probe a = StopProbes.build(d, r, k, 2, 42), b = StopProbes.build(d, r, k, 2, 42);
            assertEquals(CestData.signature(a.sc), CestData.signature(b.sc));
            assertEquals(r + 2, a.sc.gold.size(), "trace de référence = r+1 calculs + 1 lecture, jamais modifiée par les ajouts");
            assertEquals("LOOKUP", a.sc.gold.get(r + 1).skill);
            assertEquals(r > 0, a.expectContinue);
            assertEquals(1, a.decisionStep);
            // les références de la trace pointent des faits existants
            for (fr.rcrn.world.cest.GoldStep g : a.sc.gold) { if (g.a >= 0) assertTrue(g.a < a.sc.facts.size()); if (g.b >= 0) assertTrue(g.b < a.sc.facts.size()); }
        }
    }

    @Test
    public void pendingCountMatchesTheTopology() {
        for (CestGenerator.Dom d : DOMS) {
            assertEquals(0, StopProbes.build(d, 0, StopProbes.Kind.NONE, 0, 1).pendingGlobal);
            assertEquals(2, StopProbes.build(d, 2, StopProbes.Kind.NONE, 0, 1).pendingGlobal);
            assertEquals(0, StopProbes.build(d, 0, StopProbes.Kind.ISOLATED, 3, 1).pendingGlobal);
            assertEquals(0, StopProbes.build(d, 0, StopProbes.Kind.CROSS_ACC, 3, 1).pendingGlobal);
            assertEquals(3, StopProbes.build(d, 0, StopProbes.Kind.COMPETING, 3, 1).pendingGlobal);
            assertEquals(2, StopProbes.build(d, 0, StopProbes.Kind.DIST2_ACC, 2, 1).pendingGlobal);
            assertEquals(2, StopProbes.build(d, 0, StopProbes.Kind.CYCLE, 2, 1).pendingGlobal);
            // r pertinents + n concurrents : le comptage global additionne les deux
            assertEquals(1 + 2, StopProbes.build(d, 1, StopProbes.Kind.COMPETING, 2, 1).pendingGlobal);
            // les modificateurs isolés n'ont aucune arête AFTER sortante
            StopProbes.Probe iso = StopProbes.build(d, 0, StopProbes.Kind.ISOLATED, 3, 1);
            int mods = 0;
            for (CestFact f : iso.sc.facts) if (isMod(f)) mods++;
            assertEquals(1 + 3, mods);
            assertEquals(1, modsWithAfterTarget(iso.sc), "seul le modificateur de la chaîne (r+1 = 1) suit un nœud");
        }
    }

    @Test
    public void aboutAndCrossHooksOnlyOnRequestedKinds() {
        StopProbes.Probe p = StopProbes.build(CestGenerator.Dom.PHYS, 0, StopProbes.Kind.ISOLATED_ABOUT, 2, 3);
        assertEquals(2, p.sc.diagAbout.size());
        assertNull(p.hook);
        assertTrue(StopProbes.build(CestGenerator.Dom.PHYS, 0, StopProbes.Kind.ISOLATED, 2, 3).sc.diagAbout.isEmpty());
        assertNotNull(StopProbes.build(CestGenerator.Dom.PHYS, 0, StopProbes.Kind.CROSS_ACC, 2, 3).hook);
        assertEquals(1, StopProbes.build(CestGenerator.Dom.TEMP_NATIVE, 0, StopProbes.Kind.COMPETING_ABOUTBASE, 2, 3).sc.diagAbout.size());
    }

    private static CestModel tiny() {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 91;
        c.zoom = true; c.recursive = true; c.activeSet = true; c.resultStructure = true;
        return new CestModel(c);
    }

    @Test
    public void diagnosticHooksAreInactiveByDefaultAndExposeTheDecision() {
        CestModel m = tiny();
        CestReasoner rr = new CestReasoner(m);
        StopProbes.Probe p = StopProbes.build(CestGenerator.Dom.PHYS, 1, StopProbes.Kind.COMPETING, 1, 5);
        Tape.reset();
        CestReasoner.Episode base = rr.run(p.sc, null, CestReasoner.Mode.TF, false);
        List<String> before = new ArrayList<>();
        for (CestReasoner.StepTrace st : base.steps) before.add(st.skillPred + st.aId + st.bId + st.opPred);
        assertTrue(base.steps.get(1).pContinue > 0 && base.steps.get(1).pContinue < 1);
        // un crochet vide ne change rien ; une ablation de tout le vecteur pooled change au moins la probabilité
        rr.diagSkill = Set.of();
        Tape.reset();
        CestReasoner.Episode again = rr.run(p.sc, null, CestReasoner.Mode.TF, false);
        assertEquals(base.steps.get(1).pContinue, again.steps.get(1).pContinue, 0.0);
        rr.diagSkill = Set.of("pooled");
        Tape.reset();
        CestReasoner.Episode ab = rr.run(p.sc, null, CestReasoner.Mode.TF, false);
        assertNotEquals(base.steps.get(1).pContinue, ab.steps.get(1).pContinue);
        // l'arête ABOUT diagnostique est ajoutée au graphe
        StopProbes.Probe q = StopProbes.build(CestGenerator.Dom.PHYS, 0, StopProbes.Kind.ISOLATED_ABOUT, 1, 5);
        rr.diagSkill = Set.of();
        Tape.reset();
        CestReasoner.Episode e = rr.run(q.sc, null, CestReasoner.Mode.TF, false);
        int about = 0;
        for (Concept c : e.graph.concepts()) if (c.id.startsWith("F") && e.graph.hasRelation("G", c.id, RelationType.ABOUT)) about++;
        assertTrue(about >= 2, "base (sujet de l'objectif) + modificateur isolé avec ABOUT diagnostique");
    }

    @Test
    public void crossHookAttachesTheAccumulator() {
        CestModel m = tiny();
        CestReasoner rr = new CestReasoner(m);
        StopProbes.Probe p = StopProbes.build(CestGenerator.Dom.PHYS, 0, StopProbes.Kind.CROSS_ACC, 2, 9);
        rr.diagOnResult = p.hook;
        Tape.reset();
        CestReasoner.Episode e = rr.run(p.sc, null, CestReasoner.Mode.TF, false);
        String acc = e.resultIds.get(0);
        int cr = 0;
        for (ConceptRelation rel : e.graph.relations()) if (rel.type() == RelationType.CAUSES && rel.target().equals(acc)) cr++;
        assertEquals(2, cr);
    }
}
