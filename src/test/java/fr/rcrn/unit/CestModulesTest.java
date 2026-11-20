package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.EpistemicStatus;
import fr.rcrn.context.*;
import fr.rcrn.math.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.skill.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Modules CEST testés isolément (aucun modèle entraîné requis). */
public class CestModulesTest {
    private static CognitiveContext ctx(String id, double... v) {
        return new CognitiveContext(id, Mat.row(v), List.of("F0"), List.of(), "TEST", EpistemicStatus.HYPOTHESIS, 1.0, 1);
    }

    @Test
    public void testStackDepthLimitCyclesAndRepeatedTransitions() {
        ContextStack st = new ContextStack(ctx("R0", 0, 0), 3, 2);
        st.push(ctx("C1", 1, 0), 1, 0.9);
        st.push(ctx("C2", 0, 1), 2, 0.9);
        assertEquals(3, st.depth());
        assertThrows(IllegalStateException.class, () -> st.push(ctx("C3", 1, 1), 3, 0.9), "profondeur maximale");
        st.pop(3);
        assertThrows(IllegalStateException.class, () -> st.push(ctx("C1", 1, 0), 3, 0.9), "cycle : C1 est déjà dans la pile");
        st.pop(4);
        assertThrows(IllegalStateException.class, () -> st.pop(5), "la racine ne se dépile pas");
        assertEquals("R0", st.peek().conceptId);
        // transitions répétitives : même empilement/dépilement au-delà de la limite
        ContextStack loop = new ContextStack(ctx("R0", 0, 0), 4, 2);
        for (int i = 0; i < 4; i++) { loop.push(ctx("X", 1, 1), i, 1.0); loop.pop(i); }
        assertTrue(loop.repetitive());
        assertFalse(st.repetitive());
    }

    @Test
    public void testStackPreservesInformationAcrossContextChanges() {
        ContextStack st = new ContextStack(ctx("R0", 0, 0), 4, 5);
        st.preserve("goal", "G");
        st.preserve("results", List.of("C101", "C102"));
        st.push(ctx("C1", 1, 0), 1, 1.0);
        st.push(ctx("C2", 0, 1), 2, 1.0);
        st.pop(3);
        st.pop(4);
        assertEquals("G", st.preserved("goal"));
        assertEquals(List.of("C101", "C102"), st.preserved("results"));
        assertEquals(4, st.transitions().size());
    }

    @Test
    public void testMemoryRejectsInvalidEmbeddingsAndEvictsProvisionalFirst() {
        ContextMemory mem = new ContextMemory(2, 2);
        assertThrows(IllegalArgumentException.class, () -> mem.add(ctx("NAN", Double.NaN, 0)));
        assertThrows(IllegalArgumentException.class, () -> mem.add(ctx("INF", Double.POSITIVE_INFINITY, 0)));
        assertThrows(IllegalArgumentException.class, () -> mem.add(new CognitiveContext("BAD", Mat.row(1, 2, 3), List.of(), List.of(), "T", EpistemicStatus.HYPOTHESIS, 1, 1)), "dimension incorrecte");
        assertThrows(IllegalArgumentException.class, () -> mem.add(new CognitiveContext("NULL", null, List.of(), List.of(), "T", EpistemicStatus.HYPOTHESIS, 1, 1)));
        mem.add(ctx("A", 1, 0));
        mem.add(ctx("B", 0, 1));
        mem.consolidate(List.of("A"));                     // A est durable
        mem.add(ctx("C", 1, 1));                           // dépassement : on évince le provisoire le moins récent (B)
        assertTrue(mem.contains("A") && mem.contains("C") && !mem.contains("B"));
        assertEquals(2, mem.size());
        assertEquals(2, mem.embeddings().r);
    }

    @Test
    public void testMemoryIsOpenEndedNoClosedEnumeration() {
        ContextMemory mem = new ContextMemory(500, 4);
        for (int i = 0; i < 300; i++) mem.add(new CognitiveContext("C" + (100 + i), Mat.row(i, 1, 0, 0), List.of("F" + i), List.of(), "T", EpistemicStatus.HYPOTHESIS, 1, 1));
        assertEquals(300, mem.size(), "autant de contextes que nécessaire : aucune liste prédéfinie");
        assertTrue(mem.contains("C399"));
    }

    @Test
    public void testActivationDecaysAndSeveralContextsCanBeActiveTogether() {
        ContextActivation act = new ContextActivation();
        act.set("PLANIFICATION", 1.0);
        act.set("TEMPOREL", 0.8);
        act.set("CALCUL", 0.6);
        assertEquals(List.of("PLANIFICATION", "TEMPOREL", "CALCUL"), act.active(0.1));
        act.decay(0.5);
        act.decay(0.5);
        assertEquals(List.of("PLANIFICATION", "TEMPOREL"), act.active(0.19), "le contexte le moins actif décroît sous le seuil");
        assertEquals(0.25, act.level("PLANIFICATION"), 1e-12);
    }

    @Test
    public void testModulatorCombinesSeveralContextsWithLearnedWeights() {
        ParamStore ps = new ParamStore();
        ContextAttentionModulator mod = new ContextAttentionModulator(ps, 3, new Random(1));
        Mat goal = Mat.row(1, 0, 0);
        List<Mat> ctxs = List.of(Mat.row(1, 0, 0), Mat.row(0, 1, 0), Mat.row(0, 0, 1));
        ContextAttentionModulator.Result r = mod.mix(ctxs, new double[] { 1.0, 1.0, 1.0 }, goal);
        double s = 0;
        for (double w : r.weights.v) s += w;
        assertEquals(1.0, s, 1e-9);
        assertEquals(3, r.vector.c);
        // un niveau d'activation plus élevé déplace le poids
        ContextAttentionModulator.Result r2 = mod.mix(ctxs, new double[] { 1.0, 1.0, 100.0 }, goal);
        assertTrue(r2.weights.get(0, 2) > r.weights.get(0, 2));
        // aucun contexte actif : vecteur nul, pas d'échec
        assertEquals(0.0, mod.mix(List.of(), new double[0], goal).vector.v[0]);
        // gradient exact
        double e = GradCheck.maxRelError(() -> Ops.meanAll(Ops.mul(mod.mix(ctxs, new double[] { 1, 0.5, 0.25 }, goal).vector, Mat.row(1, 2, 3))), ps, 20, 5);
        assertTrue(e < 1e-6, "gradient du modulateur : " + e);
    }

    @Test
    public void testSkillRegistryIsExtensibleAndExecutorNeverInventsResults() {
        ParamStore ps = new ParamStore();
        SkillRegistry reg = new SkillRegistry(ps, 4, 3, new Random(2));
        reg.register(MathematicalReasoningSkill.arithmetic());
        reg.register(MathematicalReasoningSkill.comparison());
        assertEquals(2, reg.size());
        assertEquals(2, reg.embeddings().r, "seules les compétences enregistrées ont un embedding actif");
        assertThrows(IllegalArgumentException.class, () -> reg.register(MathematicalReasoningSkill.arithmetic()));
        reg.register(new TemporalArithmeticSkill());                 // nouvelle compétence enregistrée sans toucher au reste
        assertThrows(IllegalStateException.class, () -> reg.register(MathematicalReasoningSkill.conversion()), "registre plein");
        SkillResult ok = SkillExecutor.run(reg.skill(0), Operation.SUB, TypedValue.quantity(15, "OBJETS"), TypedValue.quantity(4, "OBJETS"));
        assertTrue(ok.success());
        assertEquals(TypedValue.quantity(11, "OBJETS"), ok.value());
        // compétence qui ne supporte pas l'opération / absente / opérandes incompatibles : échec EXPLICITE
        assertFalse(SkillExecutor.run(reg.skill(1), Operation.ADD, TypedValue.number(1), TypedValue.number(2)).success());
        assertFalse(SkillExecutor.run(null, Operation.ADD, TypedValue.number(1), TypedValue.number(2)).success());
        SkillResult bad = SkillExecutor.run(reg.skill(0), Operation.ADD, TypedValue.quantity(1, "KG"), TypedValue.quantity(1, "EUROS"));
        assertFalse(bad.success());
        assertNull(bad.value());
        // la compétence temporelle refuse un calcul sans opérande temporel
        assertFalse(SkillExecutor.run(reg.skill(2), Operation.ADD, TypedValue.quantity(1, "KG"), TypedValue.quantity(2, "KG")).success());
        assertTrue(SkillExecutor.run(reg.skill(2), Operation.SUB, TypedValue.clock(11), TypedValue.duration(2, "HEURES")).success());
    }

    @Test
    public void testContextEmbeddingValidityAndSimilarity() {
        assertTrue(ContextEmbedding.isValid(Mat.row(1, 2), 2));
        assertFalse(ContextEmbedding.isValid(Mat.row(1, 2), 3));
        assertFalse(ContextEmbedding.isValid(Mat.row(Double.NaN, 1), 2));
        assertFalse(ContextEmbedding.isValid(null, 2));
        assertEquals(1.0, ContextEmbedding.cosine(Mat.row(1, 2), Mat.row(2, 4)), 1e-12);
        assertEquals(0.0, ContextEmbedding.cosine(Mat.row(1, 0), Mat.row(0, 1)), 1e-12);
    }
}
