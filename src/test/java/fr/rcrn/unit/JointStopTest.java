package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.ChainEval;
import fr.rcrn.math.Operation;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.nio.file.*;
import java.util.*;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/** JS : sélection conjointe NEXT/STOP (cfg.jointStop) — gradients, cohérence par construction, absence de comptes globaux, non-régression, séparation oracle. */
public class JointStopTest {

    private static CestConfig cfg(long seed, boolean joint, boolean emergenceMemory) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        c.zoom = true; c.recursive = true; c.activeSet = true;
        c.zoomEmergence = emergenceMemory; c.zoomMemory = emergenceMemory;
        c.jointStop = joint;
        return c;
    }

    private static CestModel tiny(long seed, boolean joint, boolean emergenceMemory) { return new CestModel(cfg(seed, joint, emergenceMemory)); }

    /** Rend le nœud « rien » (caractéristique NULL, indice 3) attractif pour le pointeur B : un modèle aléatoire ne choisit sinon jamais STOP. */
    private static CestModel boostStop(CestModel m, double v) {
        for (Param p : m.ps.all()) if (p.name.equals("ptrB.theta")) for (int h = 0; h < m.cfg.heads; h++) p.v[h * CestModel.NREL_PTR + 3] = v;
        return m;
    }

    private static List<CestScenario> sample() {
        Set<String> none = Set.of();
        List<CestScenario> out = new ArrayList<>();
        for (String f : List.of("G-1", "G-3", "G-4", "G-8", "G-9"))
            for (int L : new int[] { 2, 3, 4 }) for (GoalGenerator.GoalEpisode e : GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, f, L, 2, none)) out.add(e.sc());
        for (String f : List.of("G-1", "G-6", "G-2b")) for (GoalGenerator.GoalEpisode e : GoalGenerator.cell(GoalGenerator.Cond.NEWID_TOPO, CestGenerator.Dom.TEMP_NATIVE, f, 3, 2, none)) out.add(e.sc());
        CestGenerator g = new CestGenerator(4242);
        out.add(g.nested(CestGenerator.Surface.TRAIN));
        out.add(g.implicitTemp(CestGenerator.Surface.TRAIN, 2, false, true));
        out.add(g.implicitPhys(CestGenerator.Surface.TRAIN));
        return out;
    }

    // ----------------------------------------------------------------------------------------------- 1. gradients
    @Test
    public void gradientsAreExactWithTheFlagOn() {
        CestGenerator g = new CestGenerator(77);
        CestSession plain = CestSession.single(g.implicitTemp(CestGenerator.Surface.TRAIN, 2, false, true));
        CestSession nested = CestSession.single(g.nested(CestGenerator.Surface.TRAIN));
        CestSession conv = new CestGenerator(5).convention(CestGenerator.Surface.TRAIN, false, 1);
        for (boolean em : new boolean[] { false, true }) {
            CestModel m = tiny(61, true, em);
            CestReasoner rr = new CestReasoner(m);
            for (CestSession s : em ? List.of(conv) : List.of(plain, nested)) {
                double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
                assertTrue(e < 1e-4, "jointStop (émergence+mémoire=" + em + ") : erreur relative " + e);
            }
            m.ps.zeroGrad();
            for (int i = 0; i < 6; i++) { Tape.reset(); Tape.backward(CestReasoner.sessionLoss(rr.runSession(i % 2 == 0 ? plain : nested, CestReasoner.Mode.TRAIN, true, false))); }
            assertTrue(m.ps.allFinite());
            Map<String, Double> by = new TreeMap<>();
            for (Param p : m.ps.all()) { double sum = 0; for (double x : p.g) sum += Math.abs(x); by.merge(p.name.split("\\.")[0], sum, Double::sum); }
            assertTrue(by.getOrDefault("js", 0.0) > 0, "la tête de compétence conjointe reçoit du gradient");
            assertEquals(0.0, by.getOrDefault("summary", 0.0), 0.0, "aucun comptage global : summary.proj n'est plus lu");
            for (String mod : List.of("ptrA", "ptrB", "opsel", "skillnet")) assertTrue(by.getOrDefault(mod, 0.0) > 0, "module sans gradient : " + mod);
        }
    }

    // ----------------------------------------------------------------------------------------------- 2. cohérence
    private static boolean oneOperand(String skill) { return skill.equals("LOOKUP") || skill.equals("CONVERSION"); }

    @Test
    public void referenceTracesAreArityCoherentAndPartitionIsDerivedFromTheRegistry() {
        CestModel m = tiny(3, true, false);
        boolean[] two = m.skills.requiresSecondOperand();
        for (int i = 0; i < two.length; i++) assertEquals(!oneOperand(m.skills.skill(i).id()), two[i], m.skills.skill(i).id());
        for (CestScenario sc : sample()) for (GoldStep gs : sc.gold)
            assertEquals(gs.b == GoldStep.NULL_REF, oneOperand(gs.skill), "trace de référence : " + gs.skill + " b=" + gs.b);
    }

    @Test
    public void skillIsNeverContradictedByTheChoiceOfB() {
        int steps = 0, stops = 0, trans = 0;
        for (long seed = 1; seed <= 9; seed++) {
            CestReasoner rr = new CestReasoner(seed % 3 == 0 ? boostStop(tiny(seed, true, seed % 2 == 0), 30) : tiny(seed, true, seed % 2 == 0));
            for (CestScenario sc : sample()) {
                Tape.reset();
                CestReasoner.Episode free = rr.run(sc, null, CestReasoner.Mode.FREE, false);
                for (CestReasoner.StepTrace st : free.steps) {                        // libre : B choisi par le pointeur joint
                    boolean stop = st.bId.equals("N0");
                    assertEquals(stop, oneOperand(st.skillPred), "FREE seed " + seed + " : " + st.skillPred + " avec B=" + st.bId);
                    steps++;
                    if (stop) stops++; else trans++;
                }
                Tape.reset();
                CestReasoner.Episode tf = rr.run(sc, null, CestReasoner.Mode.TF, false);
                for (int i = 0; i < tf.steps.size(); i++) {                          // forçage : B de référence
                    boolean stop = sc.gold.get(i).b == GoldStep.NULL_REF;
                    assertEquals(stop, oneOperand(tf.steps.get(i).skillPred), "TF seed " + seed + " : " + tf.steps.get(i).skillPred);
                }
            }
        }
        assertTrue(stops > 0 && trans > 0, "les deux côtés (STOP et transition) sont exercés en libre");
        System.out.println("JS cohérence : " + steps + " pas libres vérifiés (B=N0 : " + stops + ", transitions : " + trans + ")");
        assertTrue(steps > 0);
    }

    // ----------------------------------------------------------------------------------------------- 3. aucun compte global
    private static double stopScore(CestReasoner.Episode ep, int t) {
        return ep.pointerBWeights.get(t)[ep.pointerNodes.get(t).indexOf("N0")];
    }

    private static CestScenario withDistractors(CestScenario sc, int k) {
        CestScenario n = new CestScenario(sc.family, sc.domain, sc.goalConcept, sc.goalSubject);
        n.facts.addAll(sc.facts);
        n.follows.addAll(sc.follows);
        n.cross.addAll(sc.cross);
        n.gold.addAll(sc.gold);
        n.answer = sc.answer; n.answerFact = sc.answerFact; n.depth = sc.depth;
        List<CestFact> pool = new ArrayList<>();
        for (CestFact f : sc.facts) if (!f.subject.equals(sc.goalSubject)) pool.add(f);
        for (int i = 0; i < k && !pool.isEmpty(); i++) n.facts.add(pool.get(i % pool.size()));      // copie sans AUCUNE relation (ni ABOUT, ni AFTER, ni CAUSES)
        return n;
    }

    @Test
    public void noGlobalCountsAreRead() {
        List<CestScenario> eps = new ArrayList<>();
        for (GoalGenerator.GoalEpisode e : GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-3", 2, 6, Set.of())) eps.add(e.sc());
        // (i) structurel : amplifier les poids de summary.proj (seul lecteur des comptes) ne change RIEN en mode conjoint, mais change tout en mode non joint
        for (boolean joint : new boolean[] { true, false }) {
            CestModel m = tiny(8, joint, false);
            CestReasoner rr = new CestReasoner(m);
            List<String> before = new ArrayList<>();
            for (CestScenario sc : eps) { Tape.reset(); CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.TF, false); before.add(Arrays.toString(ep.pointerBWeights.get(0)) + Arrays.toString(ep.pointerAWeights.get(0))); }
            for (Param p : m.ps.all()) if (p.name.startsWith("summary")) for (int i = 0; i < p.v.length; i++) p.v[i] = 25 * Math.sin(i + 1.0);
            int changed = 0;
            for (int i = 0; i < eps.size(); i++) { Tape.reset(); CestReasoner.Episode ep = rr.run(eps.get(i), null, CestReasoner.Mode.TF, false); if (!before.get(i).equals(Arrays.toString(ep.pointerBWeights.get(0)) + Arrays.toString(ep.pointerAWeights.get(0)))) changed++; }
            if (joint) assertEquals(0, changed, "mode conjoint : le terme de comptes globaux est absent");
            else assertEquals(eps.size(), changed, "mode non joint : le terme de comptes globaux est bien lu (le test discrimine)");
        }
        // (ii) mesure factuelle : dérive du score STOP (poids de N0 du pointeur B, pas 1) quand on ajoute des faits distracteurs sans relation
        for (int k : new int[] { 1, 3 }) {
            double[] drift = new double[2];
            for (int mode = 0; mode < 2; mode++) {
                double sum = 0; int n = 0;
                for (long seed = 1; seed <= 4; seed++) {
                    CestReasoner rr = new CestReasoner(boostStop(tiny(seed, mode == 0, false), 6));
                    for (CestScenario sc : eps) {
                        Tape.reset();
                        double s0 = stopScore(rr.run(sc, null, CestReasoner.Mode.TF, false), 0);
                        Tape.reset();
                        double s1 = stopScore(rr.run(withDistractors(sc, k), null, CestReasoner.Mode.TF, false), 0);
                        sum += Math.abs(s1 - s0); n++;
                    }
                }
                drift[mode] = sum / n;
            }
            System.out.printf(Locale.ROOT, "JS dérive moyenne |Δ| du score STOP (modèles aléatoires à STOP attractif, %d distracteur(s) sans relation) : conjoint %.2e ; non joint %.2e%n", k, drift[0], drift[1]);
            assertTrue(Double.isFinite(drift[0]) && Double.isFinite(drift[1]));
        }
    }

    // ----------------------------------------------------------------------------------------------- 4. non-régression (drapeau faux)
    @Test
    public void flagOffIsStrictlyIdenticalToTheGolden() throws Exception {
        File model = JsGoldenCapture.findModel();
        Assumptions.assumeTrue(model != null, "modèle " + JsGoldenCapture.MODEL + " absent");
        Path gp = Paths.get("src/test/resources/golden_js_z0rw_seed1.json");
        assertTrue(Files.exists(gp), "golden absent");
        List<String> golden = Arrays.asList(new com.fasterxml.jackson.databind.ObjectMapper().readValue(gp.toFile(), String[].class));
        CestModel m = CestModelSerializer.load(model);
        assertFalse(m.cfg.jointStop);
        assertEquals(golden, JsGoldenCapture.capture(m));
    }

    @Test
    public void newParametersAreCreatedLastAndOnlyWhenTheFlagIsOn() {
        CestModel off = tiny(9, false, false), on = tiny(9, true, false);
        List<Param> a = off.ps.all(), b = on.ps.all();
        assertTrue(b.size() > a.size());
        for (int i = 0; i < a.size(); i++) { assertEquals(a.get(i).name, b.get(i).name); assertArrayEquals(a.get(i).v, b.get(i).v, "tirages identiques : " + a.get(i).name); }
        long extra = 0;
        for (int i = a.size(); i < b.size(); i++) { assertTrue(b.get(i).name.startsWith("js.")); extra += b.get(i).v.length; }
        assertEquals(on.parameterCount() - off.parameterCount(), extra);
        System.out.println("JS paramètres ajoutés (d=8, h=16) : " + extra + " ; (d=32, h=64) : " + (2 * 32 * 64 + 64 + 64 * 32 + 32));
        assertNull(off.jsSkill);
    }

    // ----------------------------------------------------------------------------------------------- 5. séparation oracle
    private static String freeSig(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        StringBuilder sb = new StringBuilder();
        for (CestReasoner.StepTrace st : ep.steps) sb.append(st.skillPred).append('|').append(st.aId).append('|').append(st.bId).append('|').append(st.opPred).append('|').append(st.executed).append(';');
        sb.append(ep.finished).append('|').append(ep.executionError).append('|').append(ep.answerNode).append('|').append(ep.answer);
        for (double[] w : ep.pointerAWeights) sb.append(Arrays.hashCode(w));
        for (double[] w : ep.pointerBWeights) sb.append(Arrays.hashCode(w));
        return sb.toString();
    }

    private static CestScenario withGold(CestScenario s, List<GoldStep> gold, fr.rcrn.math.TypedValue answer, int answerFact, int depth) {
        CestScenario n = new CestScenario(s.family, s.domain, s.goalConcept, s.goalSubject);
        n.facts.addAll(s.facts); n.follows.addAll(s.follows); n.cross.addAll(s.cross); n.gold.addAll(gold);
        n.answer = answer; n.answerFact = answerFact; n.depth = depth;
        return n;
    }

    @Test
    public void freeUnrollingIgnoresTheReferenceTraceWithTheFlagOn() {
        List<GoldStep> absurd = List.of(new GoldStep("ARITHMETIC", Operation.MUL, 999, 998, null), new GoldStep("LOOKUP", Operation.NONE, GoldStep.resultRef(7), GoldStep.NULL_REF, null));
        for (boolean em : new boolean[] { false, true }) {
            CestReasoner rr = new CestReasoner(tiny(12, true, em));
            for (CestScenario sc : sample()) {
                String ref = freeSig(rr, sc);
                assertEquals(ref, freeSig(rr, withGold(sc, List.of(), sc.answer, sc.answerFact, sc.depth)));
                assertEquals(ref, freeSig(rr, withGold(sc, absurd, sc.answer, sc.answerFact, sc.depth)));
                assertEquals(ref, freeSig(rr, withGold(sc, sc.gold, null, -1, 99)));
            }
        }
    }
}
