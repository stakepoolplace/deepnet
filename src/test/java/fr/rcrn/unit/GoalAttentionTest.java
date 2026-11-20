package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.ChainEval;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.nio.file.*;
import java.util.*;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/** GA : variante B (attention relationnelle conditionnée par l'objectif, cfg.goalAttention). */
public class GoalAttentionTest {

    // ------------------------------------------------------------------------------------------ non-régression (drapeau faux)
    static final Path GOLDEN = Paths.get("src/test/resources/ga_golden_Z0RW_seed1.txt");

    static File modelFile() {
        for (String p : new String[] { "experiments/models/models/transfer_Z0RW_physical_seed1.json", "experiments/models/transfer_Z0RW_physical_seed1.json" }) {
            File f = new File(p);
            if (f.exists()) return f;
        }
        return null;
    }

    static List<GoalGenerator.GoalEpisode> fixedEpisodes() {
        List<GoalGenerator.GoalEpisode> out = new ArrayList<>();
        Set<String> none = Set.of();
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-1", 2, 2, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-1", 4, 1, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-2b", 3, 2, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-3", 3, 2, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-8", 3, 1, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.TEMP_NATIVE, "G-1", 3, 2, none));
        return out;
    }

    /** Décisions : forçage (compétence|A|B|opération par pas) puis libre (réponse) pour chaque épisode. */
    static List<String> signature(CestReasoner rr) {
        List<String> out = new ArrayList<>();
        for (GoalGenerator.GoalEpisode ge : fixedEpisodes()) {
            CestScenario sc = ge.sc();
            out.add("TF " + String.join(";", ChainEval.decisions(rr, sc, null)));
            out.add("FREE " + String.join(";", freeDecisions(rr, sc)) + " => " + ChainEval.freeAnswer(rr, sc));
        }
        return out;
    }

    static List<String> freeDecisions(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        List<String> o = new ArrayList<>();
        for (CestReasoner.StepTrace st : ep.steps) o.add(st.skillPred + "|" + st.aId + "|" + st.bId + "|" + st.opPred);
        return o;
    }

    @Test
    public void flagOffIsStrictlyIdenticalToGoldenDecisions() throws Exception {
        File f = modelFile();
        Assumptions.assumeTrue(f != null, "modèle Z0RW absent");
        CestModel m = CestModelSerializer.load(f);
        List<String> sig = signature(new CestReasoner(m));
        if (Boolean.getBoolean("ga.capture")) { Files.write(GOLDEN, sig); return; }
        Assumptions.assumeTrue(Files.exists(GOLDEN), "golden absent");
        assertEquals(Files.readAllLines(GOLDEN), sig);
    }

    // ------------------------------------------------------------------------------------------------ modèle minuscule avec le drapeau
    static CestModel tinyGa(long seed) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        c.zoom = true; c.recursive = true; c.activeSet = true; c.goalAttention = true;
        return new CestModel(c);
    }

    // ------------------------------------------------------------------------------------------------ 1. gradients
    @Test
    public void gradientsMatchFiniteDifferencesWithFlagOn() {
        CestModel m = tinyGa(17);
        CestReasoner rr = new CestReasoner(m);
        List<CestScenario> scs = new ArrayList<>();
        scs.add(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-3", 2, 1, Set.of()).get(0).sc());
        scs.add(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-1", 3, 1, Set.of()).get(0).sc());
        for (CestScenario sc : scs) {
            CestSession s = CestSession.single(sc);
            double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
            assertTrue(e < 1e-4, "erreur relative des gradients " + e);
        }
        // les nouveaux paramètres reçoivent un gradient ; le résumé global n'est plus lu
        m.ps.zeroGrad();
        for (CestScenario sc : scs) { Tape.reset(); Tape.backward(CestReasoner.sessionLoss(rr.runSession(CestSession.single(sc), CestReasoner.Mode.TRAIN, true, false))); }
        double rel = 0, task = 0, summary = 0, policy = 0;
        for (fr.rcrn.neural.ad.Param p : m.ps.all()) {
            double sum = 0;
            for (double x : p.g) sum += Math.abs(x);
            if (p.name.startsWith("focus.rel.")) rel += sum;
            if (p.name.equals("focus.relTask")) task += sum;
            if (p.name.startsWith("summary")) summary += sum;
            if (p.name.startsWith("focus.zoom.policy")) policy += sum;
        }
        assertTrue(rel > 0 && task > 0 && policy > 0, "focus.rel=" + rel + " relTask=" + task + " policy=" + policy);
        assertEquals(0.0, summary, 0.0, "summary.proj ne doit plus recevoir de gradient (comptes globaux retirés)");
        assertTrue(m.ps.allFinite());
    }

    // ------------------------------------------------------------------------------------------------ scénarios construits à la main
    static CestFact fact(String subj, String pred, int n, String unit) {
        return new CestFact(subj, pred, CestVocabulary.num(n), unit, fr.rcrn.math.TypedValue.quantity(n, "X"));
    }

    static CestScenario scenario(String subj, String unit, int[] values, List<CestFact> distractors, boolean reversed) {
        CestScenario sc = new CestScenario("GA", CestVocabulary.DOMAINS.get(0), "GOAL_COMPUTE", subj);
        List<CestFact> fs = new ArrayList<>();
        for (int v : values) fs.add(fact(subj, CestVocabulary.HAS_VALUE, v, unit));
        if (reversed) Collections.reverse(fs);
        sc.facts.addAll(fs);
        sc.facts.addAll(distractors);
        return sc;
    }

    static List<CestFact> distractors(int n) {
        String[] subs = { "CAISSE", "PANIER", "STOCK_LIVRES" };
        List<CestFact> out = new ArrayList<>();
        for (int i = 0; i < n; i++) out.add(fact(subs[i], CestVocabulary.ARRIVES_AT, 1 + i, "UNIT_MINUTES"));   // ni sujet, ni prédicat, ni unité en commun avec l'objectif
        return out;
    }

    static double[] pooledOf(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        rr.firstPooled = null;
        rr.ontology = new CestOntology();          // aucune arête d'ontologie : seuls les faits, l'objectif et leurs jetons relient les nœuds
        rr.run(sc, null, CestReasoner.Mode.FREE, false);
        return rr.firstPooled.v.clone();
    }

    static double dist(double[] a, double[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
        return Math.sqrt(s);
    }

    static void zeroQueryKey(CestModel m) {
        for (fr.rcrn.neural.ad.Param p : m.ps.all()) if (p.name.equals("focus.rel.wq") || p.name.equals("focus.rel.wk")) Arrays.fill(p.v, 0.0);
    }

    // ------------------------------------------------------------------------------------------------ 2. structure : seul l'a priori compte
    @Test
    public void unreachableNodesHaveOnlyResidualInfluenceWhileReachableOnesDoNot() {
        for (long seed : new long[] { 5, 6, 7 }) for (double beta : new double[] { 1.0, 3.0 }) {
            CestModel m = tinyGa(seed);
            zeroQueryKey(m);
            m.ps.all().stream().filter(p -> p.name.equals("focus.rel.beta")).findFirst().orElseThrow().v[0] = beta;   // niveau de focalisation (appris) : 1 = initial
            CestReasoner rr = new CestReasoner(m);
            String S = "STOCK_BOITES", U = "UNIT_OBJETS";
            double[] base = pooledOf(rr, scenario(S, U, new int[] { 5, 3 }, List.of(), false));
            double[] reach = pooledOf(rr, scenario(S, U, new int[] { 5, 3 }, List.of(fact(S, CestVocabulary.AT_TIME, 2, "UNIT_EUROS")), false));   // même sujet (relié à l'objectif), autre prédicat/unité
            double[] d3 = pooledOf(rr, scenario(S, U, new int[] { 5, 3 }, distractors(3), false));
            double norm = dist(base, new double[base.length]), dReach = dist(base, reach), dD3 = dist(base, d3);
            System.out.printf(Locale.ROOT, "GA seed %d beta %.0f : ||base||=%.4f  atteignable=%.5f  3 distracteurs=%.6f%n", seed, beta, norm, dReach, dD3);
            assertTrue(dD3 < 0.05 * norm, "distracteurs : influence résiduelle bornée, obtenu " + dD3);
            assertTrue(dReach > 2 * dD3, "un nœud atteignable doit changer pooled nettement plus (" + dReach + " contre " + dD3 + ")");
            // la part restante vient surtout de l'influence résiduelle (eps, beta = 1 fixe) des distracteurs dans les vecteurs de décision keyVec/ctx en amont
            if (beta >= 3.0) { assertTrue(dD3 < 0.02 * norm, "focalisation forte : " + dD3); assertTrue(dReach > 5 * dD3, "focalisation forte : " + dReach + " contre " + dD3); }
        }
    }

    // ------------------------------------------------------------------------------------------------ 3. invariance
    @Test
    public void pooledIsInvariantToFactOrderAndTokenRenaming() {
        CestModel m = tinyGa(9);
        CestReasoner rr = new CestReasoner(m);       // paramètres de requête/clé NON nuls
        String S = "STOCK_BOITES", U = "UNIT_OBJETS";
        List<CestFact> dis = distractors(2);
        double[] ref = pooledOf(rr, scenario(S, U, new int[] { 5, 3, 2 }, dis, false));
        double[] perm = pooledOf(rr, scenario(S, U, new int[] { 5, 3, 2 }, dis, true));
        assertEquals(0.0, dist(ref, perm), 1e-9, "permutation des faits");
        // renommage : S' et U' reçoivent les embeddings de S et U (même rôle structurel, jetons différents)
        fr.rcrn.neural.ad.Param enc = m.ps.all().stream().filter(p -> p.name.equals("enc.concept.E")).findFirst().orElseThrow();
        int d = m.cfg.d;
        System.arraycopy(enc.v, m.encoder.index(S) * d, enc.v, m.encoder.index("STOCK_PAINS") * d, d);
        System.arraycopy(enc.v, m.encoder.index(U) * d, enc.v, m.encoder.index("UNIT_KG") * d, d);
        double[] renamed = pooledOf(rr, scenario("STOCK_PAINS", "UNIT_KG", new int[] { 5, 3, 2 }, dis, false));   // le type (ENTITY / PROPERTY) est identique par paire
        assertEquals(0.0, dist(ref, renamed), 1e-9, "renommage des jetons à structure égale");
        assertTrue(dist(ref, pooledOf(rr, scenario(S, U, new int[] { 5, 3 }, dis, false))) > 0, "contrôle : la sortie n'est pas constante");
    }

    // ------------------------------------------------------------------------------------------------ 5. séparation oracle
    @Test
    public void freeUnrollingIgnoresReferenceTraceWithFlagOn() {
        CestReasoner rr = new CestReasoner(tinyGa(23));
        List<GoldStep> absurd = List.of(new GoldStep("ARITHMETIC", fr.rcrn.math.Operation.MUL, 999, 998, null), new GoldStep("CONVERSION", fr.rcrn.math.Operation.CONV, GoldStep.resultRef(7), 12, null));
        for (String fam : List.of("G-1", "G-3", "G-8")) for (GoalGenerator.GoalEpisode ge : GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, fam, 3, 2, Set.of())) {
            CestScenario sc = ge.sc();
            String ref = freeSig(rr, sc);
            assertEquals(ref, freeSig(rr, withGold(sc, List.of())));
            assertEquals(ref, freeSig(rr, withGold(sc, absurd)));
        }
    }

    static CestScenario withGold(CestScenario s, List<GoldStep> gold) {
        CestScenario n = new CestScenario(s.family, s.domain, s.goalConcept, s.goalSubject);
        n.facts.addAll(s.facts); n.follows.addAll(s.follows); n.cross.addAll(s.cross); n.gold.addAll(gold);
        n.answer = s.answer; n.answerFact = s.answerFact; n.depth = s.depth;
        return n;
    }

    static String freeSig(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        StringBuilder sb = new StringBuilder();
        for (CestReasoner.StepTrace st : ep.steps) sb.append(st.skillPred).append('|').append(st.aId).append('|').append(st.bId).append('|').append(st.opPred).append(';');
        sb.append(ep.finished).append('|').append(ep.answer);
        for (double[] w : ep.pointerAWeights) sb.append(Arrays.hashCode(w));
        return sb.toString();
    }
}
