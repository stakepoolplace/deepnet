package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.*;
import fr.rcrn.math.Operation;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.regex.*;
import java.util.stream.*;

import org.junit.jupiter.api.Test;

/**
 * SÉPARATION ORACLE / RÉSEAU : l'inférence n'est pas déterminée par un parcours de graphe codé en Java.
 *  (a) en déroulement LIBRE, remplacer la trace de référence par une trace absurde/vide ne change aucune décision ni la réponse ;
 *  (b) les champs non utilisés par la décision (answer, answerFact, depth) ne changent rien ;
 *  (c) analyse statique du code source : le raisonneur et les classes neuronales n'importent ni le générateur, ni les contrefactuels, ni l'exécuteur
 *      pour SÉLECTIONNER ; l'exécuteur n'est atteint que via SkillExecutor -> MathematicalReasoningSkill, avec l'opération CHOISIE par le réseau.
 */
public class OracleSeparationTest {

    private static CestModel tiny(int variant) {
        CestConfig c = new CestConfig();
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 91 + variant;
        switch (variant) {
            case 0 -> { c.variant = CestConfig.Variant.A_INITIAL; c.zoom = true; c.recursive = true; c.activeSet = true; c.resultStructure = true; }
            case 1 -> c.variant = CestConfig.Variant.A_INITIAL;
            case 2 -> { c.variant = CestConfig.Variant.C_EMERGENT; }
            default -> { c.variant = CestConfig.Variant.A_INITIAL; c.factored = true; c.zoom = true; c.recursive = true; c.activeSet = true; }
        }
        return new CestModel(c);
    }

    private static List<GoalGenerator.GoalEpisode> sample() {
        Set<String> none = Set.of();
        List<GoalGenerator.GoalEpisode> out = new ArrayList<>();
        for (String f : List.of("G-1", "G-3", "G-8", "G-9"))
            for (int L : new int[] { 2, 4 }) out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, f, L, 3, none));
        for (String f : List.of("G-1", "G-6")) out.addAll(GoalGenerator.cell(GoalGenerator.Cond.NEWID_TOPO, CestGenerator.Dom.TEMP_NATIVE, f, 3, 3, none));
        return out;
    }

    private static CestScenario withGold(CestScenario s, List<GoldStep> gold, TypedAnswer a) {
        CestScenario n = new CestScenario(s.family, s.domain, s.goalConcept, s.goalSubject);
        n.facts.addAll(s.facts);
        n.follows.addAll(s.follows);
        n.cross.addAll(s.cross);
        n.gold.addAll(gold);
        n.answer = a.answer;
        n.answerFact = a.answerFact;
        n.depth = a.depth;
        return n;
    }

    private record TypedAnswer(fr.rcrn.math.TypedValue answer, int answerFact, int depth) { }

    /** Décisions complètes du déroulement libre : (compétence|A|B|opération|exécuté) par pas + réponse + état final. */
    private static String freeSignature(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        StringBuilder sb = new StringBuilder();
        for (CestReasoner.StepTrace st : ep.steps) sb.append(st.skillPred).append('|').append(st.aId).append('|').append(st.bId).append('|').append(st.opPred).append('|').append(st.executed).append(';');
        sb.append(ep.finished).append('|').append(ep.executionError).append('|').append(ep.answerNode).append('|').append(ep.answer);
        for (double[] w : ep.pointerAWeights) sb.append(Arrays.hashCode(w));
        for (double[] w : ep.pointerBWeights) sb.append(Arrays.hashCode(w));
        return sb.toString();
    }

    // ------------------------------------------------------------------------------------------------ (a)
    @Test
    public void freeUnrollingIgnoresTheReferenceTrace() {
        List<GoalGenerator.GoalEpisode> eps = sample();
        List<GoldStep> absurd = List.of(new GoldStep("ARITHMETIC", Operation.MUL, 999, 998, null), new GoldStep("CONVERSION", Operation.CONV, GoldStep.resultRef(7), 12, null));
        for (int v = 0; v < 4; v++) {
            CestReasoner rr = new CestReasoner(tiny(v));
            for (GoalGenerator.GoalEpisode ge : eps) {
                CestScenario sc = ge.sc();
                String ref = freeSignature(rr, sc);
                assertEquals(ref, freeSignature(rr, withGold(sc, List.of(), new TypedAnswer(sc.answer, sc.answerFact, sc.depth))), "trace vide, variante " + v);
                assertEquals(ref, freeSignature(rr, withGold(sc, absurd, new TypedAnswer(sc.answer, sc.answerFact, sc.depth))), "trace absurde, variante " + v);
                // la trace n'est lue qu'en forçage : en forçage, elle change bien les décisions (le test (a) a donc un pouvoir discriminant)
            }
        }
    }

    @Test
    public void forcingReadsTheReferenceTraceButFreeDoesNot() {
        CestReasoner rr = new CestReasoner(tiny(0));
        GoalGenerator.GoalEpisode ge = GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-1", 3, 1, Set.of()).get(0);
        CestScenario sc = ge.sc();
        List<GoldStep> other = new ArrayList<>(sc.gold);
        other.set(0, new GoldStep("ARITHMETIC", Operation.ADD, sc.gold.get(0).a, sc.gold.get(0).a, null));           // opérande B (et opération) faux
        Tape.reset();
        CestReasoner.Episode e1 = rr.run(sc, null, CestReasoner.Mode.TF, false);
        Tape.reset();
        CestReasoner.Episode e2 = rr.run(withGold(sc, other, new TypedAnswer(sc.answer, -1, 3)), null, CestReasoner.Mode.TF, false);
        assertNotEquals(e1.values.get(e1.resultIds.get(0)), e2.values.get(e2.resultIds.get(0)),
                "en forçage la trace pilote l'exécution : le test de séparation compare bien deux régimes différents");
    }

    // ------------------------------------------------------------------------------------------------ (b)
    @Test
    public void unusedFieldsDoNotChangeTheModelResults() {
        List<GoalGenerator.GoalEpisode> eps = sample();
        for (int v = 0; v < 4; v++) {
            CestReasoner rr = new CestReasoner(tiny(v));
            for (GoalGenerator.GoalEpisode ge : eps) {
                CestScenario sc = ge.sc();
                String ref = freeSignature(rr, sc);
                assertEquals(ref, freeSignature(rr, withGold(sc, sc.gold, new TypedAnswer(null, -1, 0))));
                assertEquals(ref, freeSignature(rr, withGold(sc, sc.gold, new TypedAnswer(fr.rcrn.math.TypedValue.number(123), 2, 99))));
                // les décisions en forçage ne dépendent pas non plus de answer/answerFact/depth
                List<String> d0 = ChainEval.decisions(rr, sc, null);
                assertEquals(d0, ChainEval.decisions(rr, withGold(sc, sc.gold, new TypedAnswer(null, 5, 42)), null));
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ (c)
    private static final Path SRC = Paths.get("src/main/java/fr/rcrn");
    private static final List<String> NEURAL_PACKAGES = List.of("neural", "reasoning", "attention", "concept", "context", "graph", "skill", "focus", "math");

    private static String read(Path p) {
        try { return Files.readString(p); } catch (IOException e) { throw new RuntimeException(e); }
    }

    private static List<Path> sources(String pkg) throws IOException {
        try (Stream<Path> s = Files.walk(SRC.resolve(pkg))) { return s.filter(p -> p.toString().endsWith(".java")).collect(Collectors.toList()); }
    }

    /** Retire commentaires et littéraux de chaîne pour ne chercher que du code. */
    private static String code(String src) {
        return src.replaceAll("(?s)/\\*.*?\\*/", "").replaceAll("//[^\n]*", "").replaceAll("\"(\\\\.|[^\"\\\\])*\"", "\"\"");
    }

    @Test
    public void neuralAndReasoningCodeNeverReferencesGeneratorsCounterfactualsOrTheExecutorToSelect() throws IOException {
        List<String> forbidden = List.of("CestGenerator", "GoalGenerator", "Counterfactuals", "GoalCounterfactuals", "StopMetrics", "RecursiveTests", "GoalBenchmark", "ChainEval", "CestData");
        for (String pkg : NEURAL_PACKAGES) for (Path p : sources(pkg)) {
            String c = code(read(p));
            for (String f : forbidden) assertFalse(Pattern.compile("\\b" + f + "\\b").matcher(c).find(), p + " ne doit pas référencer " + f);
        }
        // ArithmeticExecutor : un SEUL utilisateur hors générateur/contrefactuels/diagnostics, la compétence mathématique exécutant l'opération qu'on lui donne
        List<String> users = new ArrayList<>();
        for (String pkg : List.of("neural", "reasoning", "attention", "concept", "context", "graph", "skill", "focus", "math", "evaluation", "world")) for (Path p : sources(pkg)) {
            String rel = SRC.relativize(p).toString();
            if (Pattern.compile("\\bArithmeticExecutor\\b").matcher(code(read(p))).find()) users.add(rel);
        }
        Collections.sort(users);
        assertEquals(List.of("math/ArithmeticExecutor.java", "math/MathematicalReasoningSkill.java", "world/cest/CestGenerator.java", "world/cest/GoalGenerator.java"), users,
                "ArithmeticExecutor n'est référencé que par sa compétence (exécution) et par les générateurs (oracle) : " + users);
    }

    @Test
    public void reasonerUsesTheReferenceTraceOnlyUnderForcingAndTheAnswerOnlyToGrade() throws IOException {
        String src = read(SRC.resolve("reasoning/CestReasoner.java"));
        String c = code(src);
        // sc.gold : une seule lecture dans la boucle, gardée par « tf » (tf = mode != FREE) ; GoldStep gold nul sinon
        Matcher m = Pattern.compile("sc\\.gold").matcher(c);
        List<Integer> at = new ArrayList<>();
        while (m.find()) at.add(m.start());
        assertEquals(2, at.size(), "sc.gold doit apparaître exactement 2 fois (la lecture gardée par tf et le test tf && gold == null)");
        assertTrue(c.contains("GoldStep gold = tf ? (t < sc.gold.size() ? sc.gold.get(t) : null) : null;"), "lecture de la trace gardée par le mode de forçage");
        assertTrue(c.contains("tf = mode != Mode.FREE"), "tf est faux en déroulement libre");
        // sc.answer / sc.answerFact : seulement dans le bilan final (notation), après la boucle de raisonnement
        int bilan = src.indexOf("bilan de l'épisode");
        assertTrue(bilan > 0);
        for (String f : List.of("sc.answer", "sc.answerFact", "sc.depth")) {
            Matcher mm = Pattern.compile(Pattern.quote(f) + "\\b").matcher(src);
            while (mm.find()) assertTrue(mm.start() > bilan, f + " lu avant le bilan de notation en position " + mm.start());
        }
        // les opérandes ne sont tirés de la trace (goldA/goldB) qu'en forçage ; l'opération et la compétence choisies aussi
        assertTrue(c.contains("int useSkill = tf ? goldSkill : predSkill;"));
        assertTrue(c.contains("Concept aNode = tf ? g.get(goldA) : order.get(predA);"));
        assertTrue(c.contains("Concept bNode = tf ? g.get(goldB) : order.get(predB);"));
        assertTrue(c.contains("Operation op = tf ? gold.op : predOp;"));
        // l'exécution passe par SkillExecutor avec l'opération `op` (celle du réseau en libre) : jamais par l'exécuteur arithmétique directement
        assertTrue(c.contains("SkillExecutor.run(m.skills.skill(useSkill), op, va, vb)"));
        // le moteur de zoom ne lit ni la trace ni la réponse
        String zb = code(read(SRC.resolve("neural/ZoomBinding.java")));
        for (String f : List.of("\\.gold\\b", "\\.answer\\b", "\\.answerFact\\b", "\\.depth\\b", "\\.family\\b")) assertFalse(Pattern.compile(f).matcher(zb).find(), "ZoomBinding lit " + f);
        // personne d'autre dans reasoning/neural/... n'accède aux champs de vérité du scénario (hors les deux fichiers de l'ancien raisonneur de temps / planification)
        for (String pkg : List.of("attention", "concept", "context", "graph", "skill", "focus")) for (Path p : sources(pkg))
            assertFalse(Pattern.compile("\\.(gold|answer|answerFact)\\b").matcher(code(read(p))).find(), p + " lit la vérité de terrain du scénario");
    }
}
