package fr.rcrn;

import fr.rcrn.concept.Concept;
import fr.rcrn.context.CognitiveContext;
import fr.rcrn.context.ContextTransition;
import fr.rcrn.evaluation.CestTraining;
import fr.rcrn.graph.RelationType;
import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/**
 * Démonstration CEST. TOUT ce qui est affiché provient de l'inférence réelle du modèle (contexte émergent, constituants, scores
 * d'attention, compétence, opérandes, résultats réifiés, dépendances, pile de contextes). Le validateur déterministe n'intervient
 * qu'APRÈS, pour noter.   mvn exec:java -Dexec.mainClass=fr.rcrn.CestDemo
 */
public final class CestDemo {
    private static final File MODEL = new File("experiments/models/cest_D_EMERGENT_MEMORY.json");

    static CestModel model() throws Exception {
        if (MODEL.exists()) return CestModelSerializer.load(MODEL);
        System.out.println("(modèle absent : entraînement rapide de la variante D, ~3 min)");
        CestConfig cfg = new CestConfig();
        cfg.variant = CestConfig.Variant.D_EMERGENT_MEMORY;
        CestModel m = new CestModel(cfg);
        CestTraining.train(m, new CestData(1, 300), 14, true, null);
        CestModelSerializer.save(m, MODEL);
        return m;
    }

    private static String label(CestReasoner.Episode ep, Concept c) {
        if (c.id.startsWith("F")) return c.subject + " " + c.predicate + " " + c.object;
        if (c.id.equals("G")) return "OBJECTIF " + c.name;
        if (c.id.equals("R0")) return "CONTEXTE RACINE " + c.name;
        if (c.id.equals("N0")) return "<NUL>";
        TypedValue v = ep.values.get(c.id);
        if (v != null) return "RESULTAT = " + v;
        return "CONTEXTE ÉMERGENT";
    }

    static CestScenario airportScenario() {
        CestScenario s = new CestScenario("DEMO", "ORGANISER_VOYAGE", "GOAL_ARRIVAL_TIME", "DECOLLAGE_AVION");
        s.facts.add(new CestFact("DECOLLAGE_AVION", "AT_TIME", "NUM_11", "UNIT_HEURE_ABS", TypedValue.clock(11)));
        s.facts.add(new CestFact("MARGE", "BEFORE_BY", "NUM_2", "UNIT_HEURES", TypedValue.duration(2, "HEURES")));
        s.facts.add(new CestFact("TRAJET_AEROPORT", "BEFORE_BY", "NUM_2", "UNIT_HEURES", TypedValue.duration(2, "HEURES")));
        s.facts.add(new CestFact("DEPART_TRAIN", "AT_TIME", "NUM_9", "UNIT_HEURE_ABS", TypedValue.clock(9)));
        s.follows.add(new int[] { 1, 0 });
        s.follows.add(new int[] { 2, 1 });
        s.answer = TypedValue.clock(7);
        return s;
    }

    public static void main(String[] args) throws Exception {
        CestModel m = model();
        CestReasoner rr = new CestReasoner(m);
        CestScenario sc = airportScenario();
        Tape.reset();
        CestReasoner.Episode ep = rr.runSession(CestSession.single(sc), CestReasoner.Mode.FREE, true, false).get(0);

        System.out.println("=== PREMIER SCÉNARIO : arriver à l'aéroport à temps ===");
        System.out.println("OBJECTIF :\n    " + sc.goalConcept + " pour " + sc.goalSubject);
        System.out.println("CONTEXTE ACTIF :\n    " + sc.domain);
        System.out.println("CONCEPTS :");
        for (Concept c : ep.graph.concepts()) if (c.id.startsWith("F")) System.out.println("    " + c.id + "  " + label(ep, c));
        int k = 0, resIdx = 0;
        for (CestReasoner.StepTrace st : ep.steps) {
            System.out.println("--- CYCLE " + st.step + " ---");
            if (st.contextId != null) {
                Concept c = ep.graph.get(st.contextId);
                System.out.printf("CONTEXTE ÉMERGENT :%n    %s  (porte d'acceptation %.2f)%n", c.id, st.gate);
                System.out.println("STRUCTURE DE " + c.id + " (concepts constitutifs choisis par l'attention) :");
                for (String comp : c.components) System.out.println("    " + comp + "  " + label(ep, ep.graph.get(comp)));
                for (String p : c.components) if (ep.graph.get(p).provenance != null && "EMERGE_CONTEXT".equals(ep.graph.get(p).provenance.operation()))
                    System.out.println("    (composé à partir du contexte antérieur " + p + ")");
            } else {
                System.out.println("CONTEXTE ÉMERGENT :\n    aucun nouveau nœud (porte d'acceptation " + String.format("%.2f", st.gate) + ")");
            }
            if (k < ep.pointerAWeights.size()) {
                System.out.println("ATTENTION (opérande A) — 3 concepts les plus pondérés :");
                printTop(ep, k, ep.pointerAWeights.get(k));
                System.out.println("ATTENTION (opérande B) — 3 concepts les plus pondérés :");
                printTop(ep, k, ep.pointerBWeights.get(k));
            }
            System.out.println("COMPÉTENCE SÉLECTIONNÉE :\n    " + st.skillPred);
            System.out.println("OPÉRANDES :\n    A = " + st.aId + "  " + label(ep, ep.graph.get(st.aId)) + "\n    B = " + st.bId + "  " + label(ep, ep.graph.get(st.bId)));
            System.out.println("OPÉRATION :\n    " + st.opPred);
            if (st.executed && st.opPred.equals("NONE")) System.out.println("LECTURE :\n    le concept " + st.aId + " est désigné comme réponse");
            else if (st.executed) {
                String rid = ep.resultIds.get(resIdx++);
                System.out.println("RÉIFICATION :\n    " + rid + " = " + ep.values.get(rid) + "  (dérive de " + ep.graph.targets(rid, RelationType.DERIVED_FROM) + ")");
            }
            k++;
        }
        System.out.println("PILE DE CONTEXTES (transitions) :");
        for (ContextTransition t : ep.stack.transitions()) System.out.println("    " + t.type() + " " + t.from() + " -> " + t.to());
        System.out.println("RETOUR AU CONTEXTE INITIAL :\n    " + ep.stack.peek().conceptId + (ep.returnedToRoot ? "  (pile vide hormis la racine ; " + ep.resultNodes + " résultats conservés dans le graphe)" : "  (NON revenu)"));
        System.out.println("RÉSULTAT (modèle) :\n    " + ep.answer + "  [nœud " + ep.answerNode + "]");
        System.out.println("VÉRIFICATION par le validateur déterministe : attendu " + sc.answer + " -> " + (ep.correct ? "CORRECT" : "INCORRECT"));
        System.out.println("GRAPHE : " + ep.graph.nodeCount() + " nœuds dont " + ep.contextNodes + " contextuels ; aucune boucle de dérivation : " + !ep.graph.hasCycle());

        // ------------------------------------------------------------- réutilisation d'un contexte (mémoire)
        System.out.println("\n=== SECOND SCÉNARIO : réutilisation d'un contexte construit lors d'un premier épisode ===");
        CestGenerator g = new CestGenerator(424_242);
        CestSession demo = g.convention(CestGenerator.Surface.NEW, true, 1);
        for (int attempt = 0; attempt < 20 && demo.episodes.get(0).conventionOp != Operation.SUB; attempt++) demo = g.convention(CestGenerator.Surface.NEW, true, 1);
        Tape.reset();
        List<CestReasoner.Episode> withMem = rr.runSession(demo, CestReasoner.Mode.FREE, true, false);
        Tape.reset();
        List<CestReasoner.Episode> noMem = rr.runSession(demo, CestReasoner.Mode.FREE, false, false);
        CestScenario d0 = demo.episodes.get(0), t1 = demo.episodes.get(1);
        System.out.println("ÉPISODE 1 (démonstration, opérateur explicite) :");
        for (CestFact f : d0.facts) System.out.println("    " + f);
        for (CognitiveContext c : withMem.get(0).created)
            System.out.println("CONTEXTE MÉMORISÉ : " + c.conceptId + " constituants " + c.constituents + " compétences activées " + c.skillsActivated + " (poids du réseau inchangés)");
        System.out.println("ÉPISODE 2 (inédit, aucun opérateur explicite) :");
        for (CestFact f : t1.facts) System.out.println("    " + f);
        System.out.println("CONTEXTES RAPPELÉS DE LA MÉMOIRE (poids de lecture) : " + withMem.get(1).retrievedContexts);
        System.out.println("AVEC mémoire : opération choisie " + (withMem.get(1).steps.isEmpty() ? "?" : withMem.get(1).steps.get(0).opPred) + " -> " + withMem.get(1).answer
                + "   (attendu " + t1.answer + " : " + (withMem.get(1).correct ? "CORRECT" : "INCORRECT") + ")");
        System.out.println("SANS mémoire : opération choisie " + (noMem.get(1).steps.isEmpty() ? "?" : noMem.get(1).steps.get(0).opPred) + " -> " + noMem.get(1).answer
                + "   (attendu " + t1.answer + " : " + (noMem.get(1).correct ? "CORRECT" : "INCORRECT") + ")");
        int on = 0, off = 0, n = 80;
        for (int i = 0; i < n; i++) {
            CestSession s = g.convention(CestGenerator.Surface.NEW, i % 2 == 0, 1);
            Tape.reset();
            if (rr.runSession(s, CestReasoner.Mode.FREE, true, false).get(1).correct) on++;
            Tape.reset();
            if (rr.runSession(s, CestReasoner.Mode.FREE, false, false).get(1).correct) off++;
        }
        System.out.printf("SUR %d sessions inédites : réussite avec mémoire %.1f %%, sans mémoire %.1f %% (hasard = 50 %%)%n", n, 100.0 * on / n, 100.0 * off / n);
    }

    private static void printTop(CestReasoner.Episode ep, int step, double[] w) {
        List<String> ids = ep.pointerNodes.get(step);
        Integer[] idx = new Integer[w.length];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Double.compare(w[b], w[a]));
        for (int i = 0; i < Math.min(3, idx.length); i++) {
            Concept c = ep.graph.get(ids.get(idx[i]));
            System.out.printf("    %.3f  %s  %s%n", w[idx[i]], c.id, label(ep, c));
        }
    }
}
