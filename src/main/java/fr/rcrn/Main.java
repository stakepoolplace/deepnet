package fr.rcrn;

import fr.rcrn.concept.Concept;
import fr.rcrn.evaluation.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.*;
import fr.rcrn.world.*;

import java.io.File;
import java.util.*;

/**
 * Démonstration console. Toutes les lignes affichées proviennent de l'INFÉRENCE réelle du modèle (concepts activés,
 * pensées, concepts réifiés, valeurs décodées). Le validateur (oracle) n'est utilisé qu'APRÈS, pour noter le résultat.
 *
 *   mvn exec:java -Dexec.mainClass=fr.rcrn.Main                       # démonstration
 *   mvn exec:java -Dexec.mainClass=fr.rcrn.Main -Dexec.args="train"   # (ré)entraîne le modèle de démonstration
 *   mvn exec:java -Dexec.mainClass=fr.rcrn.Main -Dexec.args="benchmark temporal --seeds 3"
 */
public final class Main {
    private static final File MODEL = new File("experiments/models/rcrn_demo.json");

    public static void main(String[] args) throws Exception {
        String cmd = args.length > 0 ? args[0] : "demo";
        switch (cmd) {
            case "train" -> trainDemo();
            case "benchmark" -> BenchmarkRunner.main(Arrays.copyOfRange(args, 1, args.length));
            case "cest-demo" -> CestDemo.main(new String[0]);
            default -> demo();
        }
    }

    static RcrnModel trainDemo() throws Exception {
        RcrnConfig cfg = new RcrnConfig();
        RcrnModel m = new RcrnModel(cfg);
        ExperimentData data = new ExperimentData(1, 800);
        System.out.println("Entraînement du modèle de démonstration (" + m.parameterCount() + " paramètres, 30 epochs)...");
        ModelTrainer.train(m.ps, ModelTrainer.temporalSamples(m, data.train), 30, cfg.batchSize, cfg.lr, cfg.clipNorm, 1,
                ps -> EvaluationMetrics.temporal(m, data.validation).accuracy(), 5,
                s -> System.out.println("  " + s));
        ModelSerializer.save(m, MODEL);
        System.out.println("Modèle sauvegardé : " + MODEL);
        return m;
    }

    static void demo() throws Exception {
        RcrnModel m = MODEL.exists() ? ModelSerializer.load(MODEL) : trainDemo();
        // Scénario du cahier des charges : décollage à 11H, marge de 2H, trajet de 2H -> heure de départ au plus tard.
        TemporalScenario sc = new TemporalScenario(WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenario.Direction.BACKWARD,
                "DECOLLAGE_AVION", 11, 2, false);
        sc.facts.add(new TemporalScenario.DurationFact("MARGE_AVANT_DECOLLAGE", 2, true, 1));
        sc.facts.add(new TemporalScenario.DurationFact("ATTENTE_TAXI", 3, false, -1));
        sc.facts.add(new TemporalScenario.DurationFact("TRAJET_MAISON_AEROPORT", 2, true, 2));
        sc.gold.add(new TemporalScenario.GoldStep(1, 11, 2, 9, true));
        sc.gold.add(new TemporalScenario.GoldStep(2, 9, 2, 7, true));

        Tape.reset();
        RecursiveReasoner rr = new RecursiveReasoner(m);
        RecursiveReasoner.Result r = rr.run(sc, false);
        ConceptGraph g = r.graph;

        System.out.println("OBJECTIF :\n    " + sc.goalConcept() + " pour l'événement " + sc.anchorEvent + " à " + TemporalOracle.format(sc.anchorHour));
        System.out.println("ÉTAT :\n    domaine " + sc.domain + ", " + g.nodeCount() + " concepts initiaux dans le graphe");
        System.out.println("FAITS (propositions composées par le réseau) :");
        for (Concept c : g.concepts()) if (!c.isDerived() && c.subject != null) System.out.println("    " + c.id + " = " + c.subject + " " + c.predicate + " " + c.object);
        int k = 0;
        for (Thought t : r.thoughts) {
            Concept c = g.get(t.newConceptId());
            Concept time = g.get(t.timeOperandId()), dur = g.get(t.durationOperandId());
            System.out.printf("PENSÉE %d :%n    COMPOSE(%s [%s], %s [%s], %s)%n", ++k, time.id, label(time), dur.id, label(dur), t.subtract() ? "AVANT_DE" : "APRÈS");
            System.out.printf("RÉIFICATION :%n    création du concept %s (statut %s, plausibilité estimée %.2f, profondeur de dérivation %d)%n",
                    c.id, c.status, t.plausibility(), g.derivationDepth(c.id));
            System.out.printf("    valeur lue sur son embedding : %s%s%n", TemporalOracle.format(t.decodedValue()),
                    t.reusedDerivedConcept() ? "  (réutilise un concept dérivé)" : "");
        }
        System.out.println(r.stoppedByNull ? "ARRÊT : le pointeur de durée a désigné <NULL> (plus rien à composer)" : "ARRÊT : limite d'étapes atteinte");
        System.out.println("RÉSULTAT (modèle) :\n    Départ à " + TemporalOracle.format(r.answer));
        int expected = TemporalOracle.solve(sc);
        System.out.println("VÉRIFICATION par le validateur déterministe : attendu " + TemporalOracle.format(expected) + " -> "
                + (expected == r.answer ? "CORRECT" : "INCORRECT (les pensées ci-dessus sont celles réellement produites)"));
        System.out.println("GRAPHE : " + g.nodeCount() + " nœuds, " + g.relations().size() + " relations, aucune boucle de dérivation : " + !g.hasCycle());
    }

    private static String label(Concept c) {
        if (c.isDerived()) return "pensée, lue " + (c.decodedValue == null ? "?" : TemporalOracle.format(c.decodedValue));
        return c.subject + " " + c.object;
    }
}
