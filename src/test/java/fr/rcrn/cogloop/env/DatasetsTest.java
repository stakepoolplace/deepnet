package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import org.junit.jupiter.api.Test;

/** Disjonction par signature, identifiants/ressources inedits, tailles de test > entrainement, formes inedites ; determinisme. */
public class DatasetsTest {
    static List<Instance> train, val, cal, test;
    static {
        Set<Long> trSig = new HashSet<>(), vSig = new HashSet<>();
        train = Datasets.train(30, 0.2, trSig);
        val = Datasets.validationId(15, 0.2, trSig, vSig);
        cal = Datasets.validationCal(10, 10, 0.2, trSig, vSig);
        Set<Long> forb = new HashSet<>(trSig); forb.addAll(vSig);
        test = Datasets.test(12, 10, 0.2, forb);
    }

    @Test void signaturesDisjointes() {
        Set<Long> a = sig(train), b = sig(val), c = sig(cal), d = sig(test);
        for (Set<Long> x : List.of(a, b, c, d)) assertFalse(x.isEmpty());
        assertTrue(Collections.disjoint(a, b)); assertTrue(Collections.disjoint(a, c)); assertTrue(Collections.disjoint(a, d));
        assertTrue(Collections.disjoint(b, c)); assertTrue(Collections.disjoint(b, d)); assertTrue(Collections.disjoint(c, d));
        assertEquals(train.size(), a.size(), "pas de doublon intra-jeu"); assertEquals(test.size(), d.size());
    }
    @Test void identifiantsEtRessourcesInedits() {
        Set<String> tr = names(train), te = names(test), va = names(val);
        assertTrue(Collections.disjoint(tr, te)); assertTrue(Collections.disjoint(tr, va)); assertTrue(Collections.disjoint(va, te));
    }
    @Test void taillesEtFormesInedites() {
        int maxTrain = train.stream().mapToInt(i -> i.nNeeded).max().getAsInt();
        int minTest = test.stream().mapToInt(i -> i.nNeeded).min().getAsInt();
        assertTrue(minTest > maxTrain, "test " + minTest + " > train " + maxTrain);
        Set<Family> ft = new HashSet<>(), fte = new HashSet<>();
        train.forEach(i -> ft.add(i.family)); test.forEach(i -> fte.add(i.family));
        assertTrue(ft.stream().allMatch(f -> f == Family.CHAIN_FORK || f == Family.LAYERED || f == Family.DIAMOND));
        assertTrue(fte.contains(Family.LATTICE) || fte.contains(Family.SKIP), "formes inedites presentes au test");
        assertFalse(ft.contains(Family.LATTICE) || ft.contains(Family.SKIP));
        // aucun graphe d'entrainement n'a la structure d'un test (signature) : deja verifie ; les formes LATTICE/SKIP sont absentes de train ET val
        assertTrue(val.stream().noneMatch(i -> i.family == Family.LATTICE || i.family == Family.SKIP));
    }
    @Test void instancesMultiEtapesAvecTachesInutiles() {
        for (Instance in : concat()) {
            assertTrue(in.nNeeded >= 4);
            assertTrue(in.optimum >= 4);
            int needed = in.nNeeded, all = in.statement().tasks().size();
            assertTrue(all > needed, "des taches inutiles (distracteurs) sont presentes");
        }
    }
    @Test void generateursDeterministes() {
        List<Instance> a = Datasets.train(5, 0.2, new HashSet<>()), b = Datasets.train(5, 0.2, new HashSet<>());
        for (int i = 0; i < 5; i++) {
            assertEquals(Renderer.statementStructured(a.get(i).statement()), Renderer.statementStructured(b.get(i).statement()));
            assertEquals(a.get(i).scenario.script, b.get(i).scenario.script);
            assertEquals(a.get(i).signature, b.get(i).signature);
            assertEquals(a.get(i).optimum, b.get(i).optimum);
        }
        assertNotEquals(a.get(0).signature, a.get(1).signature);
    }
    @Test void episodeDeterministe() {
        Instance in = test.get(0);
        EpisodeResult r1 = Episode.run(in.scenario, in.id, new fr.rcrn.cogloop.env.agent.SearchAgent(300), 3, Renderer.Paraphrases.TRAIN, 1);
        EpisodeResult r2 = Episode.run(in.scenario, in.id, new fr.rcrn.cogloop.env.agent.SearchAgent(300), 3, Renderer.Paraphrases.TRAIN, 1);
        assertEquals(r1.log(), r2.log());
        EpisodeResult a1 = Episode.run(in.scenario, in.id, new fr.rcrn.cogloop.env.agent.RandomValidAgent(), 4, Renderer.Paraphrases.TRAIN, 1);
        EpisodeResult a2 = Episode.run(in.scenario, in.id, new fr.rcrn.cogloop.env.agent.RandomValidAgent(), 4, Renderer.Paraphrases.TRAIN, 1);
        assertEquals(a1.log(), a2.log());
    }
    @Test void marginChangeSeulementLEcheance() {
        Instance in = train.get(0), w = Generator.withSlack(in, 1.0);
        assertEquals(in.signature, w.signature);
        assertEquals(in.optimum, w.optimum);
        assertTrue(w.statement().deadline() >= in.statement().deadline());
        assertEquals(Renderer.statementStructured(in.statement()).subList(0, in.statement().tasks().size()),
                     Renderer.statementStructured(w.statement()).subList(0, in.statement().tasks().size()));
    }

    private List<Instance> concat() { List<Instance> l = new ArrayList<>(train); l.addAll(val); l.addAll(cal); l.addAll(test); return l; }
    private static Set<Long> sig(List<Instance> l) { Set<Long> s = new HashSet<>(); l.forEach(i -> s.add(i.signature)); return s; }
    private static Set<String> names(List<Instance> l) {
        Set<String> s = new HashSet<>();
        for (Instance i : l) { i.statement().tasks().forEach(t -> s.add(t.id())); i.statement().resources().forEach(r -> s.add(r.id())); i.statement().stocks().forEach(x -> s.add(x.id())); }
        return s;
    }
}
