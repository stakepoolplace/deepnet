package fr.rcrn.cogloop.state;

import fr.rcrn.concept.*;
import fr.rcrn.graph.ThoughtReifier;
import fr.rcrn.neural.ad.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Représentations vectorielles associées aux éléments de l'état, calculées par les modules RCRN EXISTANTS
 * (ConceptEncoder, ConceptComposer, ThoughtReifier), non modifiés. Dans le MVP 1 les poids sont ALÉATOIRES et
 * NON ENTRAÎNÉS : les vecteurs sont stockés et exposés, mais aucune décision (rappel, vérification, sélection)
 * n'en dépend. Les vecteurs sont détachés du graphe de calcul.
 */
public final class VectorLayer {
    public final ParamStore params = new ParamStore();
    private final ConceptEncoder encoder;
    private final ConceptComposer composer;
    private final ThoughtReifier reifier;
    public final int d;

    public VectorLayer(int d, int hidden, List<String> lexicon, long seed) {
        this.d = d;
        Random rnd = new Random(seed);
        List<VocabEntry> vocab = new ArrayList<>();
        for (String n : lexicon) vocab.add(new VocabEntry(n, ConceptType.ENTITY));
        encoder = new ConceptEncoder(params, d, vocab, rnd);
        composer = new ConceptComposer(params, encoder, hidden, rnd);
        reifier = new ThoughtReifier(params, d, rnd);
    }

    public boolean knows(String name) { return encoder.has(name); }

    /** Embedding détaché [1 × d] d'un concept élémentaire, ou null s'il est hors lexique. */
    public Mat entity(String name) { return knows(name) ? encoder.embed(name).detach() : null; }

    /** Embedding détaché de la proposition (composition + réification), ou null si un composant est hors lexique. */
    public Mat proposition(Proposition p) {
        List<String> names = List.of(p.subject(), p.predicate(), p.object());
        for (String n : names) if (!knows(n)) return null;
        return reifier.project(composer.composeNames(names)).detach();
    }

    public static double cosine(Mat a, Mat b) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.v.length; i++) { dot += a.v[i] * b.v[i]; na += a.v[i] * a.v[i]; nb += b.v[i] * b.v[i]; }
        return dot / (Math.sqrt(na * nb) + 1e-12);
    }
}
