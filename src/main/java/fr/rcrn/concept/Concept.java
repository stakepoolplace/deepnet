package fr.rcrn.concept;

import fr.rcrn.neural.ad.Mat;

import java.util.ArrayList;
import java.util.List;

/**
 * Nœud du graphe conceptuel. Le raisonnement manipule {@link #embedding}, jamais le nom (le nom sert à l'inspection).
 * Les champs subject/predicate/object décrivent la structure INTERPRÉTABLE d'une proposition (utilisée par le
 * validateur symbolique, pas par le moteur neuronal).
 */
public final class Concept {
    public final String id;
    public final String name;
    public final ConceptType type;
    public EpistemicStatus status;
    public double confidence = 1.0;
    /** Embedding (nœud de calcul tant que l'épisode est en cours ; détaché après sérialisation). */
    public Mat embedding;
    public final List<String> components = new ArrayList<>();
    public Provenance provenance;
    public String subject, predicate, object;
    /** Lecture décodée (valeur temporelle) : jamais réinjectée dans le raisonnement neuronal. */
    public Integer decodedValue;
    public int depth;

    public Concept(String id, String name, ConceptType type, EpistemicStatus status, Mat embedding) {
        this.id = id;
        this.name = name;
        this.type = type;
        this.status = status;
        this.embedding = embedding;
    }

    public boolean isActive() { return status != EpistemicStatus.INVALIDATED; }

    public boolean isDerived() { return provenance != null; }

    @Override
    public String toString() { return id + ":" + name + "[" + type + "," + status + "]"; }
}
