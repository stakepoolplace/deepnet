package fr.rcrn.cogloop.memory;

import java.util.Arrays;

/**
 * Un episode = situation, objectif, decision, consequence observee, provenance. Immuable. Il ne contient JAMAIS d'etiquette propre,
 * d'indicateur de bruit ni d'information sur le futur : seulement ce qui est observable a l'ecriture.
 * goalUtility = proxy calcule de l'utilite pour le but (fourni par l'adaptateur du domaine).
 */
public final class EpisodeRecord {
    /** source = origine de la decision (agent) ; ref = identifiant de l'instance/du contexte ; step = pas dans la trajectoire ; streamIndex = rang d'arrivee. */
    public record Provenance(String source, String ref, int step, long streamIndex) {}

    public final String id;
    private final double[] situation, goal, decision;
    public final double consequence;
    public final double goalUtility;
    public final Provenance provenance;

    public EpisodeRecord(String id, double[] situation, double[] goal, double[] decision, double consequence, double goalUtility, Provenance provenance) {
        if (id == null || provenance == null) throw new IllegalArgumentException("id et provenance obligatoires");
        for (double[] a : new double[][] { situation, goal, decision })
            for (double x : a) if (Double.isNaN(x) || Double.isInfinite(x)) throw new IllegalArgumentException("trait non fini");
        if (Double.isNaN(consequence) || Double.isNaN(goalUtility)) throw new IllegalArgumentException("consequence/utilite NaN");
        this.id = id; this.situation = situation.clone(); this.goal = goal.clone(); this.decision = decision.clone();
        this.consequence = consequence; this.goalUtility = goalUtility; this.provenance = provenance;
    }

    public double[] situation() { return situation.clone(); }
    public double[] goal() { return goal.clone(); }
    public double[] decision() { return decision.clone(); }

    /** Vecteur d'entree (situation | objectif | decision) du modele associatif. */
    public double[] vector() {
        double[] v = new double[situation.length + goal.length + decision.length];
        System.arraycopy(situation, 0, v, 0, situation.length);
        System.arraycopy(goal, 0, v, situation.length, goal.length);
        System.arraycopy(decision, 0, v, situation.length + goal.length, decision.length);
        return v;
    }

    @Override public String toString() { return id + "@" + provenance.source() + "#" + provenance.streamIndex() + " y=" + consequence + " " + Arrays.toString(decision); }
}
