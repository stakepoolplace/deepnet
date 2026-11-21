package fr.rcrn.cogloop.env;

/** Instance generee. Seul scenario.statement (+ le flux d'evenements) est destine aux agents ; le reste est metadonnee d'evaluation. */
public final class Instance {
    public final String id;
    public final Split split;
    public final Family family;
    public final Scenario scenario;
    public final long signature;
    public final int nNeeded;        // taches de la fermeture de l'objectif initial
    public final int optimum;        // T* retrospectif prouve
    public final int nominalOptimum; // T0 sans evenement
    public final double slack;
    public final long oracleEvaluations;
    public final String profile;

    public Instance(String id, Split split, Family family, Scenario scenario, long signature, int nNeeded, int optimum, int nominalOptimum,
                    double slack, long oracleEvaluations, String profile) {
        this.id = id; this.split = split; this.family = family; this.scenario = scenario; this.signature = signature; this.nNeeded = nNeeded;
        this.optimum = optimum; this.nominalOptimum = nominalOptimum; this.slack = slack; this.oracleEvaluations = oracleEvaluations; this.profile = profile;
    }
    public Statement statement() { return scenario.statement; }
}
