package fr.rcrn.graph;

public enum RelationType {
    IS_A, PART_OF, LOCATED_IN, AGENT_OF, OBJECT_OF, REQUIRES, PRECONDITION_OF, EFFECT_OF,
    BEFORE, AFTER, CAUSES, NEGATES, HAS_DURATION, DERIVED_FROM,
    /** Méta-relations (métacognition fonctionnelle) : une proposition qui porte sur une autre. */
    CONFIRMS, REFUTES, ABOUT
}
