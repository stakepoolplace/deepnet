package fr.rcrn.cogloop.env;

/** Formes de graphe de dependances. LATTICE et SKIP sont reservees au TEST ; INTREE a la VALIDATION ; les 3 premieres servent a l'entrainement. */
public enum Family { CHAIN_FORK, LAYERED, DIAMOND, INTREE, LATTICE, SKIP }
