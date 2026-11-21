package fr.rcrn.cogloop.state;

/** Nature d'une source. Seule OBSERVATION peut fonder un FACT ; une VERBALISATION ne produit jamais que des hypothèses. */
public enum SourceKind { OBSERVATION, VERBALIZATION, DERIVATION, SPECIFICATION }
