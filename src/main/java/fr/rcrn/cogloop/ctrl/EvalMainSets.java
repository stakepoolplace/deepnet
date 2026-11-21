package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.Instance;
import fr.rcrn.cogloop.env.eval.EvalMain;

import java.util.*;

/** Jeux du MVP 0 (sans les variantes d'entrainement) : evite de regenerer les instances EXTRA a l'evaluation. */
final class EvalMainSets {
    private EvalMainSets() {}
    static Map<String, List<Instance>> base() { return EvalMain.buildSets(DataSets.TEST_N, DataSets.SLACK); }
}
