package fr.rcrn.cogloop.env;

import java.util.*;

/** Reservoirs de noms disjoints par jeu (identifiants de taches par syllabes, ressources, stocks). */
public final class Names {
    private Names() {}
    private static final String[][] SYL = {
        {"ba", "ko", "mi", "ta", "ru", "ne", "so", "li"},
        {"de", "fu", "ga", "hy", "jo", "pa", "qui", "xe"},
        {"ze", "wo", "vu", "yi", "cha", "dro", "sna", "ple"}};
    private static final String[][] RES = {
        {"four", "presse", "tour", "scie", "peinture", "assemblage"},
        {"fraise", "laser", "etuve", "bain", "grue", "convoyeur"},
        {"forge", "tamis", "moule", "robot", "cuve", "poste"}};
    private static final String[][] STK = {{"acier", "bois", "cuir"}, {"verre", "tissu", "resine"}, {"zinc", "papier", "cire"}};

    public static List<String> taskNames(Split s) {
        String[] y = SYL[s.ordinal()]; List<String> l = new ArrayList<>();
        for (String a : y) for (String b : y) l.add(a + b);
        return l;
    }
    public static List<String> resourceNames(Split s) { return List.of(RES[s.ordinal()]); }
    public static List<String> stockNames(Split s) { return List.of(STK[s.ordinal()]); }
}
