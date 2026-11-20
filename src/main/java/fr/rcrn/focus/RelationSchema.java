package fr.rcrn.focus;

import java.util.*;

/**
 * Types de relations d'un graphe de focalisation. Un type est soit HIÉRARCHIQUE (arête source -> cible : la source est plus SPÉCIFIQUE
 * que la cible, ex. « est un », « fait partie de »), soit LATÉRAL (toute autre relation, parcourue dans les deux sens).
 * Le schéma ne connaît aucun domaine : les noms ne servent qu'au débogage.
 */
public final class RelationSchema {
    private final List<String> names = new ArrayList<>();
    private final List<Boolean> hier = new ArrayList<>();

    public int register(String name, boolean hierarchical) {
        int i = names.indexOf(name);
        if (i >= 0) {
            if (hier.get(i) != hierarchical) throw new IllegalArgumentException("type déjà enregistré avec une autre nature : " + name);
            return i;
        }
        names.add(name);
        hier.add(hierarchical);
        return names.size() - 1;
    }

    public int size() { return names.size(); }
    public boolean hierarchical(int type) { return hier.get(type); }
    public String name(int type) { return names.get(type); }
    public int indexOf(String name) { return names.indexOf(name); }
}
