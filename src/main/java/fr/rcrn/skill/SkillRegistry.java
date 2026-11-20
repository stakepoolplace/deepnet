package fr.rcrn.skill;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Registre extensible des compétences. Les embeddings sont les lignes d'une table de capacité fixe : enregistrer une nouvelle
 * compétence consomme une ligne libre (initialisée aléatoirement, non entraînée tant qu'aucune expérience ne l'entraîne).
 */
public final class SkillRegistry {
    private final List<CognitiveSkill> skills = new ArrayList<>();
    private final Map<String, Integer> index = new HashMap<>();
    public final Param table;
    public final int capacity, d;

    public SkillRegistry(ParamStore ps, int d, int capacity, Random rnd) {
        this.d = d;
        this.capacity = capacity;
        this.table = ps.add(Param.normal("skill.table", capacity, d, 0.3, rnd));
    }

    public int register(CognitiveSkill s) {
        if (index.containsKey(s.id())) throw new IllegalArgumentException("compétence déjà enregistrée : " + s.id());
        if (skills.size() >= capacity) throw new IllegalStateException("registre plein (" + capacity + " compétences)");
        index.put(s.id(), skills.size());
        skills.add(s);
        return skills.size() - 1;
    }

    public int size() { return skills.size(); }
    public CognitiveSkill skill(int i) { return skills.get(i); }
    public boolean has(String id) { return index.containsKey(id); }

    public int indexOf(String id) {
        Integer i = index.get(id);
        if (i == null) throw new IllegalArgumentException("compétence inconnue : " + id);
        return i;
    }

    /** Embeddings des compétences ENREGISTRÉES uniquement [size × d]. */
    public Mat embeddings() { return Ops.sliceRows(table, 0, skills.size()); }

    public SkillEmbedding embedding(int i) { return new SkillEmbedding(skills.get(i).id(), i, Ops.sliceRows(table, i, i + 1)); }
}
