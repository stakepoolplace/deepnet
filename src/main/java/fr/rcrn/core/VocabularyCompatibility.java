package fr.rcrn.core;

import fr.rcrn.concept.ConceptType;
import fr.rcrn.concept.VocabEntry;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Param;

import java.util.*;

/**
 * Analyse de la compatibilité de deux vocabulaires élémentaires et migration d'une table d'embeddings vers un vocabulaire UNION qui CONSERVE les
 * indices existants (ajout, jamais renumérotation) : c'est la condition pour que les modèles entraînés restent valides dans un noyau commun.
 */
public final class VocabularyCompatibility {
    private VocabularyCompatibility() { }

    public record Report(int sizeA, int sizeB, List<String> shared, List<String> sharedWithSameIndex, List<String> typeConflicts, int unionSize) { }

    /** Indices tels que les construit ConceptEncoder : « &lt;EMPTY&gt; » d'abord, puis les entrées dans l'ordre, doublons ignorés. */
    public static List<VocabEntry> indexed(List<VocabEntry> vocab) {
        LinkedHashMap<String, VocabEntry> m = new LinkedHashMap<>();
        m.put(fr.rcrn.concept.ConceptEncoder.EMPTY, new VocabEntry(fr.rcrn.concept.ConceptEncoder.EMPTY, ConceptType.ABSTRACTION));
        for (VocabEntry e : vocab) m.putIfAbsent(e.name(), e);
        return new ArrayList<>(m.values());
    }

    public static Report analyze(List<VocabEntry> a, List<VocabEntry> b) {
        List<VocabEntry> ia = indexed(a), ib = indexed(b);
        Map<String, Integer> pa = new HashMap<>(), pb = new HashMap<>();
        for (int i = 0; i < ia.size(); i++) pa.put(ia.get(i).name(), i);
        for (int i = 0; i < ib.size(); i++) pb.put(ib.get(i).name(), i);
        List<String> shared = new ArrayList<>(), same = new ArrayList<>(), conflict = new ArrayList<>();
        for (VocabEntry e : ia) {
            Integer j = pb.get(e.name());
            if (j == null) continue;
            shared.add(e.name());
            if (j.equals(pa.get(e.name()))) same.add(e.name());
            if (ib.get(j).type() != e.type()) conflict.add(e.name() + " : " + e.type() + " / " + ib.get(j).type());
        }
        return new Report(ia.size(), ib.size(), shared, same, conflict, union(a, b).size());
    }

    /** Union qui conserve les indices du PREMIER vocabulaire ; les entrées nouvelles du second sont ajoutées à la suite. */
    public static List<VocabEntry> union(List<VocabEntry> a, List<VocabEntry> b) {
        List<VocabEntry> out = indexed(a);
        Set<String> seen = new HashSet<>();
        for (VocabEntry e : out) seen.add(e.name());
        for (VocabEntry e : indexed(b)) if (seen.add(e.name())) out.add(e);
        return out;
    }

    /**
     * Migre une table d'embeddings (une ligne par entrée de {@code oldVocab}, dans l'ordre {@link #indexed}) vers {@code newVocab} : les lignes des entrées
     * existantes sont recopiées À L'IDENTIQUE ; les entrées nouvelles reçoivent la ligne {@code fill} (par défaut : zéros).
     */
    public static Mat migrateTable(Param old, List<VocabEntry> oldVocab, List<VocabEntry> newVocab, double[] fill) {
        List<VocabEntry> io = indexed(oldVocab);
        if (old.r != io.size()) throw new IllegalArgumentException("table incompatible avec le vocabulaire : " + old.r + " lignes pour " + io.size() + " entrées");
        Map<String, Integer> where = new HashMap<>();
        for (int i = 0; i < io.size(); i++) where.put(io.get(i).name(), i);
        Mat out = new Mat(newVocab.size(), old.c);
        for (int i = 0; i < newVocab.size(); i++) {
            Integer j = where.get(newVocab.get(i).name());
            for (int k = 0; k < old.c; k++) out.v[i * old.c + k] = j != null ? old.v[j * old.c + k] : (fill == null ? 0.0 : fill[k]);
        }
        return out;
    }
}
