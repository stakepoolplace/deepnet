package fr.rcrn.evaluation.baseline;

import fr.rcrn.concept.VocabEntry;
import fr.rcrn.world.*;

import java.util.*;

/** Sérialisation textuelle d'un état de monde et d'une action pour le Transformer séquentiel (baseline A de planification). */
public final class PlanningTokens {
    public static final String SEP = "<SEP>", END = "<END>", FACT = "<FACT>", GOALMARK = "<GOAL>";
    public static final int MAX_LEN = 110;
    public final List<String> vocab = new ArrayList<>();
    private final Map<String, Integer> index = new HashMap<>();

    public PlanningTokens() {
        for (String s : new String[] { SEP, END, FACT, GOALMARK }) add(s);
        for (VocabEntry e : fr.rcrn.world.WorldVocabulary.entries()) add(e.name());
    }

    private void add(String s) { if (!index.containsKey(s)) { index.put(s, vocab.size()); vocab.add(s); } }
    public int id(String s) { return index.get(s); }
    public int size() { return vocab.size(); }

    public int[] input(PlanningScenario sc, WorldState st) {
        List<Integer> t = new ArrayList<>();
        for (Fact f : st.facts()) { t.add(id(f.pred())); for (String a : f.args()) t.add(id(a)); t.add(id(FACT)); }
        t.add(id(GOALMARK));
        for (Fact f : sc.goal) { t.add(id(f.pred())); for (String a : f.args()) t.add(id(a)); t.add(id(FACT)); }
        t.add(id(SEP));
        return t.stream().mapToInt(Integer::intValue).toArray();
    }

    public int[] action(GroundAction a) {
        int[] out = new int[a.args().size() + 2];
        out[0] = id(a.schema());
        for (int i = 0; i < a.args().size(); i++) out[i + 1] = id(a.args().get(i));
        out[out.length - 1] = id(END);
        return out;
    }

    /** Action décodée depuis les jetons générés (null si le texte ne désigne aucune action instanciée du scénario). */
    public GroundAction decode(List<Integer> gen, PlanningScenario sc) {
        if (gen.isEmpty()) return null;
        String schema = vocab.get(gen.get(0));
        List<String> args = new ArrayList<>();
        for (int i = 1; i < gen.size(); i++) { String s = vocab.get(gen.get(i)); if (s.equals(END)) break; args.add(s); }
        GroundAction a = new GroundAction(schema, List.copyOf(args));
        return sc.actions.contains(a) ? a : null;
    }
}
