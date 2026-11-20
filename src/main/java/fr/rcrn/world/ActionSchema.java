package fr.rcrn.world;

import java.util.List;

/**
 * Schéma d'action : types des paramètres, préconditions (positives ou négatives), effets, durée.
 * Les motifs référencent les paramètres par "$i" ; toute autre valeur est une constante.
 */
public final class ActionSchema {
    public record Pattern(String pred, List<String> args, boolean negated) { }

    public final String name;
    public final List<String> paramTypes;
    public final List<Pattern> preconditions, add, del;
    public final int durationHours;

    public ActionSchema(String name, List<String> paramTypes, List<Pattern> pre, List<Pattern> add, List<Pattern> del, int durationHours) {
        this.name = name; this.paramTypes = paramTypes; this.preconditions = pre; this.add = add; this.del = del;
        this.durationHours = durationHours;
    }

    static Pattern p(String pred, String... args) { return new Pattern(pred, List.of(args), false); }
    static Pattern not(String pred, String... args) { return new Pattern(pred, List.of(args), true); }

    public Fact instantiate(Pattern pt, List<String> binding) {
        String[] a = new String[pt.args().size()];
        for (int i = 0; i < a.length; i++) {
            String s = pt.args().get(i);
            a[i] = s.startsWith("$") ? binding.get(Integer.parseInt(s.substring(1))) : s;
        }
        return Fact.of(pt.pred(), a);
    }
}
