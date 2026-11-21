package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.*;
import java.util.*;
import java.util.regex.*;

/**
 * Format compact du Transformer local. Les identifiants de taches/ressources/stocks sont remplaces par des ALIAS de fente (T1..T64, R1..R8,
 * S1..S4) tires au hasard par episode : un vocabulaire ferme appris sur l'entrainement peut ainsi representer des identifiants inedits.
 * Les nombres sont decoupes en chiffres. Aucune information de solution : seulement l'enonce, les evenements, l'etat extrait du texte, et le
 * plan textuel eventuel produit par le modele lui-meme.
 */
public final class LocalFormat {
    public static final int TASK_SLOTS = 64, RES_SLOTS = 8, STK_SLOTS = 4;
    private final Map<String, String> alias = new HashMap<>(), back = new HashMap<>();
    private final Statement st;

    public LocalFormat(Statement st, long seed) {
        this.st = st;
        Random rng = new Random(seed);
        assign(st.tasks().stream().map(TaskSpec::id).toList(), "T", TASK_SLOTS, rng);
        assign(st.resources().stream().map(ResourceSpec::id).toList(), "R", RES_SLOTS, rng);
        assign(st.stocks().stream().map(StockSpec::id).toList(), "S", STK_SLOTS, rng);
    }
    private void assign(List<String> ids, String prefix, int slots, Random rng) {
        if (ids.size() > slots) throw new IllegalArgumentException("trop d'elements pour " + prefix + " : " + ids.size());
        List<Integer> p = new ArrayList<>(); for (int i = 1; i <= slots; i++) p.add(i);
        Collections.shuffle(p, rng);
        for (int i = 0; i < ids.size(); i++) { String a = prefix + p.get(i); alias.put(ids.get(i), a); back.put(a, ids.get(i)); }
    }
    public String a(String id) { return alias.get(id); }
    public String original(String aliasTok) { return back.get(aliasTok); }
    public boolean isTaskAlias(String tok) { return tok.startsWith("T") && back.containsKey(tok) && st.taskIndex(back.get(tok)) >= 0; }

    public static List<String> structuralVocabulary() {
        List<String> v = new ArrayList<>();
        for (int i = 1; i <= TASK_SLOTS; i++) v.add("T" + i);
        for (int i = 1; i <= RES_SLOTS; i++) v.add("R" + i);
        for (int i = 1; i <= STK_SLOTS; i++) v.add("S" + i);
        for (int d = 0; d <= 9; d++) v.add("" + d);
        v.addAll(List.of("START", "ABORT", "WAIT", "act", "plan", "now", "goal", "dl", "tbl", "ev", "mem", "pre", "end", "mo", "co", "pr", "done", "run", "void", "cap",
                "stk", "dly", "rst", "left", "use", "none", "d", "e", ";", "|"));
        return v;
    }

    static void digits(List<String> out, int n) { for (char c : Integer.toString(n).toCharArray()) out.add(String.valueOf(c)); }

    /** Une ligne de texte -> jetons (ids aliases, chiffres separes, mots en minuscules, ponctuation ignoree). */
    public List<String> line(String text) {
        List<String> out = new ArrayList<>();
        Matcher m = Pattern.compile("[A-Za-z0-9_-]+").matcher(text);
        while (m.find()) {
            String w = m.group();
            String al = alias.get(w);
            if (al != null) out.add(al);
            else if (w.chars().allMatch(Character::isDigit)) for (char c : w.toCharArray()) out.add(String.valueOf(c));
            else out.add(w.toLowerCase(Locale.ROOT));
        }
        return out;
    }

    private void header(List<String> o, String kind, int time, List<String> goal, int deadline) {
        o.add("act"); o.add(kind); o.add("now"); digits(o, time); o.add("goal"); for (String g : goal) o.add(a(g)); o.add("dl"); digits(o, deadline); o.add("|");
    }
    private void table(List<String> o) {
        o.add("tbl");
        for (TaskSpec t : st.tasks()) {
            o.add(a(t.id())); o.add("pre"); for (String p : t.prerequisites()) o.add(a(p)); o.add("end");
            for (Mode m : t.modes()) {
                o.add("mo"); digits(o, m.duration());
                int[] d = m.demand(); for (int r = 0; r < d.length; r++) if (d[r] > 0) { o.add(a(st.resources().get(r).id())); digits(o, d[r]); }
            }
            for (int s = 0; s < st.stocks().size(); s++) if (t.consumes()[s] > 0) { o.add("co"); o.add(a(st.stocks().get(s).id())); digits(o, t.consumes()[s]); }
            for (int s = 0; s < st.stocks().size(); s++) if (t.produces()[s] > 0) { o.add("pr"); o.add(a(st.stocks().get(s).id())); digits(o, t.produces()[s]); }
            o.add(";");
        }
        o.add("|");
    }
    private void memory(List<String> o, StateView v) {
        o.add("mem"); o.add("done"); for (String x : v.done()) o.add(a(x));
        o.add("void"); for (String x : v.voided()) o.add(a(x));
        o.add("run"); for (StateView.Running r : v.running()) { o.add(a(r.task())); digits(o, r.mode()); o.add("left"); digits(o, r.remaining()); o.add(";"); }
        o.add("cap"); v.capacity().forEach((k, c) -> { o.add(a(k)); digits(o, c); o.add("use"); digits(o, v.usage().get(k)); });
        o.add("stk"); v.stock().forEach((k, c) -> { o.add(a(k)); digits(o, Math.max(0, c)); });
        o.add("dly"); v.delays().forEach((k, c) -> { o.add(a(k)); digits(o, c); });
        o.add("rst"); v.restoreAt().forEach((k, c) -> { o.add(a(k)); digits(o, c); });
        o.add("|");
    }

    /** Entree du modele pour une requete (ACTION ou PLAN). */
    public String encode(Prompt p) {
        List<String> o = new ArrayList<>();
        if (p.kind().equals("PLAN")) {
            header(o, "p", 0, p.statement().goal(), p.statement().deadline());
            table(o);
        } else if (!p.memoryArm()) {
            StateView none = null;
            header(o, "d", p.time(), p.statement().goal(), p.statement().deadline());
            table(o);
            o.add("ev"); for (String l : p.historyLines()) { o.addAll(line(l)); o.add(";"); }
        } else {
            StateView v = p.memoryState();
            header(o, "e", p.time(), v.goal(), v.deadline());
            o.add("plan"); o.addAll(line(p.planText())); o.add("|");
            memory(o, v);
            o.add("ev"); for (String l : p.historyLines()) { o.addAll(line(l)); o.add(";"); }
        }
        return String.join(" ", o);
    }
    public String encodeAction(Action a) {
        return switch (a.type()) { case WAIT -> "WAIT"; case ABORT -> "ABORT " + a(a.task()); case START -> "START " + a(a.task()) + " " + a.mode(); };
    }
    /** Plan textuel (identifiants reels) -> cible du modele (alias). Format du plan : "<tache> <mode> <tache> <mode> ...". */
    public String encodePlan(String planText) { return String.join(" ", line(planText)); }

    /** Jetons de sortie -> texte avec identifiants reels. */
    public String decodeToText(List<String> toks, boolean plan) {
        StringBuilder sb = new StringBuilder();
        for (String t : toks) {
            String o = back.get(t);
            sb.append(o != null ? o : t);
            sb.append(' ');
        }
        return sb.toString().trim();
    }
    public Set<String> taskAliases() { Set<String> s = new LinkedHashSet<>(); for (TaskSpec t : st.tasks()) s.add(a(t.id())); return s; }
    public int modesOf(String aliasTok) { return st.tasks().get(st.taskIndex(back.get(aliasTok))).modes().size(); }
}
