package fr.rcrn.cogloop.env;

import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Rendu des evenements : structure (cle=valeur, parsable exactement) ET paraphrases textuelles (5 variantes par type, memes champs).
 * Variantes 0..2 = ensemble ENTRAINEMENT ; 3..4 = ensemble INEDIT (transfert de formulation). Les gabarits servent aussi a l'extraction par motifs.
 */
public final class Renderer {
    private Renderer() {}

    public enum Paraphrases { TRAIN(new int[]{0, 1, 2}), HELDOUT(new int[]{3, 4}), ALL(new int[]{0, 1, 2, 3, 4});
        public final int[] variants; Paraphrases(int[] v) { variants = v; } }

    /** Gabarits : TEMPLATES.get(type)[variante]. Placeholders : t r a d x m add drop dl why act. */
    public static final Map<EventType, String[]> TEMPLATES = new EnumMap<>(EventType.class);
    static {
        TEMPLATES.put(EventType.RESOURCE_DOWN, new String[]{
            "Au temps {t}, la ressource {r} tombe a une capacite de {a} pendant {d} unites de temps.",
            "Panne : {r} n'offre plus que {a} unite(s) de capacite pendant {d} unites a partir du temps {t}.",
            "[{t}] {r} est reduite a {a} pour {d} tours.",
            "Alerte a t={t} : l'equipement {r} est degrade, capacite residuelle {a}, retour a la normale dans {d} unites.",
            "Pendant les {d} prochaines unites de temps, {r} ne pourra fournir que {a} (constate au temps {t})."});
        TEMPLATES.put(EventType.RESOURCE_UP, new String[]{
            "Au temps {t}, la ressource {r} retrouve sa capacite de {a}.",
            "Fin de panne : {r} est de nouveau a pleine capacite ({a}) au temps {t}.",
            "[{t}] {r} est restauree a {a}.",
            "A t={t}, l'equipement {r} est repare : capacite {a}.",
            "{r} remonte a {a} unites de capacite, constate au temps {t}."});
        TEMPLATES.put(EventType.TASK_CANCELLED, new String[]{
            "Au temps {t}, la tache {x} est annulee.",
            "Annulation : {x} n'est plus a faire (temps {t}).",
            "[{t}] {x} annulee.",
            "A t={t}, le client retire la tache {x} du projet.",
            "On abandonne definitivement {x}, decision prise au temps {t}."});
        TEMPLATES.put(EventType.TASK_DELAYED, new String[]{
            "Au temps {t}, la tache {x} subit un retard de {d} unites de temps.",
            "Retard : {x} prendra {d} unites de plus (annonce au temps {t}).",
            "[{t}] {x} retardee de {d}.",
            "A t={t}, un incident allonge la tache {x} de {d} unites.",
            "La duree de {x} augmente de {d} unites, constate au temps {t}."});
        TEMPLATES.put(EventType.GOAL_CHANGE, new String[]{
            "Au temps {t}, l'objectif change : a ajouter {add} ; a retirer {drop} ; nouvelle echeance {dl}.",
            "Nouvelle consigne (temps {t}) : ajouter {add}, retirer {drop}, echeance {dl}.",
            "[{t}] objectif : +{add} -{drop} echeance {dl}.",
            "A t={t}, la direction revoit le but : il faut desormais aussi {add}, et plus {drop} ; l'echeance devient {dl}.",
            "Revision du perimetre au temps {t} : s'ajoutent {add}, sortent {drop}, delai {dl}."});
        TEMPLATES.put(EventType.TASK_STARTED, new String[]{
            "Au temps {t}, la tache {x} demarre en mode {m}.",
            "Lancement de {x} (mode {m}) au temps {t}.",
            "[{t}] {x} demarree, mode {m}.",
            "A t={t}, on commence {x} avec le mode {m}.",
            "{x} est en cours depuis le temps {t} (mode {m})."});
        TEMPLATES.put(EventType.TASK_COMPLETED, new String[]{
            "Au temps {t}, la tache {x} est terminee.",
            "Fin de {x} au temps {t}.",
            "[{t}] {x} terminee.",
            "A t={t}, {x} est achevee.",
            "{x} est finie, constate au temps {t}."});
        TEMPLATES.put(EventType.TASK_ABORTED, new String[]{
            "Au temps {t}, la tache {x} est interrompue (motif {why}).",
            "Interruption de {x} au temps {t}, motif {why}.",
            "[{t}] {x} interrompue ({why}).",
            "A t={t}, on stoppe {x} ; raison : {why}.",
            "{x} s'arrete au temps {t} pour la raison {why}."});
        TEMPLATES.put(EventType.ACTION_REJECTED, new String[]{
            "Au temps {t}, l'action \"{act}\" est refusee (motif {why}).",
            "Refus de \"{act}\" au temps {t}, motif {why}.",
            "[{t}] refus : {act} ({why}).",
            "A t={t}, impossible d'executer \"{act}\" ; raison : {why}.",
            "L'ordre \"{act}\" ne peut pas etre execute (temps {t}, raison {why})."});
    }

    // ---- rendu structure -------------------------------------------------------------------------------------------
    public static String structured(Event e) {
        StringBuilder sb = new StringBuilder("[t=").append(e.time).append("] ").append(e.type);
        switch (e.type) {
            case RESOURCE_DOWN -> sb.append(" resource=").append(e.resource).append(" capacity=").append(e.amount).append(" duration=").append(e.duration);
            case RESOURCE_UP -> sb.append(" resource=").append(e.resource).append(" capacity=").append(e.amount);
            case TASK_CANCELLED, TASK_COMPLETED -> sb.append(" task=").append(e.task);
            case TASK_DELAYED -> sb.append(" task=").append(e.task).append(" extra=").append(e.duration);
            case GOAL_CHANGE -> sb.append(" add=").append(String.join(",", e.add)).append(" drop=").append(String.join(",", e.drop)).append(" deadline=").append(e.newDeadline);
            case TASK_STARTED -> sb.append(" task=").append(e.task).append(" mode=").append(e.mode);
            case TASK_ABORTED -> sb.append(" task=").append(e.task).append(" reason=").append(e.reason);
            case ACTION_REJECTED -> sb.append(" reason=").append(e.reason).append(" action=").append(e.action.replace(' ', '_'));
        }
        return sb.toString();
    }

    private static final Pattern STRUCT = Pattern.compile("^\\[t=(\\d+)\\] ([A-Z_]+)(.*)$");
    /** Inverse exact de structured(). */
    public static Event parseStructured(String line) {
        Matcher m = STRUCT.matcher(line);
        if (!m.matches()) throw new IllegalArgumentException(line);
        int t = Integer.parseInt(m.group(1));
        EventType type = EventType.valueOf(m.group(2));
        Map<String, String> kv = new HashMap<>();
        for (String tok : m.group(3).trim().split(" ")) { if (tok.isEmpty()) continue; int i = tok.indexOf('='); kv.put(tok.substring(0, i), tok.substring(i + 1)); }
        return switch (type) {
            case RESOURCE_DOWN -> Event.resourceDown(t, kv.get("resource"), Integer.parseInt(kv.get("capacity")), Integer.parseInt(kv.get("duration")));
            case RESOURCE_UP -> Event.resourceUp(t, kv.get("resource"), Integer.parseInt(kv.get("capacity")));
            case TASK_CANCELLED -> Event.taskCancelled(t, kv.get("task"));
            case TASK_COMPLETED -> Event.taskCompleted(t, kv.get("task"));
            case TASK_DELAYED -> Event.taskDelayed(t, kv.get("task"), Integer.parseInt(kv.get("extra")));
            case GOAL_CHANGE -> Event.goalChange(t, splitList(kv.get("add")), splitList(kv.get("drop")), Integer.parseInt(kv.get("deadline")));
            case TASK_STARTED -> Event.taskStarted(t, kv.get("task"), Integer.parseInt(kv.get("mode")));
            case TASK_ABORTED -> Event.taskAborted(t, kv.get("task"), kv.get("reason"));
            case ACTION_REJECTED -> {
                Action a = parseAction(kv.get("action").replace('_', ' '));
                yield Event.rejected(t, kv.get("reason"), a);
            }
        };
    }
    private static List<String> splitList(String s) { return s == null || s.isEmpty() ? List.of() : List.of(s.split(",")); }

    public static Action parseAction(String s) {
        String[] p = s.trim().split("\\s+");
        return switch (p[0]) {
            case "WAIT" -> Action.WAIT;
            case "ABORT" -> Action.abort(p[1]);
            case "START" -> Action.start(p[1], p.length >= 4 ? Integer.parseInt(p[3]) : 0);
            default -> throw new IllegalArgumentException(s);
        };
    }

    // ---- rendu textuel ---------------------------------------------------------------------------------------------
    static String list(List<String> l) { return l.isEmpty() ? "aucune" : String.join(", ", l); }

    public static Map<String, String> fields(Event e) {
        Map<String, String> f = new HashMap<>();
        f.put("t", Integer.toString(e.time));
        if (e.resource != null) f.put("r", e.resource);
        if (e.task != null) f.put("x", e.task);
        switch (e.type) {
            case RESOURCE_DOWN -> { f.put("a", "" + e.amount); f.put("d", "" + e.duration); }
            case RESOURCE_UP -> f.put("a", "" + e.amount);
            case TASK_DELAYED -> f.put("d", "" + e.duration);
            case GOAL_CHANGE -> { f.put("add", list(e.add)); f.put("drop", list(e.drop)); f.put("dl", e.newDeadline < 0 ? "inchangee" : "" + e.newDeadline); }
            case TASK_STARTED -> f.put("m", "" + e.mode);
            case TASK_ABORTED -> f.put("why", e.reason);
            case ACTION_REJECTED -> { f.put("why", e.reason); f.put("act", e.action); }
            default -> { }
        }
        return f;
    }

    public static String text(Event e, int variant) {
        String s = TEMPLATES.get(e.type)[variant];
        for (Map.Entry<String, String> en : fields(e).entrySet()) s = s.replace("{" + en.getKey() + "}", en.getValue());
        return s;
    }

    public static int paraphraseIndex(Paraphrases p, long seed, Event e, int position) {
        long h = seed * 0x9E3779B97F4A7C15L + e.time * 31L + position * 131L + e.type.ordinal() * 17L + (e.task == null ? 0 : e.task.hashCode());
        h ^= (h >>> 29); h *= 0xBF58476D1CE4E5B9L; h ^= (h >>> 32);
        int[] v = p.variants;
        return v[(int) Math.floorMod(h, (long) v.length)];
    }

    // ---- enonce ----------------------------------------------------------------------------------------------------
    /** Enonce structure, une ligne par element. L'ordre des taches est l'ordre du Statement (non topologique par construction du generateur). */
    public static List<String> statementStructured(Statement st) {
        List<String> l = new ArrayList<>();
        for (ResourceSpec r : st.resources()) l.add("RESOURCE id=" + r.id() + " capacity=" + r.capacity());
        for (StockSpec s : st.stocks()) l.add("STOCK id=" + s.id() + " initial=" + s.initial());
        for (TaskSpec t : st.tasks()) {
            StringBuilder sb = new StringBuilder("TASK id=").append(t.id()).append(" prereq=").append(String.join(",", t.prerequisites()));
            for (int m = 0; m < t.modes().size(); m++) {
                sb.append(" mode").append(m).append("=dur:").append(t.modes().get(m).duration()).append(",use:");
                int[] d = t.modes().get(m).demand(); boolean any = false;
                for (int r = 0; r < d.length; r++) if (d[r] > 0) { sb.append(any ? "+" : "").append(st.resources().get(r).id()).append("x").append(d[r]); any = true; }
                if (!any) sb.append("-");
            }
            appendStock(sb, " consumes=", t.consumes(), st); appendStock(sb, " produces=", t.produces(), st);
            l.add(sb.toString());
        }
        l.add("GOAL tasks=" + String.join(",", st.goal()) + " deadline=" + st.deadline());
        return l;
    }
    private static void appendStock(StringBuilder sb, String key, int[] v, Statement st) {
        sb.append(key); boolean any = false;
        for (int s = 0; s < v.length; s++) if (v[s] > 0) { sb.append(any ? "+" : "").append(st.stocks().get(s).id()).append("x").append(v[s]); any = true; }
        if (!any) sb.append("-");
    }

    public static List<String> statementText(Statement st) {
        List<String> l = new ArrayList<>();
        for (ResourceSpec r : st.resources()) l.add("Ressource " + r.id() + " : capacite " + r.capacity() + ".");
        for (StockSpec s : st.stocks()) l.add("Stock " + s.id() + " : " + s.initial() + " unites au depart.");
        for (TaskSpec t : st.tasks()) {
            StringBuilder sb = new StringBuilder("Tache " + t.id() + " : prerequis " + list(t.prerequisites()) + ".");
            for (int m = 0; m < t.modes().size(); m++) {
                sb.append(" Mode ").append(m).append(" : duree ").append(t.modes().get(m).duration()).append(", utilise ");
                int[] d = t.modes().get(m).demand(); List<String> u = new ArrayList<>();
                for (int r = 0; r < d.length; r++) if (d[r] > 0) u.add(d[r] + " de " + st.resources().get(r).id());
                sb.append(u.isEmpty() ? "rien" : String.join(" et ", u)).append(".");
            }
            List<String> c = new ArrayList<>(), p = new ArrayList<>();
            for (int s = 0; s < st.stocks().size(); s++) {
                if (t.consumes()[s] > 0) c.add(t.consumes()[s] + " de " + st.stocks().get(s).id());
                if (t.produces()[s] > 0) p.add(t.produces()[s] + " de " + st.stocks().get(s).id());
            }
            if (!c.isEmpty()) sb.append(" Consomme au demarrage ").append(String.join(" et ", c)).append(".");
            if (!p.isEmpty()) sb.append(" Produit a la fin ").append(String.join(" et ", p)).append(".");
            l.add(sb.toString());
        }
        l.add("Objectif : terminer " + list(st.goal()) + " au plus tard au temps " + st.deadline() + ".");
        return l;
    }
}
