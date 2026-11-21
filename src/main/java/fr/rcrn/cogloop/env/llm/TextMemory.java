package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.*;
import java.util.*;
import java.util.regex.*;

/**
 * Controle de memoire textuelle NON-LLM : journal de texte (lignes de paraphrases) + extraction par motifs (expressions regulieres derivees
 * des gabarits d'ENTRAINEMENT 0..2 de Renderer.TEMPLATES) -> evenements -> StateTracker. Les paraphrases inedites (3..4) ne sont pas
 * reconnues (lignes comptees comme non analysees) : la degradation mesure la fragilite de la memoire textuelle. Reutilisable par d'autres sous-paquets.
 */
public final class TextMemory {
    private static final Map<String, String> GROUP = Map.ofEntries(
        Map.entry("t", "(\\d+)"), Map.entry("a", "(\\d+)"), Map.entry("d", "(\\d+)"), Map.entry("m", "(\\d+)"),
        Map.entry("r", "([\\w-]+)"), Map.entry("x", "([\\w-]+)"), Map.entry("add", "(.*?)"), Map.entry("drop", "(.*?)"),
        Map.entry("dl", "(\\d+|inchangee)"), Map.entry("why", "([A-Z_]+)"), Map.entry("act", "(.+?)"));
    private record Pat(EventType type, Pattern pattern, List<String> names) {}
    private static final List<Pat> PATTERNS = new ArrayList<>();
    static {
        for (Map.Entry<EventType, String[]> en : Renderer.TEMPLATES.entrySet()) {
            for (int v : Renderer.Paraphrases.TRAIN.variants) {
                String tpl = en.getValue()[v];
                StringBuilder re = new StringBuilder("^"); List<String> names = new ArrayList<>();
                Matcher m = Pattern.compile("\\{(\\w+)\\}").matcher(tpl); int last = 0;
                while (m.find()) { re.append(Pattern.quote(tpl.substring(last, m.start()))).append(GROUP.get(m.group(1))); names.add(m.group(1)); last = m.end(); }
                re.append(Pattern.quote(tpl.substring(last))).append("$");
                PATTERNS.add(new Pat(en.getKey(), Pattern.compile(re.toString()), names));
            }
        }
    }

    /** Analyse une ligne ; null si aucun motif ne reconnait la ligne. */
    public static Event parse(String line) {
        for (Pat p : PATTERNS) {
            Matcher m = p.pattern().matcher(line);
            if (!m.matches()) continue;
            Map<String, String> f = new HashMap<>();
            for (int i = 0; i < p.names().size(); i++) f.put(p.names().get(i), m.group(i + 1));
            int t = Integer.parseInt(f.get("t"));
            return switch (p.type()) {
                case RESOURCE_DOWN -> Event.resourceDown(t, f.get("r"), Integer.parseInt(f.get("a")), Integer.parseInt(f.get("d")));
                case RESOURCE_UP -> Event.resourceUp(t, f.get("r"), Integer.parseInt(f.get("a")));
                case TASK_CANCELLED -> Event.taskCancelled(t, f.get("x"));
                case TASK_DELAYED -> Event.taskDelayed(t, f.get("x"), Integer.parseInt(f.get("d")));
                case GOAL_CHANGE -> Event.goalChange(t, list(f.get("add")), list(f.get("drop")), f.get("dl").equals("inchangee") ? -1 : Integer.parseInt(f.get("dl")));
                case TASK_STARTED -> Event.taskStarted(t, f.get("x"), Integer.parseInt(f.get("m")));
                case TASK_COMPLETED -> Event.taskCompleted(t, f.get("x"));
                case TASK_ABORTED -> Event.taskAborted(t, f.get("x"), f.get("why"));
                case ACTION_REJECTED -> Event.rejected(t, f.get("why"), Renderer.parseAction(f.get("act")));
            };
        }
        return null;
    }
    private static List<String> list(String s) { return s.equals("aucune") || s.isBlank() ? List.of() : List.of(s.split(", ")); }

    private final StateTracker tracker;
    private final List<String> journal = new ArrayList<>();
    private int unparsed, parsed;

    public TextMemory(Statement st) { tracker = new StateTracker(st); }

    /** Ajoute au journal les lignes d'un tick (texte), extrait les evenements reconnus et met a jour l'etat. */
    public void append(int time, List<String> lines) {
        List<Event> evs = new ArrayList<>();
        for (String l : lines) {
            journal.add(l);
            Event e = parse(l);
            if (e == null) unparsed++; else { parsed++; evs.add(e); }
        }
        tracker.observe(time, evs);
    }
    public List<String> journal() { return journal; }
    public StateView view() { return tracker.view(); }
    public int unparsedLines() { return unparsed; }
    public int parsedLines() { return parsed; }
}
