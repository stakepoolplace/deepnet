package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.*;
import java.util.regex.*;

/** Extrait la premiere action bien formee d'un texte (insensible a la casse) ; null si aucune. */
public final class ActionParser {
    private ActionParser() {}
    private static final Pattern P = Pattern.compile("(?i)\\b(START|ABORT|WAIT)\\b(?:\\s+([\\w-]+))?(?:\\s+(?:mode\\s+)?(\\d+))?");
    public static Action parse(String text) {
        if (text == null) return null;
        Matcher m = P.matcher(text);
        while (m.find()) {
            String k = m.group(1).toUpperCase();
            if (k.equals("WAIT")) return Action.WAIT;
            if (m.group(2) == null) continue;
            if (k.equals("ABORT")) return Action.abort(m.group(2));
            return Action.start(m.group(2), m.group(3) == null ? 0 : Integer.parseInt(m.group(3)));
        }
        return null;
    }
}
