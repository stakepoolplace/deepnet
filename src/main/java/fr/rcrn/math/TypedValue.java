package fr.rcrn.math;

/**
 * Valeur typée : genre + nombre + unité. Une opération conserve ses types ; l'exécuteur refuse les combinaisons incompatibles.
 * Unités du MVP : OBJETS, KG, EUROS (quantités), MINUTES, HEURES (durées), HEURE_ABS (heure d'horloge), NONE.
 */
public record TypedValue(ValueKind kind, int number, String unit) {
    public static TypedValue quantity(int n, String unit) { return new TypedValue(ValueKind.QUANTITY, n, unit); }
    public static TypedValue duration(int n, String unit) { return new TypedValue(ValueKind.DURATION, n, unit); }
    public static TypedValue clock(int hour) { return new TypedValue(ValueKind.ABSOLUTE_TIME, hour, "HEURE_ABS"); }
    public static TypedValue number(int n) { return new TypedValue(ValueKind.NUMBER, n, "NONE"); }
    public static TypedValue identifier(int n) { return new TypedValue(ValueKind.IDENTIFIER, n, "NONE"); }
    public static TypedValue bool(boolean b) { return new TypedValue(ValueKind.BOOLEAN, b ? 1 : 0, "NONE"); }

    @Override
    public String toString() { return kind + ":" + number + (unit.equals("NONE") ? "" : " " + unit); }
}
