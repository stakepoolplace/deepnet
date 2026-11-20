package fr.rcrn.math;

/**
 * EXÉCUTEUR arithmétique déterministe (exact). Il n'choisit JAMAIS la stratégie : l'opération et les opérandes lui sont
 * fournis par le réseau ; il applique les règles de types et lève {@link IncompatibleOperandsException} sinon.
 *
 * Règles : QUANTITY±QUANTITY (même unité) ; DURATION±DURATION (même unité) ; ABSOLUTE_TIME±DURATION(HEURES) -> ABSOLUTE_TIME
 * (0..23) ; ABSOLUTE_TIME−ABSOLUTE_TIME -> DURATION ; ×NUMBER pour QUANTITY/DURATION/NUMBER ; CMP -> BOOLEAN (a > b) ;
 * CONV : MINUTES -> HEURES (multiples de 60) et HEURES -> MINUTES.
 */
public final class ArithmeticExecutor {
    public static final int MAX_NUMBER = 240;

    private ArithmeticExecutor() { }

    public static TypedValue execute(Operation op, TypedValue a, TypedValue b) {
        if (a == null) throw new IncompatibleOperandsException("premier opérande absent");
        switch (op) {
            case ADD: return add(a, b, 1);
            case SUB: return add(a, b, -1);
            case MUL: return mul(a, b);
            case CMP: return cmp(a, b);
            case CONV: return convert(a);
            default: throw new IncompatibleOperandsException("aucune opération à exécuter : " + op);
        }
    }

    private static void need(TypedValue b, String op) {
        if (b == null) throw new IncompatibleOperandsException(op + " exige deux opérandes");
    }

    private static TypedValue add(TypedValue a, TypedValue b, int sign) {
        need(b, sign > 0 ? "ADD" : "SUB");
        TypedValue x = a, y = b;
        if (sign > 0 && x.kind() == ValueKind.DURATION && y.kind() == ValueKind.ABSOLUTE_TIME) { x = b; y = a; }   // commutativité
        int r = x.number() + sign * y.number();
        if (x.kind() == ValueKind.QUANTITY && y.kind() == ValueKind.QUANTITY && x.unit().equals(y.unit())) return check(TypedValue.quantity(r, x.unit()), r);
        if (x.kind() == ValueKind.DURATION && y.kind() == ValueKind.DURATION && x.unit().equals(y.unit())) return check(TypedValue.duration(r, x.unit()), r);
        if (x.kind() == ValueKind.NUMBER && y.kind() == ValueKind.NUMBER) return check(TypedValue.number(r), r);
        if (x.kind() == ValueKind.ABSOLUTE_TIME && y.kind() == ValueKind.DURATION && y.unit().equals("HEURES")) {
            if (r < 0 || r > 23) throw new IncompatibleOperandsException("heure hors de 0..23 : " + r);
            return TypedValue.clock(r);
        }
        if (sign < 0 && x.kind() == ValueKind.ABSOLUTE_TIME && y.kind() == ValueKind.ABSOLUTE_TIME) {
            if (r < 0) throw new IncompatibleOperandsException("durée négative");
            return TypedValue.duration(r, "HEURES");
        }
        throw new IncompatibleOperandsException((sign > 0 ? "ADD " : "SUB ") + a + " , " + b + " : types ou unités incompatibles");
    }

    private static TypedValue check(TypedValue v, int r) {
        if (r < 0 || r > MAX_NUMBER) throw new IncompatibleOperandsException("résultat hors domaine : " + r);
        return v;
    }

    private static TypedValue mul(TypedValue a, TypedValue b) {
        need(b, "MUL");
        TypedValue q = a, f = b;
        if (a.kind() == ValueKind.NUMBER && b.kind() != ValueKind.NUMBER) { q = b; f = a; }
        if (f.kind() != ValueKind.NUMBER) throw new IncompatibleOperandsException("MUL exige un facteur de genre NUMBER : " + b);
        int r = q.number() * f.number();
        if (q.kind() == ValueKind.QUANTITY) return check(TypedValue.quantity(r, q.unit()), r);
        if (q.kind() == ValueKind.DURATION) return check(TypedValue.duration(r, q.unit()), r);
        if (q.kind() == ValueKind.NUMBER) return check(TypedValue.number(r), r);
        throw new IncompatibleOperandsException("MUL non défini pour " + q.kind());
    }

    private static TypedValue cmp(TypedValue a, TypedValue b) {
        need(b, "CMP");
        if (a.kind() != b.kind() || !a.unit().equals(b.unit())) throw new IncompatibleOperandsException("CMP : " + a + " et " + b + " ne sont pas comparables");
        return TypedValue.bool(a.number() > b.number());
    }

    private static TypedValue convert(TypedValue a) {
        if (a.kind() != ValueKind.DURATION) throw new IncompatibleOperandsException("CONV exige une durée : " + a);
        if (a.unit().equals("MINUTES")) {
            if (a.number() % 60 != 0) throw new IncompatibleOperandsException("conversion non exacte : " + a.number() + " minutes");
            return TypedValue.duration(a.number() / 60, "HEURES");
        }
        if (a.unit().equals("HEURES")) {
            int r = a.number() * 60;
            return check(TypedValue.duration(r, "MINUTES"), r);
        }
        throw new IncompatibleOperandsException("unité non convertible : " + a.unit());
    }
}
