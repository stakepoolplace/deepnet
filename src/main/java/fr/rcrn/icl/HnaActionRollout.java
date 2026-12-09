package fr.rcrn.icl;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/** A supplied-action simulation instrument over ActWorld. The predictor receives observables only. */
final class HnaActionRollout {
    record Observation(int[] scene, int[] initial, List<int[]> actions) {
        Observation {
            if (scene.length != ActWorld.NOBJ || actions.isEmpty() || actions.size() > 100)
                throw new IllegalArgumentException("Invalid supplied-action episode");
            scene = scene.clone();
            initial = checkedState(initial);
            actions = actions.stream().map(int[]::clone).toList();
        }
    }

    record Prediction(boolean feasible, int[] state) {
        Prediction { state = checkedState(state); }
    }

    record Episode(Observation observations, List<Prediction> truth) {}
    record Score(int steps, int feasibleCorrect, int stateCorrect, int jointCorrect, int firstError, boolean finalCorrect) {}

    @FunctionalInterface
    interface Predictor {
        Prediction next(int[] visibleScene, int[] predictedState, int[] visibleAction);
    }

    private HnaActionRollout() {}

    private static int[] checkedState(int[] state) {
        if (state.length != 1 + 2 * ActWorld.NOBJ || state[0] < -1 || state[0] >= ActWorld.NOBJ)
            throw new IllegalArgumentException("Invalid dynamic state");
        for (int j = 0; j < ActWorld.NOBJ; j++) {
            if (state[j + 1] < 0 || state[j + 1] >= 1 << ActWorld.NF ||
                    state[ActWorld.NOBJ + j + 1] < 0 || state[ActWorld.NOBJ + j + 1] > ActWorld.LMAX)
                throw new IllegalArgumentException("Out-of-range factor");
        }
        return state.clone();
    }

    static Episode episode(ActWorld world, ActWorld.Scene scene, int[] start, List<ActWorld.GA> actions) {
        int[] visible = Arrays.stream(scene.kind).map(kind -> world.kindTok[kind]).toArray();
        Observation observation = new Observation(visible, start,
                actions.stream().map(a -> world.encActs(List.of(a))).toList());
        List<Prediction> truth = new ArrayList<>();
        int[] state = start.clone();
        for (var a : actions) {
            int[] next = world.step(scene, state, a);
            boolean feasible = next != null;
            if (feasible) state = next;
            truth.add(new Prediction(feasible, state));
        }
        return new Episode(observation, List.copyOf(truth));
    }

    static List<Prediction> autonomous(Observation e, Predictor net) {
        List<Prediction> predictions = new ArrayList<>();
        int[] state = e.initial.clone();
        for (int[] action : e.actions) {
            Prediction step = net.next(e.scene.clone(), state.clone(), action.clone());
            predictions.add(step);
            state = step.state;
        }
        return List.copyOf(predictions);
    }

    /** Evaluation intervention only. A scheduled observation replaces the argument at that absolute step. */
    static List<Prediction> oracleInput(Episode e, Predictor net, int replaceAt) {
        if (replaceAt != -1 && (replaceAt <= 0 || replaceAt >= e.truth.size()))
            throw new IllegalArgumentException("Choose an intermediate step, or -1 for all");
        List<Prediction> predictions = new ArrayList<>();
        int[] state = e.observations.initial.clone();
        for (int i = 0; i < e.observations.actions.size(); i++) {
            if (i > 0 && (replaceAt == -1 || i == replaceAt)) state = e.truth.get(i - 1).state;
            Prediction step = net.next(e.observations.scene.clone(), state.clone(), e.observations.actions.get(i).clone());
            predictions.add(step);
            state = step.state;
        }
        return List.copyOf(predictions);
    }

    static Score score(Episode e, List<Prediction> predicted) {
        if (e.truth.size() != predicted.size()) throw new IllegalArgumentException("Wrong number of predictions");
        int feasibility = 0, states = 0, joint = 0, firstError = -1;
        for (int i = 0; i < e.truth.size(); i++) {
            Prediction a = e.truth.get(i), b = predicted.get(i);
            boolean sameFeasibility = a.feasible == b.feasible;
            boolean sameState = Arrays.equals(a.state, b.state);
            if (sameFeasibility) feasibility++;
            if (sameState) states++;
            if (sameFeasibility && sameState) joint++;
            else if (firstError < 0) firstError = i;
        }
        return new Score(e.truth.size(), feasibility, states, joint, firstError,
                Arrays.equals(e.truth.getLast().state, predicted.getLast().state));
    }

    static Predictor oracle(ActWorld world) {
        int[] byToken = new int[ActWorld.NKIND];
        for (int kind = 0; kind < byToken.length; kind++) byToken[world.kindTok[kind]] = kind;
        return (visible, state, action) -> {
            var scene = new ActWorld.Scene(Arrays.stream(visible).map(k -> byToken[k]).toArray());
            var decoded = world.decActs(action);
            if (decoded == null || decoded.size() != 1) throw new IllegalArgumentException("Unknown action");
            int[] next = world.step(scene, state, decoded.getFirst());
            return new Prediction(next != null, next == null ? state : next);
        };
    }

    public static void main(String[] args) {
        int steps = 0, repairs = 0;
        for (long seed : new long[]{36101, 36102, 36103}) {
            ActWorld w = new ActWorld(seed, false);
            var random = new Random(seed);
            for (int trial = 0; trial < 96; trial++) {
                ActWorld.Scene scene = w.scene(random, true);
                int attempts = 0;
                while (Arrays.stream(scene.kind).filter(kind -> w.graspable[kind]).count() < 2) {
                    if (++attempts > 100) throw new IllegalStateException("No two-graspable scene");
                    scene = w.scene(random, true);
                }
                int[] state = ActWorld.blank();
                var candidates = w.grounds(scene);
                int tool = 0;
                while (!w.tool[scene.kind[tool]]) tool++;
                var take = new ActWorld.GA(ActWorld.GRASP, tool, -1);
                var release = new ActWorld.GA(ActWorld.RELEASE, tool, -1);
                var ordered = episode(w, scene, state, List.of(take, release));
                var reversed = episode(w, scene, state, List.of(release, take));
                if (!ordered.truth.getFirst().feasible || !ordered.truth.getLast().feasible || reversed.truth.getFirst().feasible ||
                        !Arrays.equals(reversed.truth.getFirst().state, state) ||
                        Arrays.equals(reversed.truth.getLast().state, ordered.truth.getLast().state))
                    throw new AssertionError("Precondition and order control");
                if (score(ordered, autonomous(ordered.observations, oracle(w))).jointCorrect != 2)
                    throw new AssertionError("Oracle order reconstruction failed");

                int other = -1;
                for (int j = 0; j < scene.kind.length; j++)
                    if (j != tool && w.graspable[scene.kind[j]]) { other = j; break; }
                if (other < 0) throw new AssertionError("Expected distinct graspable objects");
                var anotherPath = episode(w, scene, state, List.of(new ActWorld.GA(ActWorld.GRASP, other, -1),
                        new ActWorld.GA(ActWorld.RELEASE, other, -1)));
                if (!Arrays.equals(anotherPath.truth.getLast().state, ordered.truth.getLast().state))
                    throw new AssertionError("Valid alternative path should reach the same state");

                Predictor broken = new Predictor() {
                    int n;
                    @Override public Prediction next(int[] s, int[] x, int[] a) {
                        if (n++ == 0) return new Prediction(true, x);
                        return oracle(w).next(s, x, a);
                    }
                };
                if (score(ordered, oracleInput(ordered, broken, 1)).jointCorrect != 1)
                    throw new AssertionError("Observed state should fix the second transition only");
                repairs++;
                var actions = new ArrayList<ActWorld.GA>();
                for (int j = 0; j < 8; j++) actions.add(candidates.get(random.nextInt(candidates.size())));
                var sequence = episode(w, scene, w.initial(scene, random), actions);
                var score = score(sequence, autonomous(sequence.observations, oracle(w)));
                if (score.jointCorrect != actions.size()) throw new AssertionError("Oracle state failed");
                steps += actions.size();
            }
        }
        System.out.printf("ACTION-GRAMMAR HNA: %d oracle steps, %d scheduled repairs and discriminant order tests passed%n", steps, repairs);
    }
}
