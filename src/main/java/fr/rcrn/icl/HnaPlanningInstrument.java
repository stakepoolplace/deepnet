package fr.rcrn.icl;

import java.util.*;
import java.util.function.Predicate;

public final class HnaPlanningInstrument {
    record Plan(List<int[]> actions,int expanded,int tested) {}
    record Node(int[] state,List<int[]> path) {}

    /** Searches only the supplied action inventory and the chosen transition model. */
    static Plan search(int[] visibleScene,int[] initial,List<int[]> actions,Predicate<int[]> goal,
                       HnaActionRollout.Predictor transition,int maxDepth,int maxCalls){
        if(maxDepth<0||maxCalls<0)throw new IllegalArgumentException("Invalid bounded search");
        var queue=new ArrayDeque<Node>();
        var seen=new HashSet<String>();
        queue.add(new Node(initial.clone(),List.of()));
        seen.add(Arrays.toString(initial));
        int expanded=0,tested=0;
        while(!queue.isEmpty()){
            Node n=queue.remove();
            if(goal.test(n.state))return new Plan(n.path,expanded,tested);
            if(n.path.size()>=maxDepth||tested==maxCalls)continue;
            expanded++;
            for(int[] action:actions){
                if(tested==maxCalls)break;
                var proposed=transition.next(visibleScene.clone(),n.state.clone(),action.clone());
                tested++;
                if(!proposed.feasible())continue;
                int[] next=proposed.state();
                if(!seen.add(Arrays.toString(next)))continue;
                List<int[]> plan=new ArrayList<>(n.path);
                plan.add(action.clone());
                queue.add(new Node(next.clone(),List.copyOf(plan)));
            }
        }
        return new Plan(null,expanded,tested);
    }

    static boolean verify(Plan plan,int[] visible,int[] initial,Predicate<int[]> goal,HnaActionRollout.Predictor oracle){
        if(plan.actions==null)return false;
        int[] state=initial.clone();
        for(int[] action:plan.actions){
            var result=oracle.next(visible,state,action);
            if(!result.feasible())return false;
            state=result.state();
        }
        return goal.test(state);
    }

    public static void main(String[] args){
        var world=new ActWorld(36102,false);
        var random=new Random(73109);
        int checked=0;
        for(int i=0;i<64;i++){
            var scene=world.scene(random,false);
            int[] initial=world.initial(scene,random);
            var possible=world.grounds(scene).stream().filter(a->{
                int[] next=world.step(scene,initial,a);
                return next!=null&&!Arrays.equals(initial,next);
            }).toList();
            var a=possible.get(random.nextInt(possible.size()));
            int[] target=world.step(scene,initial,a);
            int[] visible=Arrays.stream(scene.kind).map(k->world.kindTok[k]).toArray();
            Predicate<int[]> goal=x->Arrays.equals(target,x);
            var actions=world.grounds(scene).stream().map(g->world.encActs(List.of(g))).toList();
            var oracle=HnaActionRollout.oracle(world);
            var exact=search(visible,initial,actions,goal,oracle,3,2000);
            var constPolicy=search(visible,initial,actions,goal,(s,x,g)->new HnaActionRollout.Prediction(true,x),3,2000);
            if(!verify(exact,visible,initial,goal,oracle)||exact.actions.size()!=1||verify(constPolicy,visible,initial,goal,oracle))
                throw new AssertionError("Search or independent verification incorrect");
            checked++;
        }
        System.out.printf("PLAN: %d explicit goals reached by reference search; constant transition control rejected%n",checked);
    }
}
