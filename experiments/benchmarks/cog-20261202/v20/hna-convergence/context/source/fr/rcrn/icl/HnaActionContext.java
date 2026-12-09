package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;
import java.nio.file.*;

public final class HnaActionContext {
    enum Arm { MIXED, ADJACENT, SIMULTANEOUS }
    private static final int UPDATES=320,BLOCK=8;
    private static final long WORLD=36102;
    record Visible(int[] scene,int[] state,int[] action,HnaActionRollout.Prediction truth){}
    record Pair(Visible first,Visible second) {}
    record Entry(int pair,boolean alternate) {}

    private static int[] delta(int[] before,int[] after){
        int[] out=new int[before.length];
        for(int k=0;k<out.length;k++)out[k]=after[k]-before[k];
        return out;
    }

    private static Pair pair(ActWorld w,Random random,boolean test,boolean feasibility){
        var oracle=HnaActionRollout.oracle(w);
        for(int tries=0;tries<2000;tries++){
            var e=HnaActionTraining.example(w,random,test,1);
            var obs=e.observations();
            var target=e.truth().getFirst();
            int[] state=obs.initial(),action=obs.actions().getFirst();
            var candidates=new ArrayList<int[]>();
            for(int hand=-1;hand<ActWorld.NOBJ;hand++)if(state[0]!=hand){
                int[] x=state.clone();x[0]=hand;candidates.add(x);
            }
            for(int j=0;j<ActWorld.NOBJ;j++){
                for(int bit=0;bit<ActWorld.NF;bit++){
                    int[] x=state.clone();x[j+1]^=1<<bit;candidates.add(x);
                }
                int at=ActWorld.NOBJ+1+j;
                for(int d:new int[]{-1,1})if(state[at]+d>=0&&state[at]+d<=ActWorld.LMAX){
                    int[] x=state.clone();x[at]+=d;candidates.add(x);
                }
            }
            Collections.shuffle(candidates,random);
            for(int[] alt:candidates){
                var alternative=oracle.next(obs.scene(),alt,action);
                if(feasibility ? target.feasible()!=alternative.feasible()
                        : target.feasible()&&alternative.feasible()
                          &&!Arrays.equals(delta(state,target.state()),delta(alt,alternative.state()))) {
                    return new Pair(new Visible(obs.scene(),state,action,target),new Visible(obs.scene(),alt,action,alternative));
                }
            }
        }
        throw new IllegalStateException("Insufficient discriminating pairs");
    }

    private static Mat targets(Visible case_){
        double[] x=new double[2+ActWorld.NOBJ*(ActWorld.NF+1)];
        int[] previous=case_.state,after=case_.truth.state();
        x[0]=case_.truth.feasible()?1:0;x[1]=previous[0]!=after[0]?1:0;
        int i=2;
        for(int j=0;j<ActWorld.NOBJ;j++){
            for(int bit=0;bit<ActWorld.NF;bit++)x[i++]=((previous[j+1]^after[j+1])>>bit)&1;
            x[i++]=previous[ActWorld.NOBJ+1+j]!=after[ActWorld.NOBJ+1+j]?1:0;
        }
        return Mat.row(x);
    }

    private static Mat loss(HnaActionFrame net,Visible e){return net.loss(e.scene,e.state,e.action,e.truth);}
    private static Mat probe(HnaActionFrame net,Visible e){return net.effectProbe(e.scene,e.state,e.action);}

    private static void train(HnaActionFrame net,ActWorld w,Arm arm,int start){
        for(int block=start;block<UPDATES;block+=BLOCK){
            Random random=new Random(81811+block*7079L);
            List<Pair> pairs=new ArrayList<>();
            for(int i=0;i<32;i++)pairs.add(pair(w,random,false,(i&1)==0));
            var order=new ArrayList<Entry>();
            for(int i=0;i<32;i++){order.add(new Entry(i,false));order.add(new Entry(i,true));}
            if(arm==Arm.MIXED)Collections.shuffle(order,new Random(5413+block));
            for(int t=0;t<BLOCK;t++){
                net.params.zeroGrad();
                for(int j=0;j<8;){
                    Entry id=order.get(8*t+j);
                    Pair p=pairs.get(id.pair);
                    Tape.reset();
                    if(arm==Arm.SIMULTANEOUS){
                        Mat auxiliary=Ops.mse(Ops.sub(probe(net,p.first),probe(net,p.second)),
                                Ops.sub(targets(p.first),targets(p.second)));
                        Tape.backward(Ops.add(Ops.add(loss(net,p.first),loss(net,p.second)),Ops.scale(auxiliary,2)));
                        j+=2;
                    }else{
                        Tape.backward(loss(net,id.alternate?p.second:p.first));j++;
                    }
                }
                net.params.scaleGrad(1.0/8);
                net.params.clipGlobalNorm(1);
                net.params.adamStep(.001);
                if(!net.params.allFinite())throw new ArithmeticException("Nonfinite parameters");
            }
        }
        Tape.reset();
    }

    private static boolean joint(HnaActionRollout.Prediction p,HnaActionRollout.Prediction truth){
        return p.feasible()==truth.feasible()&&Arrays.equals(p.state(),truth.state());
    }

    private static void report(HnaActionFrame net,ActWorld w,String stage){
        for(boolean feasibility:new boolean[]{true,false}){
            Random r=new Random(71331+(feasibility?1:0));
            int joint=0,feas=0,effect=0;
            for(int i=0;i<128;i++){
                var p=pair(w,r,true,feasibility);var a=p.first;var b=p.second;
                var pa=net.predict(a.scene,a.state,a.action,true);
                var pb=net.predict(b.scene,b.state,b.action,true);
                if(joint(pa,a.truth)&&joint(pb,b.truth))joint++;
                if(pa.feasible()==a.truth.feasible()&&pb.feasible()==b.truth.feasible())feas++;
                if(Arrays.equals(delta(a.state,pa.state()),delta(a.state,a.truth.state()))&&
                        Arrays.equals(delta(b.state,pb.state()),delta(b.state,b.truth.state())))effect++;
            }
            System.out.printf("%s,%s,128,%d,%d,%d%n",stage,feasibility?"feas_switch":"effect_switch",joint,feas,effect);
        }
    }

    public static void main(String[] args)throws Exception{
        if(args.length!=5)throw new IllegalArgumentException("arm base base-digest directory signature");
        Arm arm=Arm.valueOf(args[0]);
        ActWorld w=new ActWorld(WORLD,false);
        var net=new HnaActionFrame(39,HnaActionFrame.Mode.DELTA);
        if(HnaReinjectState.load(Path.of(args[1]),"ACTION_REPLICATION/36102/DELTA/"+args[2],net.params)!=1200)
            throw new IllegalStateException("Wrong base");
        Path out=Path.of(args[3]);Files.createDirectories(out);
        Path file=out.resolve("state-1520.bin");
        String id="ACTION_CONTEXT/"+arm+"/"+args[2]+"/"+args[4];
        System.out.println("stage,category,n,joint,feas,effect");
        report(net,w,"BASE");
        if(Files.exists(file)){
            if(HnaReinjectState.load(file,id,net.params)!=1520)throw new IllegalStateException();
        }else{
            train(net,w,arm,0);
            HnaReinjectState.save(file,id,net.params);
        }
        report(net,w,arm.name());
    }
}
