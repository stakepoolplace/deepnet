package fr.rcrn.icl;

import fr.rcrn.neural.ad.Tape;
import java.nio.file.*;
import java.util.*;

public final class HnaActionNoopPilot {
    private static final int UPDATES=400,BATCH=4;
    enum Arm { EXTRA, NOOP_MIX }

    private static HnaActionRollout.Episode noop(ActWorld world,Random random,boolean test){
        int[] inverse=new int[ActWorld.NKIND];
        for(int i=0;i<inverse.length;i++)inverse[world.kindTok[i]]=i;
        for(int attempts=0;attempts<500;attempts++){
            var seed=HnaActionTraining.example(world,random,test,1).observations();
            int[] current=seed.initial();
            var scene=new ActWorld.Scene(Arrays.stream(seed.scene()).map(k->inverse[k]).toArray());
            var options=world.grounds(scene).stream().filter(a->Arrays.equals(current,world.step(scene,current,a))).toList();
            if(!options.isEmpty())
                return HnaActionRollout.episode(world,scene,current,List.of(options.get(random.nextInt(options.size()))));
        }
        throw new IllegalStateException("No valid no-op reachable");
    }

    private static void update(HnaActionFrame net,ActWorld w,Arm arm,int step){
        Random base=new Random(38131L+(1200+step)*8899L);
        Random additional=new Random(531503L+step*3271L);
        net.params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            var e=HnaActionTraining.example(w,base,false,2);
            var obs=e.observations();
            int[] state=obs.initial();
            for(int j=0;j<2;j++){
                Tape.reset();
                var outcome=e.truth().get(j);
                if(arm==Arm.NOOP_MIX && i%2==0 && j==1){
                    var n=noop(w,additional,false);
                    var v=n.observations();
                    Tape.backward(net.loss(v.scene(),v.initial(),v.actions().getFirst(),n.truth().getFirst()));
                } else Tape.backward(net.loss(obs.scene(),state,obs.actions().get(j),outcome));
                state=outcome.state();
            }
        }
        net.params.scaleGrad(1.0/(BATCH*2));
        net.params.clipGlobalNorm(1);
        net.params.adamStep(.001);
        if(!net.params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static void evaluate(HnaActionFrame net,ActWorld world,Arm arm,int step){
        for(String panel:List.of("VALID_NOOP","MIXED")){
            int n=panel.equals("VALID_NOOP")?128:512;
            Random r=new Random(61703+(panel.equals("VALID_NOOP")?1:0));
            int legal=0,illegal=0,legalFeas=0,illegalFeas=0,legalState=0,joint=0;
            for(int i=0;i<n;i++){
                var e=panel.equals("VALID_NOOP")?noop(world,r,true):HnaActionTraining.example(world,r,true,1);
                var obs=e.observations();
                var p=net.predict(obs.scene(),obs.initial(),obs.actions().getFirst(),true);
                var t=e.truth().getFirst();
                if(t.feasible()){
                    legal++;if(p.feasible())legalFeas++;
                    if(Arrays.equals(t.state(),p.state()))legalState++;
                }else{illegal++;if(!p.feasible())illegalFeas++;}
                if(p.feasible()==t.feasible()&&Arrays.equals(p.state(),t.state()))joint++;
            }
            System.out.printf("%s,%d,%s,%d,%d,%d,%d,%d,%d,%d%n",arm,step,panel,n,legal,illegal,legalFeas,illegalFeas,legalState,joint);
        }
    }

    public static void main(String[] args)throws Exception{
        var w=new ActWorld(36101,false);
        if(args.length==1&&args[0].equals("test")){
            Random random=new Random(331);
            for(boolean test:new boolean[]{false,true})for(int i=0;i<128;i++){
                var n=noop(w,random,test);
                var o=n.observations();
                if(!n.truth().getFirst().feasible()||!Arrays.equals(n.truth().getFirst().state(),o.initial()))
                    throw new AssertionError("Invalid no-op generator");
                var independent=HnaActionRollout.oracle(w).next(o.scene(),o.initial(),o.actions().getFirst());
                if(!independent.feasible()||!Arrays.equals(independent.state(),o.initial()))throw new AssertionError("Oracle disagreement");
            }
            System.out.println("ACTION NOOP: 256 isolated feasible no-op observations and oracle parity passed");
            return;
        }
        if(args.length!=5)throw new IllegalArgumentException("arm base base-signature output classpath-signature");
        Arm arm=Arm.valueOf(args[0]);
        var net=new HnaActionFrame(39,HnaActionFrame.Mode.DELTA);
        Path output=Path.of(args[3]);Files.createDirectories(output);
        String id="ACTION_NOOP/"+arm+"/"+args[2]+"/"+args[4];
        if(HnaReinjectState.load(Path.of(args[1]),"ACTION_FRAME/DELTA/"+args[2],net.params)!=1200)
            throw new IllegalStateException("Wrong starting checkpoint");
        System.out.println("arm,updates,panel,n,legal,illegal,legal_feas_correct,illegal_feas_correct,legal_state_correct,joint_correct");
        evaluate(net,w,arm,1200);
        Path finalFile=output.resolve("state-1600.bin");
        if(Files.exists(finalFile)){
            if(HnaReinjectState.load(finalFile,id,net.params)!=1200+UPDATES)throw new IllegalStateException("Wrong resumed checkpoint");
        }else{
            for(int step=0;step<UPDATES;step++)update(net,w,arm,step);
            HnaReinjectState.save(finalFile,id,net.params);
        }
        evaluate(net,w,arm,1200+UPDATES);
    }
}
