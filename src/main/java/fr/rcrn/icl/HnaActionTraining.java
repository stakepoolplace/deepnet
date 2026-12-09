package fr.rcrn.icl;

import fr.rcrn.neural.ad.Tape;
import java.nio.file.*;
import java.util.*;

public final class HnaActionTraining {
    enum Arm { ONE_STEP, LATENT, SOFT_FACTORS }
    private static final int UPDATES=480, BATCH=4;
    private static boolean held(ActWorld.Scene scene){
        return Math.floorMod(Arrays.hashCode(scene.kind),5)==0;
    }
    private static List<ActWorld.GA> candidates(ActWorld w,ActWorld.Scene scene,int[] state,boolean feasible){
        return w.grounds(scene).stream().filter(a->{
            int[] next=w.step(scene,state,a);
            return feasible? next!=null&&!Arrays.equals(next,state):next==null;
        }).toList();
    }
    private static ActWorld.GA choose(ActWorld w,ActWorld.Scene scene,int[] state,boolean feasible,Random r){
        var a=candidates(w,scene,state,feasible);
        return a.isEmpty()?null:a.get(r.nextInt(a.size()));
    }
    static HnaActionRollout.Episode example(ActWorld w,Random random,boolean test,int length){
        for(int tries=0;tries<500;tries++){
            ActWorld.Scene scene=w.scene(random,false);
            if(held(scene)!=test)continue;
            int[] start=w.initial(scene,random);
            for(int j=0,warm=random.nextInt(4);j<warm;j++){
                var a=choose(w,scene,start,true,random);
                if(a!=null)start=w.step(scene,start,a);
            }
            int[] state=start;
            List<ActWorld.GA> actions=new ArrayList<>(length);
            for(int j=0;j<length;j++){
                var a=choose(w,scene,state,random.nextBoolean(),random);
                if(a==null)break;
                actions.add(a);
                int[] next=w.step(scene,state,a);
                if(next!=null)state=next;
            }
            if(actions.size()==length)return HnaActionRollout.episode(w,scene,start,actions);
        }
        throw new IllegalStateException("Episode sampling exhausted");
    }

    private static HnaActionRollout.Episode isolate(HnaActionRollout.Episode e,int j){
        var obs=e.observations();
        return new HnaActionRollout.Episode(new HnaActionRollout.Observation(obs.scene(),
                j==0?obs.initial():e.truth().get(j-1).state(),List.of(obs.actions().get(j))),List.of(e.truth().get(j)));
    }
    private static HnaActionNet.Bridge bridge(Arm arm){
        return arm==Arm.LATENT?HnaActionNet.Bridge.LATENT:HnaActionNet.Bridge.SOFT_FACTORS;
    }
    private static void update(HnaActionNet net,ActWorld world,Arm arm,int step){
        Random r=new Random(38131L+step*8899L);
        net.model.params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            var e=example(world,r,false,2);
            if(arm==Arm.ONE_STEP){
                for(int j=0;j<2;j++){
                    Tape.reset();
                    Tape.backward(fr.rcrn.neural.ad.Ops.scale(net.loss(isolate(e,j),bridge(arm)),.5));
                }
            }else{
                Tape.reset();
                Tape.backward(net.loss(e,bridge(arm)));
            }
        }
        net.model.params.scaleGrad(1.0/BATCH);
        net.model.params.clipGlobalNorm(1);
        net.model.params.adamStep(.001*Math.min(1,(step+1)/100.0));
        if(!net.model.params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static void evaluate(HnaActionNet net,ActWorld w,Arm arm){
        System.out.println("arm,run,length,n,steps,legal,illegal,legal_feas_correct,illegal_feas_correct,legal_state_correct,joint_correct,final_state_correct,complete");
        for(int length:new int[]{1,2,4,8})for(String mode:List.of("NATIVE","ORACLE_INPUT","COPY","SYMBOLIC")){
            Random random=new Random(41719+length);
            int steps=0,legal=0,illegal=0,legalFeas=0,illegalFeas=0,legalState=0,joint=0,fin=0,complete=0;
            for(int i=0;i<64;i++){
                var e=example(w,random,true,length);
                var p=switch(mode){
                    case "NATIVE"->net.predict(e.observations(),bridge(arm));
                    case "ORACLE_INPUT"->HnaActionRollout.oracleInput(e,net::oneStep,-1);
                    case "COPY"->HnaActionRollout.autonomous(e.observations(),(s,x,a)->new HnaActionRollout.Prediction(false,x));
                    default->HnaActionRollout.autonomous(e.observations(),HnaActionRollout.oracle(w));
                };
                var score=HnaActionRollout.score(e,p);
                steps+=score.steps();
                joint+=score.jointCorrect();
                if(score.finalCorrect())fin++;
                if(score.firstError()==-1)complete++;
                for(int j=0;j<length;j++){
                    var t=e.truth().get(j);var guess=p.get(j);
                    if(t.feasible()){
                        legal++;if(guess.feasible())legalFeas++;
                        if(Arrays.equals(t.state(),guess.state()))legalState++;
                    }else{illegal++;if(!guess.feasible())illegalFeas++;}
                }
            }
            System.out.printf("%s,%s,%d,64,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",arm,mode,length,steps,legal,illegal,legalFeas,illegalFeas,legalState,joint,fin,complete);
        }
    }

    public static void main(String[] args)throws Exception{
        var w=new ActWorld(36101,false);
        if(args.length==1&&args[0].equals("test")){
            Random r=new Random(831);
            for(boolean test:new boolean[]{false,true})for(int i=0;i<48;i++){
                var e=example(w,r,test,4);
                var p=HnaActionRollout.autonomous(e.observations(),HnaActionRollout.oracle(w));
                if(HnaActionRollout.score(e,p).jointCorrect()!=4)throw new AssertionError("Oracle format");
                for(int j=0;j<4;j++){
                    var t=e.truth().get(j);
                    if(t.feasible()==Arrays.equals(t.state(),isolate(e,j).observations().initial()))
                        throw new AssertionError("Copy control is not discriminating");
                }
            }
            System.out.println("ACTION training: oracle and legal-state copy control passed");
            return;
        }
        if(args.length!=3)throw new IllegalArgumentException("arm output classpath-signature");
        Arm arm=Arm.valueOf(args[0]);
        var net=new HnaActionNet(39);
        Path out=Path.of(args[1]);
        Files.createDirectories(out);
        String signature="ACTION/36101/39/"+arm+"/"+args[2];
        int start=0;
        for(int steps:new int[]{UPDATES,UPDATES/2}){
            Path p=out.resolve("state-"+steps+".bin");
            if(Files.exists(p)){
                if(HnaReinjectState.load(p,signature,net.model.params)!=steps)throw new IllegalStateException("Bad checkpoint");
                start=steps;break;
            }
        }
        for(int step=start;step<UPDATES;step++){
            update(net,w,arm,step);
            if((step+1)%(UPDATES/2)==0)HnaReinjectState.save(out.resolve("state-"+(step+1)+".bin"),signature,net.model.params);
        }
        evaluate(net,w,arm);
    }
}
