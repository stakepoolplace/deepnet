package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.nio.file.*;
import java.util.*;

public final class HnaActionFramePilot {
    private static final int FIRST=480,TOTAL=1200,BATCH=4;
    private static final long WORLD=36101;
    enum Arm { DIRECT,DELTA }

    private static void update(HnaActionFrame net,ActWorld world,int step){
        Random random=new Random(38131L+step*8899L);
        net.params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            var e=HnaActionTraining.example(world,random,false,2);
            var obs=e.observations();
            int[] current=obs.initial();
            for(int j=0;j<2;j++){
                Tape.reset();
                var outcome=e.truth().get(j);
                Tape.backward(net.loss(obs.scene(),current,obs.actions().get(j),outcome));
                current=outcome.state();
            }
        }
        net.params.scaleGrad(1.0/(BATCH*2));
        net.params.clipGlobalNorm(1);
        net.params.adamStep(.001*Math.min(1,(step+1)/100.0));
        if(!net.params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static void evaluate(HnaActionFrame net,ActWorld w,Arm arm,int step){
        for(int length:new int[]{1,2,4,8})for(String mode:List.of("NATIVE","RAW","ORACLE_INPUT")){
            Random random=new Random(41719+length);
            int steps=0,legal=0,illegal=0,legalFeas=0,illegalFeas=0,legalState=0,joint=0,fin=0,complete=0;
            int preserved=0,preserveCorrect=0,changes=0,changeCorrect=0;
            for(int i=0;i<64;i++){
                var e=HnaActionTraining.example(w,random,true,length);
                var preds=switch(mode){
                    case "NATIVE"->HnaActionRollout.autonomous(e.observations(),(s,x,a)->net.predict(s,x,a,true));
                    case "RAW"->HnaActionRollout.autonomous(e.observations(),(s,x,a)->net.predict(s,x,a,false));
                    default->HnaActionRollout.oracleInput(e,(s,x,a)->net.predict(s,x,a,true),-1);
                };
                var score=HnaActionRollout.score(e,preds);
                steps+=score.steps();
                joint+=score.jointCorrect();
                if(score.finalCorrect())fin++;
                if(score.firstError()==-1)complete++;
                for(int j=0;j<length;j++){
                    var t=e.truth().get(j);var p=preds.get(j);
                    if(t.feasible()){
                        legal++;if(p.feasible())legalFeas++;
                        if(Arrays.equals(t.state(),p.state()))legalState++;
                    }else{illegal++;if(!p.feasible())illegalFeas++;}
                    int[] prev=j==0?e.observations().initial():e.truth().get(j-1).state();
                    int[] next=t.state(),pred=p.state();
                    for(int k=0;k<prev.length;k++)if(prev[k]==next[k]){
                        preserved++;if(pred[k]==next[k])preserveCorrect++;
                    }else{
                        changes++;if(pred[k]==next[k])changeCorrect++;
                    }
                }
            }
            System.out.printf("%s,%d,%s,%d,64,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",arm,step,mode,length,steps,legal,illegal,
                    legalFeas,illegalFeas,legalState,joint,fin,complete,preserved,preserveCorrect,changes,changeCorrect);
        }
    }

    private static void test(){
        var w=new ActWorld(WORLD,false);
        var e=HnaActionTraining.example(w,new Random(441),false,2);
        var obs=e.observations();
        for(var mode:HnaActionFrame.Mode.values()){
            var model=new HnaActionFrame(39,mode);
            Tape.reset();
            Tape.backward(model.loss(obs.scene(),obs.initial(),obs.actions().getFirst(),e.truth().getFirst()));
            if(!model.params.allFinite()||!(model.params.gradNorm()>0))throw new AssertionError("Training graph");
            var p=model.predict(obs.scene(),obs.initial(),obs.actions().getFirst(),true);
            if(!p.feasible()&&!Arrays.equals(p.state(),obs.initial()))throw new AssertionError("Invalid visible-state carry");
            int[] perm={2,0,3,1}, scene=new int[4], state=obs.initial().clone();
            for(int j=0;j<4;j++){
                scene[perm[j]]=obs.scene()[j];
                state[1+perm[j]]=obs.initial()[1+j];state[5+perm[j]]=obs.initial()[5+j];
            }
            if(state[0]>=0)state[0]=perm[state[0]];
            int[] action=obs.actions().getFirst().clone();
            for(int j=1;j<action.length;j++)action[j]=ActWorld.TOK_OBJ+perm[action[j]-ActWorld.TOK_OBJ];
            var q=model.predict(scene,state,action,true);
            if(p.feasible()!=q.feasible()||(p.state()[0]<0?-1:perm[p.state()[0]])!=q.state()[0])
                throw new AssertionError("Hand equivariance");
            for(int j=0;j<4;j++)if(p.state()[1+j]!=q.state()[1+perm[j]]||p.state()[5+j]!=q.state()[5+perm[j]])
                throw new AssertionError("Local prediction is not equivariant");
        }
        System.out.println("ACTION FRAME: forward/backward, public-only gate and object permutation equivariance passed");
    }

    public static void main(String[] args)throws Exception{
        if(args.length==1&&args[0].equals("test")){test();return;}
        if(args.length!=3)throw new IllegalArgumentException("arm output classpath-signature");
        Arm arm=Arm.valueOf(args[0]);
        var net=new HnaActionFrame(39,HnaActionFrame.Mode.valueOf(arm.name()));
        var world=new ActWorld(WORLD,false);
        Path output=Path.of(args[1]);Files.createDirectories(output);
        String id="ACTION_FRAME/"+args[0]+"/"+args[2];
        int start=0;
        for(int step:new int[]{TOTAL,FIRST}){
            Path p=output.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,id,net.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        System.out.println("arm,updates,run,length,n,steps,legal,illegal,legal_feas_correct,illegal_feas_correct,legal_state_correct,joint_correct,final_state_correct,complete,preserved,preserve_correct,changes,change_correct");
        if(start>=FIRST){
            var early=new HnaActionFrame(39,HnaActionFrame.Mode.valueOf(arm.name()));
            HnaReinjectState.load(output.resolve("state-"+FIRST+".bin"),id,early.params);
            evaluate(early,world,arm,FIRST);
        }
        for(int step=start;step<TOTAL;step++){
            update(net,world,step);
            if(step+1==FIRST||step+1==TOTAL)HnaReinjectState.save(output.resolve("state-"+(step+1)+".bin"),id,net.params);
            if(step+1==FIRST)evaluate(net,world,arm,FIRST);
        }
        evaluate(net,world,arm,TOTAL);
    }
}
