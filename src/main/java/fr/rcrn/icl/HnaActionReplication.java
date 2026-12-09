package fr.rcrn.icl;

import fr.rcrn.neural.ad.Tape;
import java.nio.file.*;
import java.util.*;

public final class HnaActionReplication {
    enum Arm { DIRECT, DELTA }
    enum Run { NATIVE, ORACLE_STATE, ORACLE_FEAS, ORACLE_EFFECT_SITE }
    private static final int UPDATES=1200,BATCH=4;

    private static boolean held(ActWorld.Scene scene){
        return Math.floorMod(Arrays.hashCode(scene.kind),5)==0;
    }

    private static List<ActWorld.GA> select(ActWorld w,ActWorld.Scene s,int[] x,int type) {
        return w.grounds(s).stream().filter(a->{
            int[] y=w.step(s,x,a);
            return switch(type){case 0->y==null;case 1->y!=null&&!Arrays.equals(x,y);default->Arrays.equals(x,y);};
        }).toList();
    }

    private static HnaActionRollout.Episode episode(ActWorld w,Random random,boolean test,
            boolean duplicates,int length,int only){
        for(int tries=0;tries<1000;tries++){
            ActWorld.Scene scene=w.scene(random,duplicates);
            if(held(scene)!=test)continue;
            int[] initial=w.initial(scene,random);
            for(int j=0,warm=random.nextInt(4);j<warm;j++){
                var choices=select(w,scene,initial,1);
                if(!choices.isEmpty())initial=w.step(scene,initial,choices.get(random.nextInt(choices.size())));
            }
            int[] x=initial;
            var actions=new ArrayList<ActWorld.GA>();
            for(int j=0;j<length;j++){
                int type=only>=0?only:random.nextInt(3);
                var choices=select(w,scene,x,type);
                if(choices.isEmpty())break;
                var a=choices.get(random.nextInt(choices.size()));
                actions.add(a);
                int[] next=w.step(scene,x,a);
                if(next!=null)x=next;
            }
            if(actions.size()==length)return HnaActionRollout.episode(w,scene,initial,actions);
        }
        throw new IllegalStateException("Episode sampling exhausted");
    }

    private static void update(HnaActionFrame net,ActWorld w,long seed,int step){
        Random r=new Random(seed*751+step*19939L);
        net.params.zeroGrad();
        for(int i=0;i<BATCH*2;i++){
            int type=i%4==0?2:i%4==1?0:1;
            var e=episode(w,r,false,false,1,type);
            var x=e.observations();
            Tape.reset();
            Tape.backward(net.loss(x.scene(),x.initial(),x.actions().getFirst(),e.truth().getFirst()));
        }
        net.params.scaleGrad(1.0/(BATCH*2));
        net.params.clipGlobalNorm(1);
        net.params.adamStep(.001*Math.min(1,(step+1)/100.0));
        Tape.reset();
    }

    private static List<HnaActionRollout.Prediction> predict(HnaActionFrame net,HnaActionRollout.Episode e,Run run){
        List<HnaActionRollout.Prediction> out=new ArrayList<>();
        var obs=e.observations();
        int[] state=obs.initial();
        for(int i=0;i<obs.actions().size();i++){
            int[] truthBefore=i==0?obs.initial():e.truth().get(i-1).state();
            var target=e.truth().get(i);
            if(run==Run.ORACLE_STATE)state=truthBefore;
            var guess=net.predict(obs.scene(),state,obs.actions().get(i),run!=Run.ORACLE_FEAS);
            if(run==Run.ORACLE_FEAS)guess=new HnaActionRollout.Prediction(target.feasible(),target.feasible()?guess.state():state);
            if(run==Run.ORACLE_EFFECT_SITE){
                int[] proposal=guess.state().clone();
                for(int j=0;j<proposal.length;j++)if(truthBefore[j]==target.state()[j])proposal[j]=state[j];
                guess=new HnaActionRollout.Prediction(guess.feasible(),proposal);
            }
            out.add(guess);state=guess.state();
        }
        return out;
    }

    private static void report(HnaActionFrame net,ActWorld w,Arm arm){
        System.out.println("world,arm,scene,run,category,length,n,steps,feas_correct,state_correct,joint,complete,first_error_sum,first_error_n,feas_only,state_only,both");
        for(boolean duplicates:new boolean[]{false,true})for(Run run:Run.values())
            for(int category:new int[]{0,1,2,-1}){
                int length=category<0?8:1;
                Random r=new Random(71041+category+100*(duplicates?1:0));
                int total=0,f=0,s=0,joint=0,all=0,errorSum=0,errorN=0,fo=0,so=0,both=0;
                for(int i=0;i<64;i++){
                    var e=episode(w,r,true,duplicates,length,category);
                    var pred=predict(net,e,run);
                    var score=HnaActionRollout.score(e,pred);
                    total+=length;joint+=score.jointCorrect();
                    if(score.firstError()==-1)all++;
                    else{errorSum+=score.firstError()+1;errorN++;}
                    for(int j=0;j<length;j++){
                        var a=e.truth().get(j);var b=pred.get(j);
                        boolean af=a.feasible()==b.feasible(),as=Arrays.equals(a.state(),b.state());
                        if(af)f++;if(as)s++;
                        if(!af&&as)fo++;else if(af&&!as)so++;else if(!af)both++;
                    }
                }
                System.out.printf("%d,%s,%s,%s,%d,%d,64,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
                        w.seed,arm,duplicates?"duplicate":"standard",run,category,length,total,f,s,joint,all,errorSum,errorN,fo,so,both);
            }
    }

    public static void main(String[] args)throws Exception{
        if(args.length!=4)throw new IllegalArgumentException("world arm directory signature");
        long seed=Long.parseLong(args[0]);
        Arm arm=Arm.valueOf(args[1]);
        var world=new ActWorld(seed,false);
        var net=new HnaActionFrame(39,HnaActionFrame.Mode.valueOf(arm.name()));
        Path out=Path.of(args[2]);Files.createDirectories(out);
        String id="ACTION_REPLICATION/"+args[0]+"/"+arm+"/"+args[3];
        int start=0;
        for(int step:new int[]{1200,600}){
            Path p=out.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,id,net.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        for(int t=start;t<UPDATES;t++){
            update(net,world,seed,t);
            if((t+1)%600==0)HnaReinjectState.save(out.resolve("state-"+(t+1)+".bin"),id,net.params);
        }
        report(net,world,arm);
    }
}
