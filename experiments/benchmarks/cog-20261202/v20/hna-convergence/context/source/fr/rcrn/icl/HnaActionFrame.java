package fr.rcrn.icl;

import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.*;
import java.util.*;

final class HnaActionFrame {
    enum Mode { DIRECT, DELTA }
    private static final int RECORD=ActWorld.NKIND+ActWorld.NF+(ActWorld.LMAX+1)+1;
    private static final int GLOBAL=ActWorld.NA+4+2*RECORD;
    final ParamStore params=new ParamStore();
    private final Mlp common, object;
    private final Mode mode;
    private record Read(Mat global, Mat[] object, int oldHand, int first, int second) {}

    HnaActionFrame(int seed,Mode mode){
        this.mode=mode;
        Random r=new Random(seed);
        common=new Mlp(params,"frame.global",GLOBAL,96,7,r);
        object=new Mlp(params,"frame.object",GLOBAL+2+RECORD,96,14,r);
    }

    private static int handRole(int hand,int first,int second){
        if(hand<0)return 0;
        if(hand==first)return 1;
        if(hand==second)return 2;
        return 3;
    }

    private static void objectFeatures(double[] out,int pos,int[] scene,int[] state,int id){
        if(id<0)return;
        out[pos+scene[id]]=1;
        for(int j=0;j<ActWorld.NF;j++)out[pos+ActWorld.NKIND+j]=(state[id+1]>>j)&1;
        out[pos+ActWorld.NKIND+ActWorld.NF+state[ActWorld.NOBJ+1+id]]=1;
        out[pos+RECORD-1]=1;
    }

    private Read read(int[] scene,int[] state,int[] action){
        if(scene.length!=ActWorld.NOBJ||action.length<2||action.length>3)
            throw new IllegalArgumentException("Expected public scene and grounded action");
        int a=action[0]-ActWorld.TOK_ACT, first=action[1]-ActWorld.TOK_OBJ;
        int second=action.length==3?action[2]-ActWorld.TOK_OBJ:-1;
        if(a<0||a>=ActWorld.NA||first<0||first>=ActWorld.NOBJ||second<-1||second>=ActWorld.NOBJ)
            throw new IllegalArgumentException("Unknown visible action token");
        double[] global=new double[GLOBAL];global[a]=1;
        global[ActWorld.NA+handRole(state[0],first,second)]=1;
        objectFeatures(global,ActWorld.NA+4,scene,state,first);
        objectFeatures(global,ActWorld.NA+4+RECORD,scene,state,second);
        Mat[] output=new Mat[ActWorld.NOBJ];
        for(int j=0;j<output.length;j++){
            double[] local=Arrays.copyOf(global,GLOBAL+2+RECORD);
            local[GLOBAL]=j==first?1:0;local[GLOBAL+1]=j==second?1:0;
            objectFeatures(local,GLOBAL+2,scene,state,j);
            output[j]=object.forward(Mat.row(local));
        }
        return new Read(common.forward(Mat.row(global)),output,state[0],first,second);
    }

    private static Mat field(Mat row,int at,int n){return Ops.sliceCols(row,at,at+n);}
    private static int argmax(Mat row,int at,int n){return HnaStateScan.argmax(field(row,at,n),n);}
    private int categories(int absolute){return absolute+(mode==Mode.DELTA?1:0);}

    private record Local(int at,int classes,int oldValue,int newValue) {}
    private static Local bitField(int currentMask,int expectedMask,int j){
        return new Local(3*j,2,(currentMask>>j)&1,(expectedMask>>j)&1);
    }
    private static Local counterField(int[] state,int[] expected,int j){
        return new Local(9,4,state[ActWorld.NOBJ+1+j],expected[ActWorld.NOBJ+1+j]);
    }

    private Mat lossField(Mat row,Local f,double changeWeight){
        boolean changes=f.oldValue!=f.newValue;
        int target=mode==Mode.DELTA&&!changes?f.classes:f.newValue;
        return Ops.scale(Ops.crossEntropy(field(row,f.at,categories(f.classes)),target),changes?changeWeight:1.0);
    }

    Mat loss(int[] scene,int[] state,int[] action,HnaActionRollout.Prediction expected){
        Read p=read(scene,state,action);
        int[] next=expected.state();
        int old=handRole(state[0],p.first,p.second), target=handRole(next[0],p.first,p.second);
        if(next[0]!=state[0]&&target==3)throw new IllegalArgumentException("New hand target outside action roles");
        Mat feasibility=Ops.crossEntropy(field(p.global,0,2),expected.feasible()?1:0);
        Mat hand=lossField(p.global,new Local(2,4,old,target),2);
        Mat objects=new Mat(1,1);
        for(int j=0;j<ActWorld.NOBJ;j++){
            for(int bit=0;bit<ActWorld.NF;bit++)
                objects=Ops.add(objects,lossField(p.object[j],bitField(state[j+1],next[j+1],bit),8));
            objects=Ops.add(objects,lossField(p.object[j],counterField(state,next,j),8));
        }
        return Ops.add(Ops.add(feasibility,hand),Ops.scale(objects,1.0/(ActWorld.NOBJ*(ActWorld.NF+1))));
    }

    private int readField(Mat row,Local f){
        int choice=argmax(row,f.at,categories(f.classes));
        return choice==f.classes?f.oldValue:choice;
    }

    HnaActionRollout.Prediction predict(int[] scene,int[] state,int[] action,boolean gate){
        Tape.reset();
        var outputs=read(scene,state,action);
        boolean feasible=argmax(outputs.global,0,2)==1;
        int[] next=state.clone();
        if(feasible||!gate){
            int hand=readField(outputs.global,new Local(2,4,handRole(state[0],outputs.first,outputs.second),0));
            next[0]=switch(hand){
                case 0 -> -1;
                case 1 -> outputs.first;
                case 2 -> outputs.second;
                default -> outputs.oldHand;
            };
            for(int j=0;j<ActWorld.NOBJ;j++){
                next[j+1]=0;
                for(int bit=0;bit<ActWorld.NF;bit++)
                    next[j+1]|=readField(outputs.object[j],bitField(state[j+1],0,bit))<<bit;
                next[ActWorld.NOBJ+1+j]=readField(outputs.object[j],counterField(state,state,j));
            }
        }
        Tape.reset();
        return new HnaActionRollout.Prediction(feasible,next);
    }
    Mat effectProbe(int[] scene,int[] state,int[] action){
        var p=read(scene,state,action);
        List<Mat> fields=new ArrayList<>();
        fields.add(Ops.sliceCols(Ops.softmaxRows(field(p.global,0,2)),1,2));
        fields.add(changeProbability(p.global,new Local(2,4,handRole(state[0],p.first,p.second),0)));
        for(int j=0;j<ActWorld.NOBJ;j++){
            for(int bit=0;bit<ActWorld.NF;bit++)
                fields.add(changeProbability(p.object[j],bitField(state[j+1],0,bit)));
            fields.add(changeProbability(p.object[j],counterField(state,state,j)));
        }
        return Ops.concatCols(fields);
    }

    private Mat changeProbability(Mat row,Local f){
        Mat p=Ops.softmaxRows(field(row,f.at,categories(f.classes)));
        Mat copy=Ops.sliceCols(p,f.oldValue,f.oldValue+1);
        if(mode==Mode.DELTA)copy=Ops.add(copy,Ops.sliceCols(p,f.classes,f.classes+1));
        return Ops.sub(Mat.row(1),copy);
    }
}
