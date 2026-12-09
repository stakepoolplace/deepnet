package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;

final class HnaFactorSelector {
    enum Access { DENSE_SHARED, SELECTED_SHARED }
    final Hna model;
    final Param routing;

    HnaFactorSelector(int seed){
        model=new Hna(HnaReinject.N3,seed);
        routing=model.params.add(Param.normal("property.routing",8*3,3,.1,new Random(seed+73)));
    }

    private Mat state(int[] bits){
        if(bits.length!=3)throw new IllegalArgumentException("Expected 3 bits");
        int[] tokens=bits.clone();
        for(int i=0;i<tokens.length;i++){
            if(tokens[i]<0||tokens[i]>1)throw new IllegalArgumentException("Expected binary properties");
            tokens[i]+=HcmtWorld.TOK_STATE;
        }
        return model.tokens.lookup(tokens);
    }

    Mat logits(int[] bits,int action,Access access){
        if(action<0||action>=8)throw new IllegalArgumentException("Unknown action");
        Mat properties=state(bits);
        Mat act=model.tokens.lookup(action);
        List<Mat> result=new ArrayList<>(3);
        for(int i=0;i<3;i++){
            Mat visible=properties;
            if(access==Access.SELECTED_SHARED){
                int row=action*3+i;
                visible=Ops.matmul(Ops.softmaxRows(Ops.sliceRows(routing,row,row+1)),properties);
            }
            Mat query=model.tokens.lookup(HnaFactorPilot.QUERIES[i]);
            Mat matrix=model.forwardUnits(Ops.concatRows(List.of(visible,act,query)),null).logits();
            result.add(Ops.sliceCols(Ops.sliceRows(matrix,matrix.r-1,matrix.r),0,2));
        }
        return Ops.concatRows(result);
    }

    Mat loss(int[] x,int action,int[] target,Access access){
        return Ops.crossEntropyRows(logits(x,action,access),target);
    }

    public static void main(String[] args){
        var m=new HnaFactorSelector(3);
        int[] x={0,1,1}, y={1,0,1};
        for(var mode:Access.values()){
            m.model.params.zeroGrad();
            Tape.reset();
            Tape.backward(m.loss(x,4,y,mode));
            double gradient=Arrays.stream(m.routing.g).map(Math::abs).sum();
            if((gradient>0)!=(mode==Access.SELECTED_SHARED)||!m.model.params.allFinite())
                throw new AssertionError("Invalid selector gradient");
        }
        int j=(4*3+1)*3;
        double expected=m.routing.g[j], x0=m.routing.v[j], h=1e-5;
        Tape.reset();
        m.routing.v[j]=x0+h;
        double plus=m.loss(x,4,y,Access.SELECTED_SHARED).scalar();
        Tape.reset();
        m.routing.v[j]=x0-h;
        double minus=m.loss(x,4,y,Access.SELECTED_SHARED).scalar();
        m.routing.v[j]=x0;
        if(Math.abs((plus-minus)/(2*h)-expected)>1e-7||Math.abs(expected)<1e-10)
            throw new AssertionError("Invalid finite difference");
        System.out.println("HNA-FACTOR: selective route, dense control and finite-difference gradient passed");
    }
}
