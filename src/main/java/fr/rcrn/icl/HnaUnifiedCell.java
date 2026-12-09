package fr.rcrn.icl;

import fr.rcrn.neural.Linear;
import fr.rcrn.neural.ad.*;
import java.util.*;

final class HnaUnifiedCell {
    enum Gate { RESIDUAL, SOFT, COMPETITIVE }
    @FunctionalInterface interface Operation {
        Mat apply(Mat visible);
        default Operation then(Operation right){return x->right.apply(apply(x));}
    }
    record Trace(Mat next,Mat gate,Mat delta) {}
    final Hna model;
    final Linear gateHead;
    final Linear deltaHead;
    private final Linear encode;
    private final int dimensions;

    HnaUnifiedCell(long seed,int dimensions){
        this.dimensions=dimensions;
        model=new Hna(HnaReinject.N3,seed);
        var r=new Random(seed*31+57);
        int width=model.config.width();
        encode=new Linear(model.params,"unified.encode",dimensions,width,r);
        gateHead=new Linear(model.params,"unified.gate",width,dimensions,r);
        deltaHead=new Linear(model.params,"unified.delta",width,dimensions,r);
    }

    static Mat combine(Mat state,Mat gate,Mat delta){
        return Ops.add(state,Ops.mul(gate,delta));
    }

    Operation bind(Mat context,Gate mode){
        Mat saved=context.detach();
        return x->step(x,saved,mode).next;
    }

    Trace step(Mat slots,Mat context,Gate mode){
        if(slots.c!=dimensions||slots.r==0||context.r!=1||context.c!=dimensions)throw new IllegalArgumentException("Invalid slots/context");
        Mat embedded=encode.forward(slots);
        Mat queries=Ops.addRow(embedded,model.tokens.lookup(HcmtWorld.Q));
        var output=model.forwardUnits(Ops.concatRows(List.of(embedded,encode.forward(context),queries)),null);
        Mat pooled=output.groups()[0];
        for(int i=1;i<output.groups().length;i++)pooled=Ops.add(pooled,output.groups()[i]);
        pooled=Ops.sliceRows(Ops.scale(pooled,1.0/output.groups().length),slots.r+1,2*slots.r+1);
        Mat logits=gateHead.forward(pooled);
        Mat gate=switch(mode){
            case RESIDUAL -> {
                Mat ones=new Mat(slots.r,dimensions);Arrays.fill(ones.v,1);yield ones;
            }
            case SOFT -> Ops.sigmoid(logits);
            case COMPETITIVE -> Ops.transpose(Ops.softmaxRows(Ops.transpose(logits)));
        };
        Mat delta=Ops.tanh(deltaHead.forward(pooled));
        return new Trace(combine(slots,gate,delta),gate,delta);
    }
}
