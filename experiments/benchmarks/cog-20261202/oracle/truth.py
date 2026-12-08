import sys,random,json,re,collections,pickle
sys.path.insert(0,'/home/eric/git/deepnet/scripts')
import cog_gen as g
M=(1<<64)-1
def segs(grid):
    h=len(grid); w=len(grid[0]); seen=[[False]*w for _ in range(h)]; out=[]
    for y0 in range(h):
        for x0 in range(w):
            if seen[y0][x0]: continue
            col=grid[y0][x0]; st=[(x0,y0)]; seen[y0][x0]=True; cells=[]
            while st:
                x,y=st.pop(); cells.append((x,y))
                for dx,dy in((1,0),(-1,0),(0,1),(0,-1)):
                    u,v=x+dx,y+dy
                    if 0<=u<w and 0<=v<h and not seen[v][u] and grid[v][u]==col: seen[v][u]=True; st.append((u,v))
            out.append((col,cells))
    return out
def attrs(col,cells):
    xs=[c[0] for c in cells]; ys=[c[1] for c in cells]; x0,y0=min(xs),min(ys)
    rel=sorted((y-y0)*128+(x-x0) for x,y in cells); h=1469598103934665603
    for r in rel: h^=r; h=(h*1099511628211)&M
    return (str(col),format(h,'x'),str(max(xs)-x0+1),str(max(ys)-y0+1),'0')
def level_truth(G,i):
    lv=G.levels[i]; G.done=i; G.restart(); fr=G.render(lv); S=segs(fr)
    cellseg={}
    # object at cell: seg containing the centre pixel
    bgc=lv.sty.bg
    def at(c):
        x0,y0=g.OX+c[0]*g.CS,g.OY+c[1]*g.CS; best=None
        for col,cells in S:
            if col==bgc: continue
            n=sum(1 for (x,y) in cells if x0<=x<x0+g.CS and y0<=y<y0+g.CS)
            if n and (best is None or n>best[0]): best=(n,(col,cells))
        return best[1] if best else None
    objs={} # cell -> dict
    pairs=set(); never=set(); kinds={}
    gating=[]
    for mi,m in enumerate(lv.mods):
        nm=type(m).__name__
        for c in m.cells:
            sg=at(c)
            if sg is None: continue
            objs[c]=dict(attr=attrs(*sg),mod=mi,kind=nm)
    # relations
    goalc=None
    for mi,m in enumerate(lv.mods):
        nm=type(m).__name__
        if nm=='CKey' and not isinstance(m,g.CSwitch):
            for j,kc in enumerate(m.kc):
                for gi,gc in enumerate(m.gc):
                    if m.any or (j+m.shift)%m.p==gi: pairs.add((kc,gc))
            gating.append(list(m.kc)+list(m.gc)); 
        elif nm=='CSwitch':
            for gc in m.gc: never.add(gc)
            gating.append(list(m.kc))
        elif nm=='CExch':
            for j,pcol in enumerate(m.padcol):
                for gi,gc in enumerate(m.gc):
                    if pcol==m.gcol[(gi+m.shift)%m.p]: pairs.add((m.pc[j],gc))
            never.add(m.tc); gating.append(list(m.pc)+list(m.gc))
        elif nm=='COrder':
            for (c1,_,_,_,r1,_) in m.items:
                for (c2,_,_,_,r2,_) in m.items:
                    if r1<r2: pairs.add((c1,c2))
        elif nm=='CDecoy':
            for c in m.cells: never.add(c)
    for mi,m in enumerate(lv.mods):
        if type(m).__name__=='CGoalClick':
            gc=m.c
            for lst in gating:
                for a in lst: pairs.add((a,gc))
    return dict(objs=objs,pairs=pairs,never=never,mods=[type(m).__name__ for m in lv.mods],opt=lv.opt)
def env_truth(eid):
    G=g.CGame(eid); return [level_truth(G,i) for i in range(G.NL)]
if __name__=='__main__':
    T={}
    for t in range(1,17):
        for i in (6,7,8):
            eid='cogc-%02d-%d'%(t,i)
            try: T[eid]=env_truth(eid)
            except Exception as e: print(eid,'ERR',e)
    pickle.dump(T,open('/tmp/claude-1000/-home-eric-git-deepnet/b781b065-12bf-4e43-bb5b-5deea3224a16/scratchpad/ana2/truth.pkl','wb'))
    print(len(T))
