import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
from tailor import *
O,A,S=load();dg=C.evaluated_depsgraph_get();o=O['Cloth_Maid_Bodice'];orig=xyz(o);g=islands(o);b=geom(O['o_body_a_0'])[0]
for high,low in [(27,-3),(25,0),(25,8),(18,0),(39,6),(48,4)]:
 for extra in [0.,3.,6.,9.]:
    v=orig.copy()
    for i in g[1]+g[3]:
        x,y,z=v[i];sg=1 if x>0 else -1
        if abs(x)<64 or z<1340:continue
        q=sm(high,low,y)*sm(64.,74.,abs(x));x2=x-sg*q*np.interp(z,[1344,1360,1385,1415,1452],[32.,35.,37.,39.,41.]);y2=y-q*np.interp(z,[1344,1355,1365,1375,1385,1395,1405,1415,1425,1435,1445,1455],[48.,47.,43.,35.,29.,22.,16.,12.,10.,11.,14.,17.]);z2=z+extra*sm(1437,1456,z)*sm(55,16,y)*sm(62,74,abs(x));new=b.ray_cast((x2,-300,z2),(0,1,0))[0]
        if new is not None and q>.01:y2=min(y2,new.y-2.8*q-.6)
        v[i]=(x2,y2,z2)
    put(o,v);o.update_tag();C.view_layer.update();total=[]
    for f in [1,29,43,80,107]:
        S.frame_set(f);t=geom(o,dg)[0];total.append(sum(len(t.overlap(geom(O[k],dg)[0])) for k in ['o_body_a_0','R3_Chest.L','R3_Chest.R']))
    print('candidate',high,low,extra,total,flush=True)
    if not any(total):break
