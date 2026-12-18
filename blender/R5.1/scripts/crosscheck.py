import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO if 'new' in params() else SOURCE);dg=C.evaluated_depsgraph_get()
names=[o.name for o in O if o.type=='MESH' and not o.hide_render and not o.name.startswith('WGT')]
labels={k:k.replace('Cloth_Maid_','').replace('Cloth_','').replace('R3_','').split(' ·')[0].replace('o_body_a_0','BODY').replace('R5 ','') for k in names}
for frame in [1,22,29,32,43,55,80,107]:
    S.frame_set(frame);M={k:geom(O[k],dg)for k in names};hits={}
    for i,k in enumerate(names):
        for h in names[i+1:]:
            if k.startswith('R3') and h.startswith('R3') or k.startswith('o_') and h.startswith('o_'):continue
            if 'Acc' in k and 'Acc' in h:continue
            p=M[k][0].overlap(M[h][0]);
            if p:hits[labels[k]+' / '+labels[h]]=len(p)
    print('POSE',frame,len(hits),flush=True)
    for k in ['BODY','o_head','Coat','Skirt','Apron','BackBow','Bodice','Tail_Main','Zzz']:
        q=[(a,n)for a,n in hits.items()if k in a or k=='Zzz'];
        if q:print(k,', '.join(a+'='+str(n) for a,n in q));[hits.pop(a)for a,n in q]
print('--------------------')
for o in [O['R3_Crown'],O['R3_Fringe.L'],O['Cloth_StirrupSocks'],O['Cloth_Coat'],O['o_head'],O['o_body_a_0']]:
    print(o.name,'UV',[(n.name,n.active_render) for n in o.data.uv_layers]);m=o.active_material
    for n in m.node_tree.nodes:
        if not any(s.is_linked for s in n.outputs) and not n.type=='OUTPUT_MATERIAL':continue
        print(n.type,n.name,n.label, (n.node_tree.name if n.type=='GROUP'and n.node_tree else ''),[(i.name,l.from_node.name,l.from_socket.name)for i in n.inputs for l in i.links][:12])
if not 'new' in params():
    import ef
    for m in ef.upgrade(O):
        print('UPGRADE',m.name)
        for n in m.node_tree.nodes:
            if not any(s.is_linked for s in n.outputs) and not n.type=='OUTPUT_MATERIAL':continue
            print(n.type,n.name,n.label, (n.node_tree.name if n.type=='GROUP'and n.node_tree else ''),[(i.name,l.from_node.name,l.from_socket.name)for i in n.inputs for l in i.links][:18]);
            if n.type=='GROUP':print([(i.name,str(i.default_value)[:44])for i in n.inputs if not i.is_linked and hasattr(i,'default_value')][:40])
