import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
from tailor import assemble
O,A,S=load();assemble(O,A,S)
from stage import stage
stage(O,A,S)
from matchik import match,target_rotation
from animate import animate
match(A,S);target_rotation(A,S);animate(O,A,S)
S.render.filepath='//预览/Render_';S.render.use_compositing=True;S.eevee.taa_render_samples=32;S.render.resolution_percentage=100
make_camera(S,0,.964,2.098,(1440,1800),2)
D.orphans_purge(do_recursive=True)
for im in D.images:
    if im.users and im.source=='FILE' and not im.packed_file:im.pack()
bpy.ops.wm.save_as_mainfile(filepath=str(DEMO),compress=True,relative_remap=True)



