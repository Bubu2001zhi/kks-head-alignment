from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from base import *
import sew
O,A,S=boot();stance(A);post(S);sew.dress(O,A);import rig
rig.setup(A,S);sew.apron(O)
import silk
silk.white(O)
S.view_settings.exposure=-.16
from motion import demo
demo(A,S)
args=sys.argv[sys.argv.index('--')+1:]
if 'draft' in args:
 view('try',0,.965,2.088,(910,1170));view('detail',17,1.174,1.29,(1160,735))
if 'save' in args:
 view('main',0,.964,2.093,(1350,1710),render=False);S.eevee.taa_render_samples=32;S.render.filepath='//review/Render_'
 D.orphans_purge(do_recursive=True)
 for im in D.images:
  if im.users and im.source=='FILE' and not im.packed_file:im.pack()
 bpy.ops.wm.save_as_mainfile(filepath=str(R/'靓仔女仆_R5.blend'),compress=True,relative_remap=True)
