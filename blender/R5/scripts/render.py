import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from common import *
from studio import view
bpy.ops.wm.open_mainfile(filepath=str(R/'靓仔女仆_R5.blend'),load_ui=False,use_scripts=False);S=C.scene;A=D.objects['Armature'];P=A.pose.bones
args=sys.argv[sys.argv.index('--')+1:];S.eevee.taa_render_samples=8
if 'draft' in args:
 for f,a in [(1,0),(32,18),(80,50),(107,-90)]:
  S.frame_set(f);view('p'+str(f),a,.964,2.10,(750,960),cy=.21 if f==107 else 0)
if 'ef' in args:
 from ef import upgrade
 upgrade(D.objects);view('efFace',0,1.625,.7,(820,820));view('efCoat',0,1.238,1.37,(1100,790))

