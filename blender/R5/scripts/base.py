import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from common import *
from studio import view
def stance(A):
 for sign,side in ((1,'L'),(-1,'R')):
  for bone,rot in [('arm00',(0,0,-27*sign)),('forearm01',(0,-6*sign,-2*sign)),('hand',(0,-4*sign,5*sign)),('thigh00',(-1.45,0,-.8*sign))]:
   p=A.pose.bones['cf_j_'+bone+'_'+side];p.rotation_mode='XYZ';p.rotation_euler=[radians(x) for x in rot]
 C.view_layer.update()
def post(s):
 s.render.use_compositing=True;s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=0
 s.eevee.taa_render_samples=8
if __name__=='__main__':
 O,A,S=boot();stance(A);post(S)
 view('start',0,.966,2.085,(818,1040));view('coat',28,1.19,1.07,(940,770));view('rear',155,.97,2.085,(760,980),cy=.14)
