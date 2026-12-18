import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);S.eevee.taa_render_samples=14
for f in [11,29,33,36,43,80,107]:
 S.frame_set(f)
 if f in [11,33,36]:still(S,QA/('exp'+str(f)+'.png'),3,1.575,.427,(780,710),1)
 elif f in [29,43]:still(S,QA/('exp'+str(f)+'.png'),-5,1.47,1.25,(1040,855),1)
 else:still(S,QA/('exp'+str(f)+'.png'),-16,.953,2.137,(850,1090),4,.065)
