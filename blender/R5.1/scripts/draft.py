import sys,os
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);S.eevee.taa_render_samples=10
for f,name,a,z,sc,size,tilt,cy in [(1,'face',0,1.609,.74,(840,850),0,0),(1,'look',0,.96,2.12,(880,1150),2,0),(1,'back',170,.97,2.12,(850,1100),3,.11),(31,'wave',23,1.314,1.47,(1040,950),3,.02),(80,'walk',60,.963,2.115,(900,1120),3,.18),(107,'side',-91,.955,2.13,(870,1100),2,.23)]:
    if params() and name not in params():continue
    S.frame_set(f);still(S,QA/(name+'.png'),a,z,sc,size,tilt,cy)
