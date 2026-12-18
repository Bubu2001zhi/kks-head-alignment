import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
O,A,S=load(DEMO);S.eevee.taa_render_samples=14
for f,name,a,z,sc,size,tilt,cy,cx in [(29,'salute',2,1.5,1.17,(1120,918),2,.01,.03),(36,'greeting',8,1.42,1.264,(1080,1000),3,0,.02),(1,'front',0,.952,2.102,(920,1140),3,0,0),(1,'right',-90,.952,2.10,(890,1160),3,.247,0),(1,'rear',180,.952,2.1,(920,1140),3,.095,0),(1,'left',90,.952,2.1,(920,1140),3,.247,0),(80,'step',35,.95,2.113,(900,1110),4,.06,0)]:
 if params() and name not in params():continue
 S.frame_set(f);still(S,QA/('next_'+name+'.png'),a,z,sc,size,tilt,cy,cx)
