import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from project import *
from stage import background
O,A,S=load(DEMO);S.eevee.taa_render_samples=14
for f,name,a,z,sc,size,tilt,cy,warm in [(1,'full_cool',0,.951,2.123,(904,1152),4,.01,0),(1,'full_warm',0,.951,2.123,(904,1152),4,.01,1),(1,'detail_front',0,1.205,1.392,(1280,776),0,0,0),(31,'new_wave',15,1.346,1.376,(1160,1130),3,.015,0),(80,'new_step',53,.94,2.125,(900,1160),4,.15,1),(1,'new_side',90,.947,2.109,(920,1190),2,.27,1)]:
 if params() and name not in params():continue
 S.frame_set(f);background(warm);still(S,QA/(name+'.png'),a,z,sc,size,tilt,cy)
