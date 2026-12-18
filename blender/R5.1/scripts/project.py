from pathlib import Path
import sys, json, math, hashlib
import bpy, numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREV=ROOT.parent/'靓仔女仆_R5'
SOURCE=PREV/'靓仔女仆_R5.blend'
FINAL=ROOT/'靓仔女仆_R5.1.blend'
DEMO=ROOT/'靓仔女仆_R5.1_动作演示.blend'
QA=ROOT/'qa'
IM=ROOT/'预览'
sys.dont_write_bytecode=True
sys.path.insert(0,str(PREV/'scripts'))
from common import islands
from sew import bind,sm,unit,mix,put,Sew,spline
D=bpy.data;C=bpy.context
def load(path=SOURCE,ui=False):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=ui,use_scripts=False)
    C.preferences.filepaths.save_version=0
    C.view_layer.update()
    return D.objects,D.objects['Armature'],C.scene

def xyz(o):
    a=np.empty(3*len(o.data.vertices),dtype=np.float32);o.data.vertices.foreach_get('co',a)
    mx=np.asarray(o.matrix_world);return (a.reshape(-1,3)@mx[:3,:3].T+mx[:3,3])*1000.

def geom(o,dg=None):
    if dg is not None:o=o.evaluated_get(dg)
    v=xyz(o);f=[p.vertices[:] for p in o.data.polygons]
    return BVHTree.FromPolygons(v,f),v,f

def report(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def params():return sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []

def make_camera(s,angle=0,z=.964,scale=2.10,size=(1200,1500),tilt=0,cy=0,cx=0):
    cam=s.camera;cam.data.type='ORTHO';cam.data.ortho_scale=scale;s.render.resolution_x,s.render.resolution_y=size
    cam.data.clip_start=.01;cam.data.clip_end=90.;cam.data.shift_x=cam.data.shift_y=0
    az=math.radians(angle);e=math.radians(tilt);ctr=Vector((cx,cy,z))
    cam.location=ctr+4.*Vector((math.sin(az)*math.cos(e),-math.cos(az)*math.cos(e),math.sin(e)))
    cam.rotation_euler=(ctr-cam.location).to_track_quat('-Z','Y').to_euler()
    C.view_layer.update()

def still(s,file,*args,**kw):
    make_camera(s,*args,**kw);s.render.filepath=str(file);s.render.resolution_percentage=100
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
    bpy.ops.render.render(write_still=True)
