import bpy,math,sys
from mathutils import Vector,Matrix
from pathlib import Path
R=Path(__file__).resolve().parents[1]
Q=R/'qa'
BASE=R.parents[1]/'靓仔全套_终末地渲染.blend'
def aim(obj,point):
 obj.rotation_euler=(Vector(point)-obj.location).to_track_quat('-Z','Y').to_euler()
def setup():
 s=bpy.context.scene
 s.render.engine='BLENDER_EEVEE';s.render.use_compositing=False;s.render.use_sequencer=False;s.render.film_transparent=False
 s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.use_border=False
 s.eevee.taa_render_samples=18
 s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=-.26
 s.camera.data.type='ORTHO';s.camera.data.clip_start=.01;s.camera.data.clip_end=90
 s.camera.data.shift_x=s.camera.data.shift_y=0
 for o in s.objects:
  if o.name.startswith('_EF_Stage') or o.type=='EMPTY': o.hide_render=True;o.hide_set(True)
 rig=bpy.data.objects['Armature']
 for name in ['cf_j_neck','cf_j_head']:rig.pose.bones[name].matrix_basis=Matrix.Identity(4)
 bpy.context.view_layer.update()
 w=s.world.node_tree;out=next(n for n in w.nodes if n.type=='OUTPUT_WORLD');bg=next(n for n in w.nodes if n.type=='BACKGROUND');mix=w.nodes.new('ShaderNodeMixShader');p=w.nodes.new('ShaderNodeLightPath');back=w.nodes.new('ShaderNodeBackground');back.inputs[0].default_value=(.087,.119,.165,1);w.links.new(p.outputs[0],mix.inputs[0]);w.links.new(bg.outputs[0],mix.inputs[1]);w.links.new(back.outputs[0],mix.inputs[2]);w.links.new(mix.outputs[0],out.inputs[0]);
 return rig

def view(name,angle=0,z=1.645,scale=.63,sz=(920,920),tilt=0,cy=0,cx=0,render=True):
 s=bpy.context.scene;cam=s.camera;cam.data.ortho_scale=scale;s.render.resolution_x,s.render.resolution_y=sz
 a,t=math.radians(angle),math.radians(tilt); ctr=Vector((cx,cy,z));cam.location=ctr+Vector((math.sin(a)*math.cos(t),-math.cos(a)*math.cos(t),math.sin(t)))*4;aim(cam,ctr)
 s.render.filepath=str(Q/(name+'.png'))
 if render:bpy.ops.render.render(write_still=True)
if __name__=='__main__':
 bpy.ops.wm.open_mainfile(filepath=str(BASE),load_ui=False,use_scripts=False);setup();view('before');view('old_full',0,1.31,1.40,(800,1000))

