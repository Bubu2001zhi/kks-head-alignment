from common import *
from studio import view

def upgrade(O):
 src=R.parent/'靓仔全套_终末地渲染.blend'
 with D.libraries.load(str(src),link=False)as (fr,to):to.materials=['EF_Ruri_Face','EF_Ruri_Hair']
 face,hair=to.materials
 for m,old,uv in [(face,O['o_head'].data.materials[0],'R4_Ink'),(hair,O['R3_Crown'].active_material,'Silk_UV')]:
  t=m.node_tree;N=t.nodes;img=N['Image Texture'];img.image=old.node_tree.nodes['Image Texture'].image
  n=N.new('ShaderNodeUVMap');n.uv_map=uv;n.location=img.location-Vector((200,0));t.links.new(n.outputs[0],img.inputs[0]);m.name='R5 · '+m.name
  if m==hair:N['Image Texture.001'].image=next(i for i in D.images if i.name.startswith('RuriNeutral_0.500_0.500_1.000'))
  for n in N:
   if n.type=='GROUP'and n.node_tree:
    g=D.node_groups.get(n.node_tree.name[:-3]+'001')
    if g and g!=n.node_tree and len(g.nodes)==len(n.node_tree.nodes):n.node_tree=g
   if n.type=='TEX_IMAGE' and n.image and n.image.name.endswith(('.002','.003','.004')):
    g=D.images.get(n.image.name[:-3]+'001');
    if g and g.size[:]==n.image.size[:]:n.image=g
  for o in O:
   if o.type!='MESH' or old.name not in o.data.materials:continue
   if 'UV1' not in o.data.uv_layers:o.data.uv_layers.new(name='UV1')
   o.data.materials[o.data.materials.find(old.name)]=m
  old.use_fake_user=True
 return face,hair

