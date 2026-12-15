# -*- coding: utf-8 -*-
r'''v19: assemble original-v6-style texture set (warm skin + soft blush + thin lashes/brow + amber iris) for v18 geometry.'''
import os, shutil
OUT = os.path.expandvars(r'${KKS_MODEL_DIR}\endfield_renders')
SRC = os.path.expandvars(r'${KKS_MODEL_DIR}\endfield_renders')
TEX_SRC = os.path.expandvars(r'${CHARAKURU_WORK}\kk_extracted\tex')
DST = os.path.join(OUT, 'v19_textures'); os.makedirs(DST, exist_ok=True)
shutil.copyfile(os.path.join(SRC,'liangzai_face_endfield_albedo.png'), os.path.join(DST,'v19_face_albedo.png'))
shutil.copyfile(os.path.join(SRC,'liangzai_iris_albedo.png'), os.path.join(DST,'v19_iris_L.png'))
shutil.copyfile(os.path.join(SRC,'liangzai_iris_albedo.png'), os.path.join(DST,'v19_iris_R.png'))
shutil.copyfile(os.path.join(SRC,'liangzai_eyeline_up.png'), os.path.join(DST,'v19_eyeline_up.png'))
shutil.copyfile(os.path.join(SRC,'liangzai_eyebrow.png'), os.path.join(DST,'v19_eyebrow.png'))
shutil.copyfile(os.path.join(TEX_SRC,'eyeline_down.png'), os.path.join(DST,'v19_eyeline_low.png'))
for f in sorted(os.listdir(DST)): print(f, os.path.getsize(os.path.join(DST,f)))
