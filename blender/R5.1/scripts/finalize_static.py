"""Save the finished R5.1 character without the demonstration animation."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from project import *
from animate import detach

O, A, S = load(DEMO, ui=False)
detach(O, A, S)
S.frame_start = 1
S.frame_set(1)
C.view_layer.objects.active = A
A.select_set(False)

bpy.ops.wm.save_as_mainfile(filepath=str(FINAL), compress=True, relative_remap=True)

digest = hashlib.sha256(FINAL.read_bytes()).hexdigest()
report(QA / 'static.json', {
    'file': FINAL.name,
    'sha256': digest,
    'frame': S.frame_current,
    'armature_action': A.animation_data.action.name if A.animation_data and A.animation_data.action else None,
    'active_shape_key_actions': [
        obj.name for obj in O
        if obj.type == 'MESH'
        and obj.data.shape_keys
        and obj.data.shape_keys.animation_data
        and obj.data.shape_keys.animation_data.action
    ],
})
print('STATIC_FILE', FINAL, digest, flush=True)
