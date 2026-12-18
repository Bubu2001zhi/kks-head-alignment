"""Render a compact H.264 preview of the saved 121-frame demonstration."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from project import *

O, A, S = load(DEMO, ui=False)
S.frame_start = 1
S.frame_end = 121
S.frame_set(1)
S.render.engine = 'BLENDER_EEVEE'
S.render.resolution_percentage = 50
S.render.fps = 24
S.render.fps_base = 1.0
S.render.image_settings.file_format = 'PNG'
S.render.image_settings.color_mode = 'RGB'
S.eevee.taa_render_samples = 16
S.render.filepath = str(IM / '帧_')

print('RENDERING', S.render.resolution_x * S.render.resolution_percentage // 100,
      'x', S.render.resolution_y * S.render.resolution_percentage // 100,
      'frames', S.frame_start, S.frame_end, 'fps', S.render.fps, flush=True)
bpy.ops.render.render(animation=True)
print('FRAME_SEQUENCE', IM / '帧_0001.png', 'to', IM / '帧_0121.png', flush=True)
