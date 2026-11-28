import json
import ast

nb_path = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 1. Update Cell 4: Expand SIMPLE_CLASSES to standard objects
c4_src = ''.join(nb['cells'][4]['source'])

old_simple = '''SIMPLE_CLASSES = {
    "traffic light", "license plate", "cone", "brick"
}'''

new_simple = '''SIMPLE_CLASSES = {
    "traffic light", "license plate", "cone", "brick",
    "person", "man", "woman", "child", "pedestrian", "worker", "cyclist", "rider",
    "car", "bus", "truck", "van", "suv", "motorcycle", "bike", "bicycle", "vehicle",
    "building", "bridge", "street light", "tree", "overhead sign",
    "shelf", "cart", "box", "carton", "crate", "table", "chair", "ceiling light", "lamp", "beam"
}'''

if old_simple in c4_src:
    c4_src = c4_src.replace(old_simple, new_simple)
    print('Cell 4: SIMPLE_CLASSES expanded to standard GPU objects!')
else:
    print('Cell 4: Target SIMPLE_CLASSES block already modified or not found')

ast.parse(c4_src)
nb['cells'][4]['source'] = [l + '\n' for l in c4_src.splitlines()]

# 2. Update Cell 8: Progress frequency to 5 frames and ensure clean direct labels
c8_src = ''.join(nb['cells'][8]['source'])

if 'frame_idx % 25 == 0' in c8_src:
    c8_src = c8_src.replace('frame_idx % 25 == 0', 'frame_idx % 5 == 0')
    print('Cell 8: Progress frequency updated to every 5 frames!')

ast.parse(c8_src)
nb['cells'][8]['source'] = [l + '\n' for l in c8_src.splitlines()]

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print('SUCCESS: Notebook updated and verified!')
