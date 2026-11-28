import json
import ast

nb_path = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

lines = ''.join(nb['cells'][8]['source']).splitlines()
new_lines = []
skip = False
for i, l in enumerate(lines):
    if l.startswith('def clean_vlm_caption'):
        new_lines.append('def clean_vlm_caption(text: str, fallback: str = "object") -> str:')
        new_lines.append('    if text is None:')
        new_lines.append('        return fallback')
        new_lines.append('    txt = " ".join(str(text).strip().split()).strip(\'\"\\\'`\')')
        new_lines.append('    if not txt or txt.lower() in ("none", "null", "undefined"):')
        new_lines.append('        return fallback')
        new_lines.append('    for _ in range(2):')
        new_lines.append('        txt = CLEAN_PREFIX_RE.sub("", txt).strip()')
        new_lines.append('    res = txt.rstrip(".")')
        new_lines.append('    if not res or res.lower() in ("none", "null", "undefined"):')
        new_lines.append('        return fallback')
        new_lines.append('    return res')
        skip = True
    elif skip and l.startswith('def build_context_redbox_crop'):
        skip = False
        new_lines.append(l)
    elif not skip:
        new_lines.append(l)

new_src = '\n'.join(new_lines) + '\n'
ast.parse(new_src)
nb['cells'][8]['source'] = [line + '\n' for line in new_lines]

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('Successfully replaced clean_vlm_caption and verified AST!')
