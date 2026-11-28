import json
import ast

nb_path = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
with open(nb_path, encoding='utf-8') as fp:
    nb = json.load(fp)

src = ''.join(nb['cells'][8]['source'])

old_target = 'txt_scale = 0.48'
if old_target in src:
    lines = src.splitlines()
    new_lines = []
    for l in lines:
        if 'txt_scale = 0.48' in l:
            new_lines.append('txt_scale = round(0.68 * res_scale, 2)  # Bold, clear, human-readable size')
        elif 'txt_thickness = 1' in l:
            new_lines.append('txt_thickness = max(2, int(round(2.0 * res_scale)))  # Bold thickness for easy reading')
        elif 'txt_padding = max(3,' in l:
            new_lines.append('txt_padding = max(5, int(round(5.0 * res_scale)))')
        elif 'box_thickness = max(2, int(round(1.5 * res_scale)))' in l:
            new_lines.append('box_thickness = max(2, int(round(2.0 * res_scale)))')
        else:
            new_lines.append(l)
    new_src = '\n'.join(new_lines) + '\n'
    ast.parse(new_src)
    nb['cells'][8]['source'] = [line + '\n' for line in new_lines]
    with open(nb_path, 'w', encoding='utf-8') as fp:
        json.dump(nb, fp, indent=1, ensure_ascii=False)
    print('SUCCESS: Updated font size to human-readable 0.68 + thickness 2!')
else:
    print('Target not found in cell 8')
