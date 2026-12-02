"""Extract all assigned notebook cells and saved outputs, without executing training.
Run: python3 'research_notes/Repository evidence parcels/inspect_geometry.py'.
Inputs are repository notebooks; outputs are deterministic readable extracts and coverage JSON.
"""
from pathlib import Path
import base64
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'geometry_extracts'
PREFIXES = ['notebooks/20250210_', 'notebooks/20250219_', 'notebooks/20250312_', 'notebooks/20250512_', 'notebooks/20250904_', 'notebooks/20251106_', 'are_angles_important/']

def main() -> None:
    OUT.mkdir(exist_ok=True)
    coverage = []
    for p in sorted(ROOT.glob('**/*.ipynb')):
        rel = p.relative_to(ROOT).as_posix()
        if not any(rel.startswith(x) for x in PREFIXES):
            continue
        nb = json.loads(p.read_text())
        dest = OUT / (rel.replace('/', '__') + '.txt')
        lines = [rel]
        entry = {'path': rel, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'cells': [], 'extract': str(dest.relative_to(ROOT))}
        for i, cell in enumerate(nb['cells']):
            lines.append(f'\n===== CELL {i} {cell["cell_type"]} exec={cell.get("execution_count")} =====')
            lines.append(''.join(cell.get('source', [])))
            record = {'index': i, 'type': cell['cell_type'], 'execution_count': cell.get('execution_count'), 'outputs': []}
            for j, o in enumerate(cell.get('outputs', [])):
                lines.append(f'--- OUTPUT {j} {o["output_type"]} ---')
                if 'text' in o:
                    lines.append(''.join(o['text']))
                if 'traceback' in o:
                    lines.append('\n'.join(o['traceback']))
                for kind, value in o.get('data', {}).items():
                    if kind.startswith('image/'):
                        suffix = 'png' if kind == 'image/png' else 'svg' if kind == 'image/svg+xml' else 'bin'
                        img = OUT / (dest.stem + f'_c{i}_o{j}.{suffix}')
                        raw = ''.join(value) if isinstance(value, list) else value
                        img.write_bytes(raw.encode() if suffix == 'svg' else base64.b64decode(raw))
                        lines.append(f'IMAGE: {img.relative_to(ROOT)}')
                    elif kind == 'text/html':
                        raw = ''.join(value) if isinstance(value, list) else value
                        if len(raw) < 30000:
                            lines.append(raw)
                        else:
                            html = OUT / (dest.stem + f'_c{i}_o{j}.html')
                            html.write_text(raw)
                            lines.append(f'HTML: {html.relative_to(ROOT)} ({len(raw)} characters)')
                    else:
                        lines.append(kind + ': ' + (''.join(value) if isinstance(value, list) else json.dumps(value)))
                record['outputs'].append({'type': o['output_type'], 'mime': list(o.get('data', {})), 'error': o.get('ename')})
            entry['cells'].append(record)
        dest.write_text('\n'.join(lines))
        coverage.append(entry)
    (OUT.parent / 'coverage_geometry_extraction.json').write_text(json.dumps(coverage, indent=2) + '\n')
    for item in coverage:
        print(item['path'], len(item['cells']), 'cells')

if __name__ == '__main__':
    main()
