"""Package reports and figures with GitHub-relative links, excluding raw run folders."""
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / 'publication/beam4-report'
LINK = re.compile(r'(!?)\[([^\]]*)\]\(([^)]+)\)')
IMAGE_TYPES = {'.png', '.svg', '.pdf', '.jpg', '.jpeg'}
COPIABLE = IMAGE_TYPES | {'.json', '.csv', '.txt', '.lock', '.py', '.sh'}
OMITTED = set()


def destination(source):
    relative = source.relative_to(ROOT)
    if relative.parts[0] == 'runs':
        category = 'assets' if source.suffix.lower() in IMAGE_TYPES or source.name in ('figures',) else 'results'
        return OUT / category / Path(*relative.parts[1:])
    return OUT / relative


def copy_file(source):
    target = destination(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def bundle_directory(source):
    if source.name == 'figures':
        target = OUT / 'assets' / source.relative_to(ROOT / 'runs')
        files = [p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES]
    elif source.name == 'tables':
        target = destination(source)
        files = list(source.glob('*.csv'))
    else:
        return None
    target.mkdir(parents=True, exist_ok=True)
    for path in files:
        copy_file(path)
    return target


def render(source, target):
    def replace(match):
        image, label, url = match.groups()
        if url.startswith(('https://', 'http://', 'mailto:', '#')):
            return match.group(0)
        filename, marker, fragment = url.partition('#')
        original = (source.parent / filename).resolve()
        if not original.is_relative_to(ROOT) or not original.exists():
            OMITTED.add(filename)
            return f'{label}（`{filename}`）'
        if original.is_dir():
            packaged = bundle_directory(original)
        elif original.suffix == '.md':
            packaged = destination(original)
        elif original.suffix.lower() in COPIABLE and original.stat().st_size <= 8 * 2**20:
            packaged = copy_file(original)
        else:
            packaged = None
        if packaged is None:
            path = original.relative_to(ROOT).as_posix()
            OMITTED.add(path)
            return f'{label}（`{path}`）'
        relative = Path(os.path.relpath(packaged, target.parent)).as_posix()
        if marker:
            relative += '#' + fragment
        return f'{image}[{label}]({relative})'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(LINK.sub(replace, source.read_text()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reports = sorted((ROOT / 'reports').glob('*.md'))
    for report in reports:
        render(report, destination(report))
    render(ROOT / 'PROJECT_OVERVIEW.md', OUT / 'PROJECT_OVERVIEW.md')
    main_report = ROOT / 'reports/17-shared-kv-attention-research.md'
    render(main_report, OUT / 'README.md')
    with (OUT / 'README.md').open('a') as handle:
        handle.write('''\n## 저장소 파일 안내\n\n이 README와 reports 폴더의 보고서는 GitHub에서 바로 읽을 수 있다. 그림은 assets 폴더에 PNG·PDF·SVG로, 결과표와 실행 설정은 results 폴더에 보관한다.\n\n문항별 대규모 실행 폴더와 모델·데이터 캐시는 원래 실험 루트에 보관한다. 묶음에 포함되지 않은 파일은 보고서에 로컬 경로로 표시했다. 재현 명령은 원래 실험 루트의 환경을 기준으로 한다.\n''')
    (OUT / '.gitignore').write_text('''# Local environments and large experimental caches
.venv*/
.cache/
.tmp/
__pycache__/
*.pyc
.DS_Store
# Full raw runs remain in the experiment workspace
runs/
''')
    broken = []
    images = 0
    for report in OUT.rglob('*.md'):
        for match in LINK.finditer(report.read_text()):
            image, label, url = match.groups()
            if url.startswith(('https://', 'http://', 'mailto:', '#')):
                continue
            target = (report.parent / url.split('#')[0]).resolve()
            if not target.is_relative_to(OUT) or not target.exists():
                broken.append((str(report.relative_to(OUT)), url))
            if image:
                images += 1
    assert not broken, broken
    main_images = len([m for m in LINK.finditer((OUT / 'README.md').read_text()) if m.group(1)])
    assert main_images == 11, main_images
    # Include current reproduction code and frozen configurations, not raw data.
    for folder in ('src','configs'):
        for source in sorted((ROOT/folder).iterdir()):
            if source.is_file() and source.suffix in ('.py','.sh','.cu','.json'):
                copy_file(source)
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and '.git' not in p.relative_to(OUT).parts and p != OUT / 'package-manifest.json')
    total = sum(p.stat().st_size for p in files)
    manifest = dict(main_report='README.md', report_count=len(reports), main_images=main_images, markdown_images=images, local_links_verified=True, total_files=len(files), total_bytes=total, omitted_local_paths=sorted(OMITTED), sha256={p.relative_to(OUT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / 'package-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    archive = OUT.parent / 'beam4-report.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in [*files, OUT / 'package-manifest.json']:
            if path.is_file():
                bundle.write(path, Path('beam4-report') / path.relative_to(OUT))
    print(json.dumps(dict(folder=str(OUT), archive=str(archive), files=len(files)+1, total_MiB=round(total/2**20,2), zip_MiB=round(archive.stat().st_size/2**20,2), main_images=main_images, verified=True),ensure_ascii=False))

if __name__ == '__main__':
    main()
