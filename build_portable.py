"""Build from the clean source tree, never from a used player directory."""
import argparse
import os
import sys
from pathlib import Path


def main():
    from PyInstaller.__main__ import run
    from importlib.util import find_spec
    root=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    output=ap.parse_args().output.resolve()
    if sys.platform!='win32' or sys.maxsize<2**32:
        raise SystemExit('打包需要 64 位 Windows Python')
    if (root/'private').exists() or (root/'data').exists() or (root/'results').exists():
        raise SystemExit('请从没有 personal data 的全新源码副本打包。')
    from vision_reference import load, FILE
    if not load(root / FILE):
        raise SystemExit("识别特征文件不完整，请从完整源码重新构建。")
    os.chdir(root)
    work=output/'work'
    work.mkdir(parents=True,exist_ok=True)
    kits=sorted(p.stem for p in (root/'shikigami').glob('*.py') if not p.stem.startswith('_'))
    (work/'kits.txt').write_text('\n'.join(kits), encoding='utf8')
    dnd=Path(find_spec('tkinterdnd2').origin).parent/'tkdnd'/'win-x64'
    if not kits or not dnd.is_dir():
        raise SystemExit('缺少式神模块或 Windows tkdnd 组件')
    args=['--name=AlphaYYS','--onedir','--windowed','--noupx','--noconfirm',
          '--distpath',str(output/'dist'),'--specpath',str(work),'--workpath',str(work),
          '--collect-data=rapidocr_onnxruntime','--collect-binaries=onnxruntime',
          '--collect-binaries=windows_capture','--hidden-import=windows_capture.windows_capture',
          '--hidden-import=shikigami._kit','--hidden-import=shikigami._levels',
          '--exclude-module=yt_dlp','--exclude-module=imageio_ffmpeg','--exclude-module=pip',
          '--exclude-module=matplotlib','--exclude-module=pytest','--exclude-module=torch']
    for name in kits:
        args.append('--hidden-import=shikigami.'+name)
    for path in (root/'vision-signatures.npz',root/'offline-roster.json',root/'public-defaults.json',work/'kits.txt'):
        args.append(f'--add-data={path}{os.pathsep}.')
    for path in sorted(dnd.iterdir()):
        if path.suffix in ('.dll','.tcl'):
            args.append(f'--add-data={path}{os.pathsep}tkinterdnd2/tkdnd/win-x64')
    run([*args, str(root/'alpha_desktop.py')])


if __name__ == '__main__':
    main()

