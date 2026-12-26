"""Rebuild the offline onedir application from a pristine, checked Windows source archive."""
import argparse
import os
import shutil
import sys
from pathlib import Path

DATA = ('vision-signatures.npz', 'duel-guide.json', 'duel-rules.json', 'skill-targets.json',
        'duel-state-model.json', 'duel-panel-model.json','duel-badge-model.json', 'offline-roster.json', 'public-defaults.json')
DOCS = ('README.md', 'RELEASE-NOTES.md', 'LICENSE.md', 'PUBLICATION.md', 'THIRD-PARTY.md', 'public-models.json')


def license_notices(root):
    """Copy distribution metadata from the exact wheels used for this build."""
    from importlib.metadata import distribution
    packages = ('numpy', 'onnxruntime-directml', 'opencv-python', 'pillow', 'pyclipper',
                'PyYAML', 'pyinstaller','shapely', 'six', 'tkinterdnd2', 'windows-capture',
                'rapidocr-onnxruntime', 'flatbuffers', 'protobuf', 'packaging')
    for package in packages:
        dist = distribution(package)
        seen = set()
        for name in dist.files or ():
            if not any(s in name.name.lower() for s in ('license', 'licence', 'copying', 'notice')):
                continue
            if name.suffix.lower() not in ('.txt', '.md', '.apache', '.bsd', ''):
                continue
            f = Path(dist.locate_file(name))
            if f.is_file() and f.read_bytes() not in seen:
                folder = root/'licenses'/package
                folder.mkdir(exist_ok=True, parents=True)
                seen.add(f.read_bytes())
                suffix = '' if f.suffix.lower() == '.txt' else '.txt'
                shutil.copyfile(f, folder/f'{len(seen):02}-{f.name}{suffix}')
    dist = distribution('onnxruntime-directml')
    ort = Path(dist.locate_file('onnxruntime'))
    folder = root/'licenses'/'onnxruntime-directml'
    if not folder.is_dir():
        raise SystemExit('缺少 ONNX Runtime 的随附声明。')
    shutil.copyfile(ort/'Privacy.md', folder/'Privacy.md')
    for name in ('DirectML-LICENSE.txt', 'DirectML-LICENSE-CODE.txt', 'DirectML-ThirdPartyNotices.txt'):
        shutil.copyfile(Path(__file__).with_name(name), root/'licenses'/name)
    for required in ('windows-capture', 'pyinstaller', 'tkinterdnd2', 'opencv-python'):
        if not (root/'licenses'/required).is_dir():
            raise SystemExit('未定位到发行许可 '+required)
    package = 'rapidocr-onnxruntime'
    dist = distribution(package)
    folder = root/'licenses'/package
    folder.mkdir(parents=True, exist_ok=True)
    text = [package+' '+dist.version]
    for k in ('Author','License','Home-page','Project-URL'):
        for value in dist.metadata.get_all(k) or ():
            text.append(k+' = '+value)
    text.extend(['PaddleOCR PP-OCRv4 det/rec, PP-OCR mobile cls', 'https://github.com/PaddlePaddle/PaddleOCR'])
    (folder/'NOTICE.txt').write_text('\n'.join(text)+'\n',encoding='utf8')
    apache = next((root/'licenses'/'packaging').glob('*LICENSE.APACHE*'))
    shutil.copyfile(apache, folder/'Apache-2.0.txt')
    # The interpreter and Tcl/Tk ship their own notices.
    import tkinter as tk
    t = tk.Tk()
    t.withdraw()
    try:
        tcl = Path(str(t.tk.call('info', 'library')))
        tkpath = Path(str(t.tk.getvar('tk_library')))
        for label, f in [('Python', Path(sys.base_prefix)/'LICENSE.txt'),
                         ('Tcl', tcl/'license.terms'), ('Tk', tkpath/'license.terms')]:
            dest = root/'licenses'/(label+'.txt')
            if f.is_file():
                shutil.copyfile(f, dest)
            elif label == 'Tcl':
                # Some Windows runtimes supply the Tcl/Tk notice only under Tk.
                # Preserve the Tcl startup file attribution and the complete
                # notice, including the origin of this copy, without edits.
                source = tcl/'init.tcl'
                header = source.read_bytes().split(b'# This test',1)[0]
                notice = (tkpath/'license.terms').read_bytes()
                if b'Copyright' not in header or b'The authors hereby grant permission' not in notice:
                    raise SystemExit('缺少 Tcl/Tk 许可')
                dest.write_bytes(b'Tcl '+str(t.tk.call('info', 'patchlevel')).encode('ascii')+
                                 b'\nAttribution from Tcl init.tcl\n'+header+
                                 b'\nTcl/Tk notice supplied in Tk license.terms\n'+notice)
            else:
                raise SystemExit('未定位到发行许可 '+label)
    finally:
        t.destroy()


def main():
    from PyInstaller.__main__ import run
    from importlib.util import find_spec
    from importlib.metadata import distribution
    import hashlib
    from check_opensource_clean import scan, registered
    from duel_art import sign
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    output = ap.parse_args().output.resolve()
    if sys.platform != 'win32' or sys.maxsize < 2**32:
        raise SystemExit('请使用 64 位 Windows 和 Python 3.12')
    if root == output or root in output.parents or output.exists() and any(output.iterdir()):
        raise SystemExit('输出目录必须为空，且位于源码目录之外。')
    errors = scan(root, release=True)['violations']
    if errors:
        raise SystemExit(f'请在全新的已核对源码目录打包。检查未通过 {errors[:4]}')
    dist = distribution('onnxruntime-directml')
    ort = Path(dist.locate_file('onnxruntime')).resolve()
    if (dist.version != '1.24.4' or Path(find_spec('onnxruntime').origin).resolve().parent != ort
            or not (ort/'capi'/'DirectML.dll').is_file()):
        raise SystemExit('请按 BUILD.md 选择随附 DirectML 的 ONNX Runtime 1.24.4。')
    os.chdir(root)
    work = output/'work'
    work.mkdir(parents=True)
    dnd = Path(find_spec('tkinterdnd2').origin).parent/'tkdnd'/'win-x64'
    if not dnd.is_dir():
        raise SystemExit('缺少 Windows tkdnd 组件。')
    ico = work/'alpha.ico'
    sign('app','#134742',256).save(ico, sizes=[(k,k) for k in (16,20,24,32,48,64,128,256)])
    version = work/'version.txt'
    version.write_text("""VSVersionInfo(
  ffi=FixedFileInfo(filevers=(0,2,0,0), prodvers=(0,2,0,0), mask=0x3f, flags=0,
                    OS=0x40004, fileType=1, subtype=0, date=(0,0)),
  kids=[StringFileInfo([StringTable('080404B0', [
    StringStruct('CompanyName', 'AlphaYYS'),
    StringStruct('FileDescription', 'AlphaYYS 斗技助手 V0.2 试用版'),
    StringStruct('FileVersion', 'V0.2'),
    StringStruct('InternalName', 'AlphaYYS'),
    StringStruct('LegalCopyright', 'Copyright (c) 2026 AlphaYYS'),
    StringStruct('OriginalFilename', 'AlphaYYS.exe'),
    StringStruct('ProductName', 'AlphaYYS'),
    StringStruct('ProductVersion', 'V0.2')])]),
    VarFileInfo([VarStruct('Translation', [2052, 1200])])])
""", encoding='utf8')
    args = ['--version-file='+str(version), '--name=AlphaYYS', '--onedir', '--windowed', '--noupx', '--noconfirm', '--icon='+str(ico),
            '--distpath', str(output/'dist'), '--specpath', str(work), '--workpath', str(work),
            '--collect-data=rapidocr_onnxruntime', '--collect-binaries=onnxruntime',
            '--collect-binaries=windows_capture', '--hidden-import=windows_capture.windows_capture',
            '--hidden-import=runpy', '--hidden-import=numpy', '--hidden-import=zlib']
    # This build only accepts local files and passes requests over standard I/O.
    # Omit unused URL clients and their optional stacks together.
    for name in ('http', 'ftplib', 'xmlrpc', 'xml.sax', 'urllib.request', 'urllib.error',
                 'urllib.response', 'ssl', '_ssl', 'mimetypes',
                 'numpy.f2py', 'charset_normalizer',
                 'yt_dlp', 'imageio_ffmpeg', 'pip', 'matplotlib', 'pytest', 'torch', 'requests',
                 'IPython', 'notebook', 'uvloop', 'setuptools', 'unittest', 'pandas', 'scipy'):
        args.append('--exclude-module='+name)
    for filename in DATA:
        args.append(f'--add-data={root/filename}{os.pathsep}.')
    for path in sorted(dnd.iterdir()):
        if path.suffix.lower() in ('.dll','.tcl'):
            args.append(f'--add-data={path}{os.pathsep}tkinterdnd2/tkdnd/win-x64')
    run([*args, str(root/'alpha_desktop.py')])
    dest = output/'dist'/'AlphaYYS'
    for name in ('DirectML.dll', 'onnxruntime.dll', 'onnxruntime_providers_shared.dll', 'onnxruntime_pybind11_state.pyd'):
        original = ort/'capi'/name
        bundled = dest/'_internal'/'onnxruntime'/'capi'/name
        if not bundled.is_file() or hashlib.sha256(bundled.read_bytes()).digest() != hashlib.sha256(original.read_bytes()).digest():
            raise SystemExit('缺少或混用了推理组件 ' + name)
    for name in (*DOCS, 'state-icon-signatures.npz'):
        shutil.copyfile(root/name, dest/name)
    shutil.copytree(root/'大脑', dest/'大脑')
    for p in (dest/'大脑').iterdir():
        if not registered('大脑/'+p.name,p.read_bytes()):
            raise SystemExit('决策程序内容发生变化。')
    # PyInstaller copies the Tcl logo examples and a multimedia reader by
    # default. Neither is used for the offline window stream.
    images = dest/'_internal'/'_tk_data'/'images'
    if images.is_dir():
        for p in images.iterdir():
            if p.is_file() and (p.suffix.lower() in ('.eps','.gif') or p.name=='README'):
                p.unlink()
        if not any(images.iterdir()):
            images.rmdir()
    for p in (dest/'_internal'/'cv2').glob('opencv_videoio_ffmpeg*_64.dll'):
        p.unlink()
    license_notices(dest)
    print('已生成便携目录。请复制到空目录再做运行自检。')


if __name__ == '__main__':
    main()
