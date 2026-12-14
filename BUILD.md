# 本地构建与检查

使用全新的 Windows x64 源码目录。Python 环境和输出目录建议放在源码树外。需要 Python 3.12（含 Tk），完整测试还需要 Git 和可用桌面。

```powershell
py -3.12 -m venv ..\alpha-build
$py = (Resolve-Path ..\alpha-build\Scripts\python.exe).Path
& $py -X utf8 init_public.py --deps
& $py -X utf8 -m unittest discover
& $py -X utf8 check_opensource_clean.py
```

如果源码位于 Git 仓库，检查器会读取暂存区。发布前先确认全部暂存的路径，使用 `check_opensource_clean.py --require-index` 检查索引。它无法替代对旧提交、来源许可及压缩包内容的检查。

## 识别特征

请保留仓库根目录的 `vision-signatures.npz`。检查器与运行时只接受版本内登记的固定长度和 SHA-256，使用 `allow_pickle=False` 加载。不要自行打包 `private` 或开发机的 `data`。构建前会验证特征完整性。压缩参考已随源码提供，从头重建这些参考需要另备相应的参考样本。

## 生成便携程序

```powershell
& $py -m pip install pyinstaller==6.22.3
& $py -m pip install --no-deps --target ..\alpha-dml onnxruntime-directml==1.24.4
$env:PYTHONPATH = (Resolve-Path ..\alpha-dml).Path
& $py -X utf8 build_portable.py --output ..\alpha-dist
Remove-Item Env:PYTHONPATH
```

不指定 DirectML 的两行安装与路径设置时走 CPU 构建。使用 `..\alpha-dist\dist\AlphaYYS` 整个目录，另附说明与相应依赖的许可证。构建脚本会将角色模块放进程序并生成名称清单，在冻结环境无需扫描外部源码。

将程序复制到空白测试目录再启动。运行 `AlphaYYS.exe --check-runtime` 后，`_internal/results/runtime-check.json` 给出角色数量、Tk 拖入支持、窗口采集模块、识别后端与降级提示。此检查使用空白图，不采集游戏。`test_alpha_release.py` 使用合成库存。勿将测试运行后的文件夹重新压缩发布。
