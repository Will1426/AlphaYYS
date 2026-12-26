# 在 Windows x64 本地构建

使用全新解压的源码、64 位 Python 3.12 和随 Python 安装的 Tcl/Tk。在 `alpha_desktop.py` 所在目录打开 PowerShell。开发环境和输出目录放到源码树外。请先完成发布目录检查，再启动主程序。首次运行会在当前应用目录创建本机文件。

## 建立环境与自测

```powershell
py -3.12 -m venv ..\alpha-build
$py = (Resolve-Path ..\alpha-build\Scripts\python.exe).Path
& $py -B -X utf8 -m pip install --only-binary=:all: -r requirements.txt pyinstaller==6.22.3
& $py -B -X utf8 -m pip install --only-binary=:all: --no-deps --target ..\alpha-dml onnxruntime-directml==1.24.4
$env:PYTHONPATH = (Resolve-Path ..\alpha-dml).Path
& $py -B -X utf8 -m pip install --only-binary=:all: onnxruntime-directml==1.24.4
& $py -B -X utf8 -m pip check
& $py -B -X utf8 check_opensource_clean.py --release
& $py -B -X utf8 -m unittest -v test_duel_shell
```

自测使用临时合成数据，覆盖配装校验、跨进程协议、换决策程序、选人、技能表、临时目标和站位。发布检查会逐项检查目录内的文件，包括不在 Git 暂存区的文件。任何校验失败都应停止构建。普通 Git 仓库可另用 `--require-index` 检查暂存区。检查器无法判断素材是否获授权，请同时核对 [来源与授权](PUBLICATION.md)。

## 生成便携目录

```powershell
& $py -B -X utf8 build_portable.py --output ..\alpha-dist
Copy-Item -Recurse -LiteralPath ..\alpha-dist\dist\AlphaYYS -Destination '..\portable test'
Start-Process -FilePath '..\portable test\AlphaYYS.exe' -ArgumentList '--check-runtime' -WindowStyle Hidden -Wait -PassThru
Start-Process -FilePath '..\portable test\AlphaYYS.exe' -ArgumentList '--check-runtime','--cpu' -WindowStyle Hidden -Wait -PassThru
Get-Content -Encoding utf8 -LiteralPath '..\portable test\results\runtime-check.json'
```

测试目录须为新目录。PowerShell 里也可用 `Start-Process -FilePath '..\portable test\AlphaYYS.exe' -ArgumentList '--check-runtime','--cpu' -WindowStyle Hidden -Wait -PassThru` 等待图形程序退出。自检只读本地文件并识别合成数字，会检查拖入组件、图形捕获模块、决策程序入口与本地特征。正式分发使用**尚未启动过**的 `dist\AlphaYYS` 完整目录。请保留第三方许可、说明文件、`_internal`、`大脑`、两份 NPZ 识别特征和费用模型。不要将测试目录内的 `private`、`data` 或 `results` 打包。

运行源码可用 `& $py -B -X utf8 alpha_desktop.py`。附带的 `app.cmd`、`coach.cmd` 可在激活环境后使用。脚本也识别同级的 `.venv` 或上述同级目录外的 `alpha-build`。如需重打包，请在另一份干净源码上构建。

## 数据和接口

- 程序及训练好的模型采用 MIT。社区目录、识别特征、游戏内容和第三方依赖的适用条款见 [来源与署名](PUBLICATION.md) 和 [第三方声明](THIRD-PARTY.md)。公开模型和运行代码，训练环境和训练数据不公开。
- `vision-signatures.npz` 为必需。缺少 `state-icon-signatures.npz` 时运行时降级，完整发行包检查仍要求该文件。两份都用固定长度、版本内 SHA-256 与禁用 pickle 的数值读取方式。
- 独立目录 `alpha-dml` 中的运行库同时支持 GPU 和 CPU。请保留 `PYTHONPATH` 设置直到构建结束，避免打包时误用依赖自动安装的 CPU 版。默认识别方式由 `public-defaults.json` 的 `ocr_device` 记录，`auto` 优先 DirectML，失败时改用 CPU，`cpu` 只用 CPU。兼容模式始终只用 CPU。识别和决策在本机运行，侧栏与子进程限制在至多两个可用物理核上，混合架构优先小核。若系统不支持核型查询，按允许的处理器选择。
- 接口为 `arena-0.7`。决策程序放在应用程序旁的 `大脑` 目录，以 `entry.py` 为入口。只通过标准输入和标准输出传逐行 UTF-8 JSON，按 `start → gear → draft → act → finish` 运行。切换前关闭程序，完整替换文件夹，再使用原存档重新计算。兼容版本须能在随附解释器和已有依赖下运行，使用相同字段、技能编号和返回格式。运行时不需要改源码。若要将另一份模型重新制成发行包，须先独立复核内容和授权，更新仅用于发行核验的 `decision-files.json`，逐文件登记名称、字节数和 SHA-256。此表不参与运行。
- `test_duel_shell.py` 是这份运行源码的验收测试。旧版的对战、训练、复盘、浏览器工具及相应研究测试不随包提供。
