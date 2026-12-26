# 软件依赖与第三方模型

AlphaYYS 的 MIT 许可仅覆盖本项目原创部分。下列依赖和随附组件各自保留原许可。版本号按本次 Windows x64 构建记录。便携包 `licenses` 目录另存发行轮子附带的声明。识别特征和社区资料另见 [来源与署名](PUBLICATION.md)。

| 组件 | 用途及条款 |
| --- | --- |
| [Python 3.12](https://docs.python.org/3/license.html) | 内嵌解释器及标准库，PSF License 及随附声明 |
| [Tcl/Tk 8.6](https://www.tcl-lang.org/software/tcltk/license.html) | 窗口系统，Tcl/Tk 许可 |
| [tkinterdnd2 0.7.0](https://github.com/Eliav2/tkinterdnd2)、[tkdnd 2.10.3](https://github.com/petasis/tkdnd) | 文件拖放，保留组件许可与 Tcl/Tk 扩展声明 |
| [Pillow 13.0.0](https://python-pillow.org/) | 图形绘制，MIT-CMU 和图像库随附声明 |
| [NumPy 2.5.5](https://numpy.org/) | 数值计算，BSD-3-Clause、0BSD、MIT 等，含随包线性代数库声明 |
| [OpenCV 5.1.0.95](https://opencv.org/) | 图像处理，Apache-2.0、Python 轮子及其第三方组件声明 |
| [windows-capture 2.0.1](https://github.com/NiiightmareXD/windows-capture) | Window capture library，MIT，保留 NiiightmareXD 及项目贡献者权利 |
| [RapidOCR 1.4.4](https://github.com/RapidAI/RapidOCR) | 本地文字识别，Apache-2.0 |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | 检测 ch_PP-OCRv4_det_infer、识别 ch_PP-OCRv4_rec_infer、方向分类 ch_ppocr_mobile_v2.0_cls_infer，保留原权利人及 [模型许可](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md)，适用 Apache-2.0 |
| [ONNX Runtime DirectML 1.24.4](https://github.com/microsoft/onnxruntime) | 模型推理，MIT，随附 ThirdPartyNotices 和 Privacy.md |
| [Microsoft DirectML 1.15.4](https://github.com/microsoft/DirectML) | GPU 加速。单独许可见便携包 `licenses` 下的 DirectML-LICENSE.txt、DirectML-LICENSE-CODE.txt 和 DirectML-ThirdPartyNotices.txt |
| [FlatBuffers 26.12.11](https://github.com/google/flatbuffers) | 序列化，Apache-2.0 |
| [Protocol Buffers 7.37.1](https://github.com/protocolbuffers/protobuf) | 序列化，BSD-3-Clause |
| [PyYAML 6.0.5](https://pyyaml.org/) | 识别配置，MIT |
| [Pyclipper 1.4.0](https://github.com/fonttools/pyclipper) | 几何计算，MIT，Clipper 部分适用 Boost Software License |
| [Shapely 2.2.0](https://shapely.readthedocs.io/)、[GEOS](https://libgeos.org/) | 几何计算，BSD-3-Clause，GEOS 适用 LGPL，保留动态库及随附声明 |
| [six 1.17.0](https://github.com/benjaminp/six) | 兼容层，MIT |
| [packaging 26.4](https://github.com/pypa/packaging) | 版本解析，Apache-2.0 或 BSD-2-Clause |
| [PyInstaller 6.22.3](https://pyinstaller.org/) | 构建工具及引导程序，GPL-2.0-or-later 与分发例外，详见 [许可](https://pyinstaller.org/en/stable/license.html) |

本版使用 Windows 提供的桌面组件及系统字体。Microsoft Windows、Microsoft Visual C++ 运行库和相关系统组件遵循 Microsoft 的条款。只在构建或离线核对时使用的开发工具不随应用运行。
