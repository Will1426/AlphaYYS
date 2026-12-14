# 来源与分发说明

## 社区资料

`offline-roster.json` 采用[阴阳师灰机 Wiki](https://yys.huijiwiki.com/)贡献者提供、[Free-swallow1/dsh-onmyoji-guide（yys-bot）](https://github.com/Free-swallow1/dsh-onmyoji-guide/blob/main/NOTICE)整理的社区数据。按上游说明，整理过程使用 deepseek-v4.1flash-1017。版本为 [2026-11-03 的数据目录](https://github.com/Free-swallow1/dsh-onmyoji-guide/tree/9ec39e803584/data)，完整提交标识在 `public-models.json` 的 `catalog_revision`。

本项目从 characters 和 souls 表选取名称、编号、基础属性及套装分类，调整字段顺序并省略图片、技能长文、传记和账号信息。社区目录衍生部分继续采用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode)，转载时请署名并注明改动，仅限非商业用途，以相同方式共享。`extra` 的额外公开面板逐条保留来源，包括 [Guide My Onmyoji](https://guidemyoji.com/) 和公开报道。平安志提供用户自行导出的快照格式。

式神规则为本项目的模拟实现，曾参考公开资料、对局观察和开发阶段的本地核验。简化、推断和未核实的数值均可能与游戏有差异。用户使用时无需指定游戏安装目录。公开包不含游戏程序、脚本、完整图集、私人录像、账号库存或对局数据库。游戏内容和商标归网易及相应权利人。上游数据许可只适用于其覆盖的内容，本次未给原创程序另选整仓许可证。

`vision-signatures.npz` 是本地画面匹配用的数值参考。角色、技能和界面识别参考了[网易阴阳师官网](https://yys.163.com/)、[技能资料页](https://heian-tactics.vercel.app/shikigami/champions)、上文社区目录、游戏画面与人工核对样本。以归一化投影、量化轮廓和名称对应关系保存。特征条数包含多种视图和仅用于排除相似项的样本。相关美术与商标权利仍属于原权利人。

## 软件与模型

| 用途 | 项目与说明 |
|---|---|
| 文字识别 | [RapidOCR](https://github.com/RapidAI/RapidOCR) 与 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)。三个 ONNX 权重为 ch_PP-OCRv4_det_infer、ch_PP-OCRv4_rec_infer、ch_ppocr_mobile_v2.0_cls_infer。详见 [RapidOCR 模型许可](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md)与 Apache-2.0 声明。 |
| 窗口捕获 | [windows-capture](https://github.com/NiiightmareXD/windows-capture) 和 Windows Graphics Capture。 |
| 推理与图像处理 | [ONNX Runtime](https://github.com/microsoft/onnxruntime)、[DirectML](https://github.com/microsoft/DirectML)、[OpenCV](https://opencv.org/)、[NumPy](https://numpy.org/)、[Pillow](https://python-pillow.org/) 等。 |
| 桌面与打包 | Python、Tcl/Tk、[tkinterdnd2](https://github.com/Eliav2/tkinterdnd2)、tkdnd、[PyInstaller](https://pyinstaller.org/)。 |

便携包根目录的 `licenses` 收录相关上游声明。程序的免费试用说明不改变第三方的许可。源码中保留了某些可选研究工具的下载入口及指纹，例如 DINOv2。它们不随本版便携目录分发，桌面程序不会自动下载。

## 发布边界

从全新源码树构建。只使用经检查的索引或干净压缩包。运行后生成的库存、历史、报告、原始导出、模型缓存、视频与裁片都留在本机。公开版的识别结果可能比开发演示更少。

## v0.1.1 面板与套装核对

面板优先采用玩家在本地导出的分项。可参阅[御怨般若的调整记录](https://www.gaoshouyou.com/zhuanqu/1006207.html)、[祸津神](https://yys.huijiwiki.com/wiki/祸津神)和[歌留多](https://yys.huijiwiki.com/wiki/歌留多)的资料。助势系列名称及六件生效规则参照[10 月 21 日维护公告](https://www.4399.com/pcgame/topic/54459041.html)。发布包中的测试使用合成数据。
