# 来源与分发说明

## 社区资料

`offline-roster.json` 采用[阴阳师灰机 Wiki](https://yys.huijiwiki.com/)贡献者提供、[Free-swallow1/dsh-onmyoji-guide（yys-bot）](https://github.com/Free-swallow1/dsh-onmyoji-guide/blob/main/NOTICE)整理的社区数据。按上游说明，整理过程使用 deepseek-v4.1flash-1017。版本为 [2026-11-03 的数据目录](https://github.com/Free-swallow1/dsh-onmyoji-guide/tree/9ec39e803584/data)，完整提交标识在 `public-models.json` 的 `catalog_revision`。

本项目从 characters 和 souls 表选取名称、编号、基础属性及套装分类，调整字段顺序并省略图片、技能长文、传记和账号信息。社区目录衍生部分继续采用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode)，转载时请署名并注明改动，仅限非商业用途，以相同方式共享。`extra` 的额外公开面板逐条保留来源，包括 [Guide My Onmyoji](https://guidemyoji.com/) 和公开报道。平安志提供用户自行导出的快照格式。

用户使用时无需指定游戏安装目录。公开包不含游戏程序、脚本、完整图集、私人录像、账号库存或对局数据库。游戏内容和商标归网易及相应权利人。名称、编号、消耗等用于指明对应内容。上述社区资料及其衍生部分的授权独立于项目代码和模型的 MIT 许可。

`vision-signatures.npz` 和 `duel-badge-model.json` 是本地画面匹配用的数值参考。角色、技能和界面识别参考了[网易阴阳师官网](https://yys.163.com/)、[技能资料页](https://heian-tactics.vercel.app/shikigami/champions)、上文社区目录、游戏画面与人工核对样本。以归一化投影、量化轮廓、局部梯度方向统计和名称对应关系保存。特征条数包含多种视图和仅用于排除相似项的样本。相关美术与商标权利仍属于原权利人。 `state-icon-signatures.npz` 中的特征由游戏内的状态小图标计算得出，保留了低分辨率的图像信息。名称取自游戏内的状态名，没有保留名称的图标统一标为「其他状态」。这些图标、特征及状态名的权利属于原权利人，不在 MIT 许可范围内。

`public-models.json` 保留旧版的来源记录，清单中的 DINOv2 权重不在本版分发范围内，运行时也不会下载。

## 项目原创部分

本项目公开模型和运行代码。原创运行代码、界面绘图代码和训练好的模型按 [MIT 许可](LICENSE.md) 提供，包括本项目针对费用小牌和「诳默」整理的数值分类模型。决策程序的网络、数值表，`duel-panel-model.json`、`duel-state-model.json` 的判断树，以及 `skill-targets.json` 等目标规则由本项目内部的对局记录统计或训练得到，训练环境和记录不公开。项目另行整理了技能类别、别名和界面短提示。分发的模型文件可用于推理，训练数据不公开。

## 软件与模型

| 用途 | 项目与说明 |
|---|---|
| 文字识别 | [RapidOCR](https://github.com/RapidAI/RapidOCR) 与 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)。三个 ONNX 权重为 ch_PP-OCRv4_det_infer、ch_PP-OCRv4_rec_infer、ch_ppocr_mobile_v2.0_cls_infer。详见 [RapidOCR 模型许可](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md)与 Apache-2.0 声明。 |
| 窗口捕获 | [windows-capture](https://github.com/NiiightmareXD/windows-capture) 和 Windows Graphics Capture。 |
| 推理与图像处理 | [ONNX Runtime](https://github.com/microsoft/onnxruntime)、[DirectML](https://github.com/microsoft/DirectML)、[OpenCV](https://opencv.org/)、[NumPy](https://numpy.org/)、[Pillow](https://python-pillow.org/) 等。 |
| 桌面与打包 | Python、Tcl/Tk、[tkinterdnd2](https://github.com/Eliav2/tkinterdnd2)、tkdnd、[PyInstaller](https://pyinstaller.org/)。 |

便携包根目录的 `licenses` 收录相关上游声明。程序的免费试用说明不改变第三方的许可。版本及许可逐项见 [第三方软件与模型](THIRD-PARTY.md)。

## 发布边界

本软件免费，仅读取可见窗口画面并给出建议，所有游戏操作都由玩家自己完成。请只从干净的源码目录生成分发包。保留原始压缩包，勿分发用过的目录、库存、历史、报告或本机识别缓存。

## 面板与套装核对

面板优先采用玩家在本地导出的分项。可参阅[御怨般若的调整记录](https://www.gaoshouyou.com/zhuanqu/1006207.html)、[祸津神](https://yys.huijiwiki.com/wiki/祸津神)和[歌留多](https://yys.huijiwiki.com/wiki/歌留多)的资料。助势系列名称及六件生效规则参照[10 月 21 日维护公告](https://www.4399.com/pcgame/topic/54459041.html)。发布包中的测试使用合成数据。
