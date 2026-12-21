# TAP-Baselines

**第一次在 AutoDL 跑实验，请从 [第 1 步开始，按顺序完成上传、运行和结果下载](AUTODL.md)。** 已拿到七个分卷的队员只需使用这个仓库。

**只负责 APE-T 与微调版 DMN 的同学**，完成环境准备后请走[双模型补跑流程](AUTODL.md#pair)。两项已计入默认队列，合计 180 条。仅负责零样本的同学请看[分组运行](AUTODL.md#suite)。

用于补齐 CLIP ViT-B/16 零样本和少样本对比实验。单卡串行运行，独立管理数据、缓存和结果。克隆本仓库即可使用，不依赖 Tip-Adapter 项目或旧实验压缩包。

## 与 V24 的对比口径

V24 冻结 CLIP 主干，在少样本支持集上训练适配参数，并对无标签测试特征进行传导式适应。默认队列中 APE-T、CLAP、ProKeR + CLAP、微调版 DMN 同样使用少样本监督训练。GDA-CLIP、TIMO-S 使用标注支持集但免梯度训练。六个零样本方法另作参考，其中 DPE 在测试时执行梯度优化。详见[方法分类、代码依据和运行分组](AUTODL.md#protocol)。

## 实验范围

每篇论文预先选定一个版本。全部数据集和 shot 共用同一名单，不根据本次 test 结果更换版本。

| 论文对应方法 | 本次只跑 | 不重复跑 |
|---|---|---|
| GDA | GDA-CLIP（TIMO 实现） | 独立 GDA |
| APE | APE-T（训练版） | APE（免训练版） |
| DMN | DMN（自动启用 `--ft`） | DMN-TF |
| TIMO | TIMO-S | TIMO |
| ProKeR | ProKeR + CLAP | 单独的 ProKeR |

CLAP 有独立论文，保留其单独结果。APE-T 和微调版 DMN 是本轮预选版本，原表只有 APE 和 DMN-TF 的成绩，尚不能据此判定新版在本项目中更高。汇总时用新版本的三种子均值和标准差整行替换，保留旧表供核对。微调版 DMN 以验证集选参，移除旧行中表示测试标签搜索的 †。

**版本依据**　项目旧表按六个数据集、五档 shot 等权平均。GDA-CLIP（TIMO）为 82.04%，独立 GDA 为 81.62%，相差 0.42 个百分点。原 APE 为 81.40%，原 DMN-TF† 为 81.35%，后者曾用测试标签选参。这些都是历史参考值，不能当作新队列的测量值。

### 少样本任务（540 条）

| 运行参数 | 主表方法 | 选型及实现 |
|---|---|---|
| GDA-CLIP | GDA-CLIP (TIMO) | [GDA](https://github.com/mrflogs/ICLR24) 在 TIMO 中的实现，使用 CuPL 文本均值，val 选 alpha |
| ProKeR_CLAP_joint | ProKeR + CLAP | [ProKeR 论文](https://arxiv.org/abs/2501.11175) 联合训练版，按 shot 加载固定配置 |
| CLAP | CLAP | [CLAP 论文](https://arxiv.org/abs/2312.12730) 单独一行，使用 ProKeR 仓库的 CLAP 实现 |
| TIMO-S | TIMO-S | [TIMO 论文](https://arxiv.org/abs/2412.11375) 的增强版，在 val 上选择提示权重和融合参数 |
| APE-T | APE-T | 参照 [APE 论文](https://arxiv.org/abs/2304.01195) 和[作者实现](https://github.com/yangyangyang127/APE/tree/70460de74d1e967f8b4d270b3419373694758536) 适配，val 选轮次、beta 和 alpha |
| DMN | DMN | [DMN 论文](https://arxiv.org/abs/2403.17589) 的少样本微调版，训练与验证结束后，测试进程加载固定模型与融合权重并重置动态记忆 |

每个方法覆盖 DTD、Caltech101、EuroSAT、OxfordPets、UCF101、Food101，shot 为 1、2、4、8、16，seed 为 1、2、3。每项 90 条。FMA 已有独立成绩，不重复采集。TOGA 保留为可选任务，不计入默认队列。

### 零样本任务（108 条）

| 方法 | 模式 | 记录方式 |
|---|---|---|
| TDA、DPE、BoostAdapter、DOTA | 在线测试时适应 | 每次重置状态，按 seed 打乱测试流 |
| ZERO | 多视图投票 | 每张图像独立预测 |
| ZLaP | 传导式标签传播 | 联合使用完整无标签测试集，按类求解稀疏线性系统 |

仅跑 0-shot，每项 6 个数据集 × 3 个 seed = 18 条。BoostAdapter、ZERO 每张图使用原图和 63 个随机增强视图。三次共用固定测试集，标准差反映顺序或增强带来的波动，不代表三次标注划分。ZLaP 通常对顺序不敏感，标准差可能为零。项目适配版统一加载图像与 CLIP，采用各自提示策略。ZERO 和 ZLaP 为本地实现，ZLaP 使用 PyTorch 分块近邻和 SciPy 求解器。详见[上游版本和许可](src/zeroshot/SOURCES.md)。

默认 12 项共 648 条。已有成绩的 Zero-shot CLIP 与方法 ZERO 分开统计，前者不在本轮队列中。更换代码清单后请使用新目录，只复用 DATA 和预训练权重。

## 单卡运行

建议使用 Linux、Python 3.10 或 3.11，预装相互匹配的 CUDA PyTorch 和 torchvision。首次加载 CLIP 需要网络或预先准备好 ~/.cache/clip/ViT-B-16.pt。以下命令均在仓库根目录运行。

若七个分卷位于当前目录，可在空的数据目录环境中还原。已有 DATA 时跳过还原。

```bash
cat dataset.part.0{0..6} > dataset.tar
echo "8a8edb8bfdaf9e05103ec5a00c06d2b9b091e908dc75c186c6321ceaca8eb89c  dataset.tar" | sha256sum -c - && tar -xf dataset.tar
```

```bash
python -m pip install -r requirements.txt
python -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python run.py check
python run.py smoke
```

check 校验代码清单、划分、图像路径和跨种子采样。smoke 每种方法跑 seed 1，少样本 1-shot，零样本 0-shot，DMN 使用 Caltech101，其余使用 DTD。查看 results 下的日志，首次运行分别应为 1/90 和 1/18。确认全部成功后继续。

```bash
python run.py run
python run.py status
python run.py pack
```

- smoke、run、status、pack 可统一追加 `--suite zero` 或 `--suite few`。完整包、零样本包、少样本包分别为 return_all.tar.gz、return_zero.tar.gz、return_few.tar.gz。
- 数据位于别处时，给每条 run.py 命令追加 `--data /绝对路径/DATA`。
- 断点续跑使用原命令。每个方法遇到失败时保留日志并继续下一方法，结束时返回错误。单独重试可用 `python run.py run --methods TIMO-S`。不要并发写入同一份工作目录。
- 所有正式结果按 results/方法/数据集/shot/seed 存储。每项包含 result.json、run.log 和 support.json（零样本为 test.json，记录顺序哈希及样本数），DMN 另有 val.log。summary.csv 保留三次 Top-1、均值和总体标准差。仅在三个 seed 齐全时计算统计量。
- 交付回传包 return_*.tar.gz。单项交付可用 `python run.py pack --methods DMN`。保留原始运行目录至验收完成。
- 如另行分配 TOGA，先安装 `torch-geometric==2.6.1`，再为 smoke、run、status、pack 追加 `--methods TOGA`。

## 协议和适配

训练图像按 Zhou 划分、类别和 seed 统一抽取，记录实际路径。验证集和测试集互斥。保留各模型各自的提示词和增强方式。允许各方法按既定协议使用无标签测试输入。测试标签仅用于评估。禁止根据测试精度挑选种子或变体。

- GDA-CLIP、TIMO-S 与 APE-T 共享图像特征。TIMO-S 按上游搜索 gamma 和 10 个候选提示数量。APE-T 使用完整提示均值，学习类别残差与样本权重。原 RN50 配置的通道预算按 512/1024 缩放，保留原配置的学习率、训练轮次及搜索网格。训练使用 FP32 可学习参数。此实现属于项目适配复现。
- CLAP 和联合版使用独立固定配置。CLAP 的约束初始化使用 one-hot 标签。联合版对固定核矩阵只做一次 LU 分解。高 shot 的核矩阵显存需求较大，出现 OOM 时保留日志，勿自行缩减支持集。
- DMN 按 Zhou 类别编号建立文本顺序，使用训练集微调。val 搜索三个融合系数，test 不再搜索。测试流的动态更新使用预测结果。
- 运行清单 manifest.json 校验代码与配置。维护者修改实现后，用 `python freeze.py` 生成新清单，在干净的新工作目录重新运行。不要混合不同版本的结果。

## 测试与来源

`python tests/cpu.py` 验证合成特征下的计算，`python tests/simulate_queue.py DATA` 在临时目录验证调度、续跑、拒收错误记录及回传打包，并核对 108 条零样本及 648 条合并记录，同时检查 APE-T 与微调版 DMN 共 180 条模拟结果、三种子标准差及验证日志。真实 GPU 冒烟测试需运行 smoke。

本仓库从本地实验源码整理，包含上游项目的适配代码。参见 src 内保留的 README 和 LICENSE，以及 [ProKeR](https://github.com/ybendou/ProKeR)、[TIMO](https://github.com/lyymuwu/TIMO)、[DMN](https://github.com/YBZh/DMN)、[CLIP](https://github.com/openai/CLIP)。建议用于团队私有协作，公开发布前核对各上游项目的授权范围。

