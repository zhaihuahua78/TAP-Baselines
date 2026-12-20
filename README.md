# TAP-Baselines

**第一次在 AutoDL 跑实验，请从 [第 1 步开始，按顺序完成上传、运行和结果下载](AUTODL.md)。** 已拿到七个分卷的队员只需使用这个仓库。

**只负责 APE-T 与微调版 DMN 的同学**，完成环境准备后请走[双模型补跑流程](AUTODL.md#pair)。两项已计入默认六项，合计 180 条，整队仍为 540 条。已经跑完六项的同学无需再跑。

用于补齐 CLIP ViT-B/16 少样本对比实验。单卡串行运行，独立管理数据、缓存和结果。克隆本仓库即可使用，不依赖 Tip-Adapter 项目或旧实验压缩包。

## 实验范围

每篇论文预先选定一个在少样本任务中表现突出的完整版本。全部数据集和 shot 共用同一名单，不根据本次 test 结果更换版本。

| 论文对应方法 | 本次只跑 | 不重复跑 |
|---|---|---|
| APE | APE-T（训练版） | APE（免训练版） |
| DMN | DMN（自动启用 `--ft`） | DMN-TF |
| TIMO | TIMO-S | TIMO |
| ProKeR | ProKeR + CLAP | 单独的 ProKeR |

CLAP 有独立论文，保留其单独结果。APE-T 和微调版 DMN 是本轮预选版本，原表只有 APE 和 DMN-TF 的成绩，尚不能据此判定新版在本项目中更高。汇总时用新版本的三种子均值和标准差整行替换，保留旧表供核对。微调版 DMN 以验证集选参，移除旧行中表示测试标签搜索的 †。

### 六项默认任务

| 运行参数 | 主表方法 | 选型及实现 |
|---|---|---|
| GDA | GDA | [GDA](https://github.com/mrflogs/ICLR24) 的独立少样本实现，val 选 alpha |
| ProKeR_CLAP_joint | ProKeR + CLAP | [ProKeR 论文](https://arxiv.org/abs/2501.11175) 联合训练版，按 shot 加载固定配置 |
| CLAP | CLAP | [CLAP 论文](https://arxiv.org/abs/2312.12730) 单独一行，使用 ProKeR 仓库的 CLAP 实现 |
| TIMO-S | TIMO-S | [TIMO 论文](https://arxiv.org/abs/2412.11375) 的增强版，在 val 上选择提示权重和融合参数 |
| APE-T | APE-T | 参照 [APE 论文](https://arxiv.org/abs/2304.01195) 和[作者实现](https://github.com/yangyangyang127/APE/tree/70460de74d1e967f8b4d270b3419373694758536) 适配，val 选轮次、beta 和 alpha |
| DMN | DMN | [DMN 论文](https://arxiv.org/abs/2403.17589) 的少样本微调版，训练与验证结束后，测试进程加载固定模型与融合权重并重置动态记忆 |

每个方法覆盖 DTD、Caltech101、EuroSAT、OxfordPets、UCF101、Food101，shot 为 1、2、4、8、16，seed 为 1、2、3。默认共 540 条结果。FMA 已有独立成绩，不重复采集。TOGA 保留为可选任务，不计入默认队列。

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

check 校验代码清单、划分、图像路径和跨种子采样。smoke 每种方法跑 1-shot、seed 1，DMN 使用 Caltech101，其余使用 DTD。查看 results 下的日志，首次运行每项应为 1/90。确认全部成功后继续。

```bash
python run.py run
python run.py status
python run.py pack
```

- 数据位于别处时，给每条 run.py 命令追加 `--data /绝对路径/DATA`。
- 断点续跑使用原命令。每个方法遇到失败时保留日志并继续下一方法，结束时返回错误。单独重试可用 `python run.py run --methods TIMO-S`。不要并发写入同一份工作目录。
- 所有正式结果按 results/方法/数据集/shot/seed 存储。每项包含 result.json、support.json、run.log，DMN 另有 val.log。summary.csv 保留三次 Top-1、均值和总体标准差。仅在三个 seed 齐全时计算统计量。
- 交付回传包 return_*.tar.gz。单项交付可用 `python run.py pack --methods DMN`。保留原始运行目录至验收完成。
- 如另行分配 TOGA，先安装 `torch-geometric==2.6.1`，再为 smoke、run、status、pack 追加 `--methods TOGA`。

## 协议和适配

训练图像按 Zhou 划分、类别和 seed 统一抽取，记录实际路径。验证集和测试集互斥。保留各模型各自的提示词和增强方式。测试集只用于锁定配置后的正式评估。禁止根据测试精度挑选种子或变体。

- TIMO-S 与 APE-T 共享图像特征。TIMO-S 按上游搜索 gamma 和 10 个候选提示数量。APE-T 使用完整提示均值，学习类别残差与样本权重。原 RN50 配置的通道预算按 512/1024 缩放，保留原配置的学习率、训练轮次及搜索网格。训练使用 FP32 可学习参数。此实现属于项目适配复现。
- CLAP 和联合版使用独立固定配置。CLAP 的约束初始化使用 one-hot 标签。联合版对固定核矩阵只做一次 LU 分解。高 shot 的核矩阵显存需求较大，出现 OOM 时保留日志，勿自行缩减支持集。
- DMN 按 Zhou 类别编号建立文本顺序，使用训练集微调。val 搜索三个融合系数，test 不再搜索。测试流的动态更新使用预测结果。
- 运行清单 manifest.json 校验代码与配置。维护者修改实现后，用 `python freeze.py` 生成新清单，在干净的新工作目录重新运行。不要混合不同版本的结果。

## 测试与来源

`python tests/cpu.py` 验证合成特征下的计算，`python tests/simulate_queue.py DATA` 在临时目录验证调度、续跑、拒收错误记录及回传打包，并检查 APE-T 与微调版 DMN 共 180 条模拟结果、三种子标准差及验证日志。真实 GPU 冒烟测试需运行 smoke。

本仓库从本地实验源码整理，包含上游项目的适配代码。参见 src 内保留的 README 和 LICENSE，以及 [ProKeR](https://github.com/ybendou/ProKeR)、[TIMO](https://github.com/lyymuwu/TIMO)、[DMN](https://github.com/YBZh/DMN)、[CLIP](https://github.com/openai/CLIP)。建议用于团队私有协作，公开发布前核对各上游项目的授权范围。

