# 在 AutoDL 运行 12 个对比模型

**交付目标**　6 个少样本方法各 90 条，6 个零样本方法各 18 条，共 648 条。最后把一个 `return_*.tar.gz` 文件下载到电脑，核验后交给组长。无需上传原来的 Tip-Adapter 项目，也不用下载训练缓存。

**先确认分工。** 12 项全跑按第 1–10 步执行。仅分配到 APE-T 和微调版 DMN 时，做完第 1–5 步直接进入[双模型补跑](#pair)，交付 180 条。只跑零样本或少样本请看[分组运行](#suite)。全量已包含这两项，同一工作目录一次只开一个队列。

本文按 Windows 电脑和一台 AutoDL 单卡 Linux 实例编写。标有 **云端** 的命令粘贴到 AutoDL 的 JupyterLab 终端。标有 **本机** 的命令在自己电脑的 PowerShell 执行。第一次按顺序做。已经开始跑的同学直接看[第 8 步](#step8)。

<a id="protocol"></a>
## 开跑前确认对比口径

**V24（Tip-Adapter-F-Plus，S3）属于冻结 CLIP 主干的可训练少样本方法，另含传导式测试时适应。** 它和下表各方法都用于图像分类，但使用的标注、梯度和测试信息不同。shot 统计每类带标签的支持样本数。下表的“训练”指下游适配时通过梯度优化参数，不包含 CLIP 预训练。验证集选参、闭式估计及缓存更新分别说明。

| 方法 | 支持集 | 有监督梯度训练 | 测试阶段 | 本仓库入口 |
|---|---|---|---|---|
| V24（本文） | 1/2/4/8/16 | 有 | 无标签测试特征上优化仿射参数，更新动态缓存 | 主项目单独运行 |
| APE-T、CLAP、ProKeR + CLAP | 同上 | 有 | 用训练好的分类器预测 | `--methods APE-T CLAP ProKeR_CLAP_joint` |
| DMN 微调版 | 同上 | 有 | 微调后按预测更新动态记忆 | `--methods DMN`，自动加 `--ft` |
| Tip-Adapter-F、FMA、TOGA | 同上 | 有 | 使用已训练的模型 | 已有结果，TOGA 可选 |
| GDA-CLIP、TIMO-S | 同上 | 无 | 从支持集估计统计量，验证选参后预测 | `--methods GDA-CLIP TIMO-S` |
| Zero-shot CLIP | 0 | 无 | 固定文本分类器，项目使用验证集选择文本权重 | 已有结果 |
| TDA、BoostAdapter、DOTA | 0 | 无 | 在线更新缓存或分布统计量，无反向传播 | `--methods TDA BoostAdapter DOTA` |
| DPE | 0 | 无 | 使用无标签测试输入，反向传播更新原型残差 | `--methods DPE` |
| ZLaP | 0 | 无 | 整个无标签测试集联合构图和标签传播 | `--methods ZLaP` |
| ZERO | 0 | 无 | 单图多视图筛选和投票 | `--methods ZERO` |

**如何核对 V24。** 主项目 `Tip-Adapter/run_comparative.py` 读取 `result['Plus']['S3']`。在 `experiments/plus_pipeline.py` 中，S2A 使用 `train_loader_F` 的标签做交叉熵监督，CLIP 图像编码在 `torch.no_grad()` 内，适配参数通过 AdamW 更新。S3 以无标签测试特征计算熵、多样性和锚定损失，更新 `tta_gamma`、`tta_shift` 和动态缓存，按验证集选步。选择初始状态也不改变整个流程执行过优化的事实。V24 代码在主项目中，运行本仓库不会重跑 V24。

**论文汇总。** 0-shot 单列为参考，少样本按相同 shot 比较，标明是否利用测试流或完整测试集。若要衡量传导式适应带来的增益，另列同一配置、同一种子的 V24 S2 与 S3 差值。不要将 S3 与仅逐图推理方法的差值全部归因于监督训练。旧版 APE 和 DMN-TF† 不得直接改名为 APE-T 和 DMN。

## 已有旧版目录时

保留原工作目录。新清单与旧缓存、成绩不兼容，不能在已运行的旧目录直接续跑新版。旧数据在下列位置时，可在云端新建一份代码目录并复用 DATA。确认目标目录尚不存在。

```bash
cd /root/autodl-tmp
test -d TAP-Baselines/DATA && git clone https://github.com/zhaihuahua78/TAP-Baselines.git TAP-Baselines-v2 && ln -s /root/autodl-tmp/TAP-Baselines/DATA TAP-Baselines-v2/DATA
cd /root/autodl-tmp/TAP-Baselines-v2 && python run.py check
```

校验成功后跳到第 5 步，后续命令和下载路径中的目录名统一换成 `TAP-Baselines-v2`。同一版本中断时直接按第 8 步续跑。

## 1. 在电脑上检查文件，打开云端终端

1. **本机**　把收到的七个文件放进同一个文件夹。文件名应为 `dataset.part.00` 到 `dataset.part.06`。前六份各 1 GiB，最后一份约 630 MiB。保留原文件名，不用逐个解压。
2. **网页**　登录 [AutoDL 控制台](https://www.autodl.com/console/instance/list)，打开分配给你的实例。建议使用含 CUDA 版 PyTorch、torchvision 和 Python 3.10 或 3.11 的镜像。高 shot 的联合模型较占显存，先做第 6 步小试。
3. **网页**　实例运行后，点击对应行的 **JupyterLab**。在启动器里点 **Terminal / 终端**。找不到启动器时点左上角的 **＋**。
4. **云端**　复制下面整段，按回车。确认数据盘空间足够存放约 6.6 GiB 分卷、解压后的图像、权重和运行缓存。建议开跑前至少留 40 GiB，运行中继续关注剩余空间。

```bash
cd /root/autodl-tmp
mkdir -p upload
df -h .
nvidia-smi
python --version
```

如果没有识别到显卡，先确认实例是否以 GPU 模式开机。可以先传文件，暂缓跑实验。

## 2. 把代码放到 AutoDL

**云端**　首次运行执行以下命令。

```bash
cd /root/autodl-tmp
git clone https://github.com/zhaihuahua78/TAP-Baselines.git
cd /root/autodl-tmp/TAP-Baselines
ls run.py prepare_data.sh dataset.sha256
git rev-parse --short HEAD
```

能看到三个文件和一串提交编号就成功了。把编号记下来，方便排错。已经克隆过就直接进入该目录，实验开始后不要中途拉取新版。

**如果克隆超时或需要 GitHub 登录**，可以走下面的网页路径。

1. **本机**　用有仓库权限的账号打开 [GitHub 仓库](https://github.com/zhaihuahua78/TAP-Baselines)，点绿色 **Code → Download ZIP**。没有访问权限时请组长添加协作者，或由组长提供该 ZIP。不要在聊天里发送令牌。
2. **网页**　在 JupyterLab 左侧进入 `autodl-tmp/upload`，上传 `TAP-Baselines-main.zip`。
3. **云端**　仅在还没有 `TAP-Baselines` 目录时执行以下命令。看到已有目录提示时，先检查旧目录里有没有正在跑的任务或结果。

```bash
cd /root/autodl-tmp
if [ ! -e TAP-Baselines ] && [ ! -e TAP-Baselines-main ]; then
  python -m zipfile -e upload/TAP-Baselines-main.zip . && mv TAP-Baselines-main TAP-Baselines
fi
cd /root/autodl-tmp/TAP-Baselines
ls run.py prepare_data.sh dataset.sha256
```

## 3. 上传七个分卷

**方法 A，网页上传。** 在 JupyterLab 左侧文件栏进入 `autodl-tmp → upload`。点击向上箭头，选择七个分卷，也可以直接拖入。等待上传进度全部消失，刷新目录。若单个大文件上传中断，改用方法 B。

**方法 B，Windows 命令上传。** 在 AutoDL 的实例列表找到 SSH 登录指令。假设显示 `ssh -p 35394 root@region-1.autodl.com`，则端口是 `35394`，登录地址是 `root@region-1.autodl.com`。下面的值只是示例，请换成自己实例显示的值。

**本机 PowerShell**　打开存放七个分卷的文件夹，在地址栏输入 `powershell` 并回车。执行以下命令。首次连接请核对主机信息，按提示输入实例密码，输入时屏幕通常没有回显。

```powershell
$Port = 35394
$Server = "root@region-1.autodl.com"
$Parts = @(Get-ChildItem -File | Where-Object { $_.Name -match '^dataset\.part\.0[0-6]$' } | Select-Object -ExpandProperty FullName)
if ($Parts.Count -ne 7) { throw "请在七个分卷所在的文件夹打开 PowerShell" }
scp -P $Port @Parts "${Server}:/root/autodl-tmp/upload/"
```

如果只缺第 03 卷，在同一 PowerShell 窗口执行 `scp -P $Port .\dataset.part.03 "${Server}:/root/autodl-tmp/upload/"`。注意 scp 的端口参数使用大写 P。另见 [AutoDL 上传说明](https://www.autodl.com/docs/scp/)。

## 4. 校验、合并和解压数据

**云端**　分卷全部传完后执行。脚本先逐卷检查 SHA256，再按顺序合并并直接解压，省去保存中间 tar 文件的空间。

```bash
cd /root/autodl-tmp/TAP-Baselines
ls -lh /root/autodl-tmp/upload/dataset.part.*
bash prepare_data.sh
```

成功时七行均显示 `OK`，最后显示已还原 DATA。出现 `FAILED` 或找不到文件时，仅重传对应分卷，再运行脚本。已有 DATA 的同学无需重复解压，直接执行下方检查。

```bash
cd /root/autodl-tmp/TAP-Baselines
python run.py check
```

预期看到 dtd、caltech101、eurosat、oxford_pets、ucf101、food101 各一行 OK，最后显示 `Verified package and data`。若报路径错误，检查是否多套了一层 DATA。此时项目应位于以下位置。

```text
/root/autodl-tmp/
├── upload/                   七个分卷
└── TAP-Baselines/
    ├── run.py
    ├── src/
    └── DATA/
        ├── caltech-101/
        ├── dtd/
        ├── eurosat/
        ├── food-101/
        ├── oxford_pets/
        └── ucf101/
```

## 5. 安装依赖并准备 CLIP 权重

**云端**　使用镜像自带的 PyTorch 环境。以下命令不会主动安装另一套 torch。确保最后能打印 GPU 名称。

```bash
cd /root/autodl-tmp/TAP-Baselines
python -m pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
mkdir -p ~/.cache/clip
```

首次运行会尝试下载 ViT-B/16 权重。若云端无法访问下载站，可在电脑上下载 [项目所用的官方 ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)，或向组长索取已有文件。上传到第 3 步的 upload 目录，**仅手动上传时**在云端执行以下命令。

```bash
cd /root/autodl-tmp/upload
echo "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f  ViT-B-16.pt" | sha256sum -c - && cp ViT-B-16.pt ~/.cache/clip/
```

<a id="suite"></a>
## 分组运行（只负责一组时使用）

完成第 1–5 步后，在仓库根目录执行。只跑零样本用 `suite=zero`，只跑少样本将首行换成 `suite=few`。小试成功后才启动正式队列。

```bash
suite=zero
python run.py smoke --suite "$suite" && {
  nohup python -u run.py run --suite "$suite" >> "$suite.log" 2>&1 < /dev/null &
  echo $! > "$suite.pid"
}
```

重新打开终端后先进入仓库，按原分工设置首行。进程结束且六项齐全后再打包。

```bash
suite=zero
ps -p "$(cat "$suite.pid")" -o pid,etime,cmd
tail -n 20 "$suite.log"
python run.py status --suite "$suite"
```

```bash
python run.py pack --suite "$suite" && sha256sum "return_${suite}.tar.gz"
```

- 零样本应为 6 × 18/18，下载 `return_zero.tar.gz`，验收 108 条。结果位于 `results/方法/数据集/0/seed/`，test.json 记录测试顺序摘要。三次改变顺序或增强，共用同一测试集。ZLaP 使用完整无标签测试集，BoostAdapter 和 ZERO 各使用 64 个视图，耗时可能较长。
- 少样本应为 6 × 90/90，下载 `return_few.tar.gz`，验收 540 条。仅补三个统一版本时，以上各条 Python 命令将 `--suite "$suite"` 换成 `--methods APE-T GDA-CLIP DMN`，日志变量改为 `suite=APE-T_GDA-CLIP_DMN`，交付 `return_APE-T_GDA-CLIP_DMN.tar.gz` 共 270 条。
- 按第 10 步替换文件名并核验，无需再跑全量。中断后只启动原分组，已完成项会自动跳过。使用同一批新结果重算均值和总体标准差，不能把新版标准差填到旧版均值旁。

### 仅补跑可训练少样本方法

如分工只包含本仓库默认队列中的四个有监督训练方法，完成第 5 步后使用下列命令。已跑全量或少样本组时无需再训练。单独验收时可以直接执行 status 和 pack。

```bash
methods=(APE-T CLAP ProKeR_CLAP_joint DMN)
python run.py smoke --methods "${methods[@]}" && {
  nohup python -u run.py run --methods "${methods[@]}" >> supervised.log 2>&1 < /dev/null &
  echo $! > supervised.pid
}
```

重新连接后进入仓库，检查进程和结果。四项均为 90/90，且进程退出后再打包。第 10 步按下方文件名验收 360 条。

```bash
ps -p "$(cat supervised.pid)" -o pid,etime,cmd
python run.py status --methods APE-T CLAP ProKeR_CLAP_joint DMN
python run.py pack --methods APE-T CLAP ProKeR_CLAP_joint DMN && sha256sum return_APE-T_CLAP_ProKeR_CLAP_joint_DMN.tar.gz
```

<a id="pair"></a>
## 仅补跑 APE-T 和微调版 DMN

**全跑 12 项请跳过本节，直接到[第 6 步](#step6)。** 本节所有命令使用同一组参数 `--methods APE-T DMN`。APE-T 训练残差和样本权重，DMN 由调度器自动传入 `--ft`，验证选参后锁定权重测试。无需手动加 `--ft`，不要导入旧 APE 或 DMN-TF 结果。

**小试。** 在云端依次执行，等待结束。APE-T 使用 DTD，DMN 使用 Caltech101，均为 1-shot、seed 1。首次运行两项都应为 1/90。已通过的结果会自动跳过。

```bash
cd /root/autodl-tmp/TAP-Baselines
python -u run.py smoke --methods APE-T DMN
python run.py status --methods APE-T DMN
```

**正式启动或中断后续跑。** 先确认小试成功，当前目录没有其他队列运行。按 Ctrl+C 退出日志查看不会终止后台任务。

```bash
cd /root/autodl-tmp/TAP-Baselines
nohup python -u run.py run --methods APE-T DMN >> pair.log 2>&1 < /dev/null &
echo $! > pair.pid
tail -f pair.log
```

**检查进度。** 如果出现 FAILED，查看对应格的日志。先确认原进程已退出，再按上段命令续跑。若是代码或环境版本不一致，请保留工作目录并联系组长。

```bash
cd /root/autodl-tmp/TAP-Baselines
ps -p "$(cat pair.pid)" -o pid,etime,cmd
tail -n 20 pair.log
python run.py status --methods APE-T DMN
```

**打包。** 等进程退出，确认 APE-T 和 DMN 都是 90/90。两份 `results/方法/summary.csv` 各有 30 行数据，含 seed1、seed2、seed3、mean 和 std_ddof0。DMN 每组另有 val.log 记录选参。

```bash
cd /root/autodl-tmp/TAP-Baselines
python run.py pack --methods APE-T DMN && sha256sum return_APE-T_DMN.tar.gz
```

**本机验收。** 从 JupyterLab 下载 `return_APE-T_DMN.tar.gz`，在文件所在目录打开 PowerShell。核对哈希与云端一致，两个计数应各为 90。交付压缩包和校验值后，本分工结束，无需继续第 6–10 步。

```powershell
$File = "return_APE-T_DMN.tar.gz"
Get-FileHash -Algorithm SHA256 -LiteralPath $File
$Entries = tar -tzf $File
foreach ($Method in 'APE-T','DMN') {
    $Count = @($Entries | Select-String "^$Method/[^/]+/[0-9]+/[123]/result\.json$").Count
    Write-Output "$Method $Count/90"
}
```

<a id="step6"></a>
## 6. 每个模型先跑一个小实验

**云端**　下方任务在后台运行，关闭网页后仍继续，实例必须保持开机。

```bash
cd /root/autodl-tmp/TAP-Baselines
nohup python -u run.py smoke > smoke.log 2>&1 < /dev/null &
echo $! > smoke.pid
tail -f smoke.log
```

按 **Ctrl+C** 只退出上面的日志查看。用以下命令检查进度。

```bash
cd /root/autodl-tmp/TAP-Baselines
ps -p "$(cat smoke.pid)" -o pid,etime,cmd
tail -n 25 smoke.log
python run.py status
```

首次运行时，DMN 跑 Caltech101，其他方法跑 DTD，均为 seed 1。**等进程结束，少样本六项均为 1/90（1-shot），零样本六项均为 1/18（0-shot）后再继续**。若是续跑，已通过的数量可以更多。遇到 FAILED 先看第 8 步。小试结果计入正式成绩。

## 7. 启动正式实验

**云端**　只启动一次。默认运行 GDA-CLIP（TIMO 实现）、ProKeR + CLAP、CLAP、TIMO-S、APE-T、微调版 DMN，以及 TDA、ZLaP、DPE、BoostAdapter、ZERO、DOTA。每篇论文固定一个版本，不再跑单独的 ProKeR、TIMO、APE 或 DMN-TF。CLAP 来自另一篇论文。不要另开一份任务，也不用手动循环 seed。

```bash
cd /root/autodl-tmp/TAP-Baselines
nohup python -u run.py run >> full.log 2>&1 < /dev/null &
echo $! > full.pid
tail -f full.log
```

看见 `Running` 后可以按 **Ctrl+C** 退出日志查看。不要在任务运行期间关机、释放实例或更改环境。

<a id="step8"></a>
## 8. 查看进度、排错和断点续跑

**云端**　重新打开 JupyterLab 终端后执行。

```bash
cd /root/autodl-tmp/TAP-Baselines
ps -p "$(cat full.pid)" -o pid,etime,cmd
tail -n 20 full.log
python run.py status
nvidia-smi
df -h .
```

主日志只记录任务切换，单格可能很久没有新行。看 `Running 方法 数据集 shot seed`，按下方格式查看对应的详细日志。例如 DMN 的小试先产出 val.log，测试开始后才会有 run.log。

```bash
cd /root/autodl-tmp/TAP-Baselines
tail -n 40 results/DMN/caltech101/1/1/val.log
tail -n 40 results/DMN/caltech101/1/1/run.log
```

| 现象 | 操作 |
|---|---|
| 关闭网页后重新连接 | 先看 ps 和 status，仍在运行就继续等 |
| 小试失败 | 查看 smoke.log 和对应格的 run.log、extract.log 或 val.log。原进程退出后，修好问题再执行第 6 步 |
| 正式任务中断或个别模型失败 | 查看 full.log 中的 FAILED。修复后确认进程已结束，再执行第 7 步，完整结果会自动跳过 |
| 找不到 full.pid | 先确认已进入项目目录。只启动过小试时看 smoke.pid 和 smoke.log |
| BlockingIOError | 检查已有进程，不要删锁文件或重复启动 |
| CUDA out of memory | 保存模型名、数据集、shot、seed、最后 40 行日志和 nvidia-smi 输出，发给组长。保留原配置 |
| Changed source、Unexpected split 或结果不一致 | 停止续跑并联系组长，保留原始目录。不要自行执行 freeze.py 或手填成绩 |

某一方法失败后程序会继续其他方法，所以看到程序结束不代表全部完成。以 status 为准。

## 9. 验收并生成回传包

**云端**　确认正式进程已退出，再执行以下步骤。

```bash
cd /root/autodl-tmp/TAP-Baselines
python run.py status
```

应当看到以下 12 行。

```text
GDA-CLIP 90/90
ProKeR_CLAP_joint 90/90
CLAP 90/90
TIMO-S 90/90
APE-T 90/90
DMN 90/90
TDA 18/18
ZLaP 18/18
DPE 18/18
BoostAdapter 18/18
ZERO 18/18
DOTA 18/18
```

12 行全部通过后执行以下命令。记录最后打印的 SHA256，下载后对照。

```bash
cd /root/autodl-tmp/TAP-Baselines
python run.py pack && sha256sum return_all.tar.gz
```

缺结果会拒绝打包。若组长只需要先收一个已经完成的模型，可以执行 `python run.py pack --methods GDA-CLIP`，得到 `return_GDA-CLIP.tar.gz`。完整包包含各模型 summary.csv、逐种子成绩、支持集或测试顺序清单和日志。

## 10. 下载到本机并交付

1. **网页**　在 JupyterLab 左侧进入 `autodl-tmp/TAP-Baselines`，点击刷新。右键第 9 步生成的 `return_all.tar.gz`，选 **Download / 下载**。等待浏览器下载完成。无需下载 DATA、work、src 或整个实例。
2. **本机**　如果浏览器下载不稳定，也可以打开 Windows PowerShell，用自己实例的端口和地址执行以下命令。两种下载方式任选其一。

```powershell
$Port = 35394
$Server = "root@region-1.autodl.com"
Set-Location "$HOME\Downloads"
scp -P $Port "${Server}:/root/autodl-tmp/TAP-Baselines/return_all.tar.gz" .
```

3. **本机**　打开实际下载目录，在地址栏输入 `powershell` 并回车，执行以下命令。若浏览器给文件名加了序号，先把命令中的文件名改成实际名称。

```powershell
$File = "return_all.tar.gz"
Get-FileHash -Algorithm SHA256 -LiteralPath $File
(tar -tzf $File | Select-String '/result\.json$').Count
```

4. 对照第 9 步的 SHA256，忽略大小写。完整包计数应为 **648**。校验不一致时重新下载。把原始压缩包、校验值和第 9 步的进度截图发给组长。另见 [AutoDL 下载说明](https://www.autodl.com/docs/down/)。
5. 确认本机已安全保存结果、没有其他任务后，在控制台关机以节省费用。组长验收前保留云端工作目录，不要释放实例。

