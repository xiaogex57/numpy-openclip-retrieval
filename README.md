# 用 NumPy 实现 OpenCLIP ViT-B-32 双向图文检索

深圳大学 Python 程序设计课程大项目。在课程给定的六个 Python 文件上完成 9 个练习、45 处计算，保留原始数据处理和测试入口。模型是课程包里的微调权重，无需训练或下载其他模型。运行依赖只有 NumPy 和 Pillow。

## 复现

在畅课的[课程大项目](https://lms.szu.edu.cn/course/33395/learning-activity#/249132)下载 **Python_Final_Project.zip**。仓库不包含课程权重、图片、原始 CSV 或教师参考向量。不要用压缩包里的未完成源码覆盖本仓库。

实测使用 macOS 14.5 arm64、Apple M3、8 GB 内存、Python 3.12.16、NumPy 2.2.6（Accelerate）和 Pillow 11.2.1。以下命令从空目录开始。已下载仓库的读者直接在项目根目录从第三行开始。

~~~bash
git clone https://github.com/xiaogex57/numpy-openclip-retrieval.git
cd numpy-openclip-retrieval
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/restore.py "$HOME/Downloads/Python_Final_Project.zip"
python test.py --check
~~~

Windows PowerShell 可用以下命令代替创建环境到自检的步骤。若下载文件被重命名，请按实填写路径。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\restore.py "$HOME\Downloads\Python_Final_Project.zip"
.\.venv\Scripts\python.exe test.py --check
~~~

**文件位置**　恢复脚本只提取 [SHA-256 清单](tools/assets.json) 列出的数据。根目录的 openclip.npz 提供模型权重与 BPE 合并规则，data.csv 用于扩充文本候选。demo_data/ 内有图片、cases.json 和 reference.npz。若采用手工恢复，请从课程 ZIP 的 Python_Final_Project/ 复制上述两个文件和 demo_data/ 到仓库根目录。用 python tools/restore.py 不带参数校验本地文件。校验冲突时先将旧数据移至其他目录，脚本不会用未知版本覆盖它。

## 运行

~~~bash
python test.py --text "a panda resting on a wooden platform" --output results
python test.py --image "results/text/01.jpg" --output results
python test.py --interactive
~~~

第一条输出最佳图片的路径，第二条以该图片反查图注和标题。两次结果分别保存在 results/text/ 和 results/image/，各有 01.jpg、01.txt 和 results.json。交互模式可连续输入文本或已有的图片路径，输入 q 退出。路径含空格时使用引号。

**候选范围**　默认只检索课程包中的 10 对图文。课程 test.py 保留了上游的 --full-gallery 参数，该模式还需父目录的 datasets/sources.csv 与 openclip_teacher/runs/current/gallery.npz。仅有 data.csv 不能运行该模式。本项目的扩充实验直接编码 CSV 中的额外文本，不需要教师全库特征。

## 代码导读

点击练习编号可直接查看对应的代码和中文注释。标有 `[TODO-XX]` 的步骤是补全内容，其余步骤由课程提供。

| 练习 | 代码位置 | 完成的计算 |
| --- | --- | --- |
| [TODO-01](image_encoder.py#L167-L176) | `ImageEncoder.patchify` | 重排图块的行列和通道，按顺序切出 49 个图块。 |
| [TODO-02](image_encoder.py#L38-L44) | `MultiHeadAttention.split_heads` | 每 64 维分成一个头，让每个头独立比较各个位置。 |
| [TODO-03](image_encoder.py#L46-L96) | `MultiHeadAttention.__call__` | 用 Q 和 K 算分，经缩放和稳定的 softmax 得到权重，对 V 加权求和，再合并各头。 |
| [TODO-04](image_encoder.py#L128-L152) | `TransformerBlock.__call__` | 先归一化再计算注意力和前馈网络，各通过一次残差连接更新输入。 |
| [TODO-05](image_encoder.py#L178-L194) | `ImageEncoder.embed` | 投影图块，插入 CLS，加入位置编码。 |
| [TODO-06](image_encoder.py#L196-L222) | `ImageEncoder.__call__` | 经过 12 层后取 CLS，投影到 512 维并做 L2 归一化。 |
| [TODO-07](text_encoder.py#L24-L63) | `TextEncoder.__call__` | 运行 12 层因果注意力，取首个 EOT 的特征并投影。 |
| [TODO-08](clip.py#L34-L40) | `CLIP.similarity` | 将归一化的图像矩阵乘以文本矩阵的转置，得到所有图文对的余弦相似度。 |
| [TODO-09](clip.py#L42-L76) | `CLIP.contrastive_loss` | 分别计算图找文与文找图的交叉熵，取平均值。 |

课程提供的 [图像预处理](preprocess_image.py)、[文本预处理](preprocess_text.py) 和 [测试入口](test.py) 仅将注释和说明改为中文，执行逻辑保持原样。参考数组只在验证阶段参与比较，不能作为模型输出。调试时不要给 Python 添加 `-O` 参数，以免关闭课程脚本中的断言。

## 复核与对照实验

~~~bash
python tools/checks.py
python tools/audit.py
python tools/retrieval.py
~~~

- checks.py 单独检查图块次序、多头拆分、因果性、空字符串、截断、重复及缺失 EOT、矩形相似度与损失。
- audit.py 报告逐元素偏差、单位长度误差、批量一致性和独立标量损失。用临时替换图块函数的方式重现错误轴序，退出上下文后自动恢复，不改源码。
- retrieval.py 比较图注加标题、只用图注、只用标题。以文章编号的 UTF-8 字节做 SHA-256，按摘要升序遍历，排除图库记录、空字段和重复文本，取前 90 条作为额外图找文候选。只新增文本，不添加图片。
- 默认输出是 runs/audit.json 和 runs/retrieval.json，可用 --out 指定新目录。编号从 1 开始，对应 retrieval.json 的 ids 顺序。scores 每行是一个查询，列是候选。rank 为对应文章的位置，rival 为除对应文章之外的最高分候选，margin 为对应分减去竞争分。MRR 是正确名次倒数的均值。

## 本次实测

课程包完整 ZIP 的 SHA-256 为 9dafb12805d5ea5a968fcec7d2039f1c0e271d4be69e2e74cf3318d73e4a1037。恢复脚本逐文件核对摘要，仓库内只保留清单。相同压缩内容重新打包时 ZIP 的摘要可能变化。

| 验证项 | 结果 | 证据 |
| --- | --- | --- |
| 原版自检 | 5 次文找图和 5 次图找文全部通过。770 个词元编号完全相等 | [原始终端输出](evidence/check.tty) |
| 教师 FP32 参考 | 图像和文本向量最大绝对误差分别约为 2.757e-7、1.937e-7 | [数值记录](evidence/audit.json) |
| 对称损失 | 1.2921942e-5。用 Python 标量独立复算得到 1.2922849e-5。将文本顺序反转后，损失为 22.507935 | [完整输出](evidence/audit.txt) |
| 单独测试 | 包括大分数 softmax、形状相同但内容错位、稳定并列排序和非法批次，共 12 项通过 | [测试记录](evidence/tests.txt) |
| 增加候选文本 | 10、30、50、100 条候选时，图找文均命中 10/10。正配对平均领先幅度由 0.1673 降至 0.1266 | [实验汇总](evidence/retrieval.txt) |
| 只保留标题 | 文找图命中 6/10，图找文命中 8/10。只保留图注时两个方向均为 10/10 | [逐项分数与名次](evidence/retrieval.json) |

课程判据是词元逐一相同，图像与文本向量满足 abs(x-ref) ≤ 5e-5 + 5e-4 × abs(ref)。误差末位可随平台和数学库变化。10 个预选成功案例用于检验实现，附加实验仍复用相同的 10 张图片，不能推断全库或新样本准确率。

另运行 python tools/queries.py 可复现报告的自由文本与本地照片查询，结果写入 runs/queries.json。与[本次前三名记录](evidence/queries.json)对应，例如输入 a panda resting on a wooden platform 返回第 08 张图，分数约 0.7784。输入 an astronaut walking on the moon 也会返回图片，但库中没有相符照片。当前系统固定返回最近候选，不会拒绝无关请求。

源码框架、权重、新闻图文与独立参考来自畅课 Python_Final_Project.zip。各新闻的来源及原链接可由 article_id 在课程 data.csv 中定位。
