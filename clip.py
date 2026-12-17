import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder

# 检索用 similarity 计算分数，再用 rank 排序。contrastive_loss 在配对检查时使用。
class CLIP:
    def __init__(self, path=None):
        """课程提供。加载已微调的 OpenCLIP 权重和原始 BPE 分词规则，初始化图像与文本两条编码路径。"""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:  # 仅加载训练好的权重，检索过程不更新参数。
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)  # 把图片转换成 512 维向量。
        self.text_encoder = TextEncoder(self.weights)  # 把文字映射到同一语义空间。

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))  # 先缩放和裁剪，再切块编码。

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))  # 先分词并补齐到 77 个位置，再编码整句。

    def similarity(self, images, texts):
        """TODO-08 计算 N 张图片与 M 段文字的余弦相似度。结果有 N 行、M 列，每行对应一张图，每列对应一段文字。"""
        # 第 1 步（课程提供）　文本矩阵从 [M,512] 转置为 [512,M]，使图像和文本的 512 维特征对齐。
        transposed = texts.T  # 例如 10 段文字从 [10,512] 变为 [512,10]。
        # 10 张图与 10 段文字相乘得到 [10,10]。若略过转置，两个内侧维度 512 和 10 对不上。
        # [TODO-08] 第 2 步　@ 做矩阵乘法，逐对计算图文向量的点积。两边都已归一化，所以点积就是余弦相似度。
        return images @ transposed  # 固定一行找文字，固定一列找图片。分数越大越匹配。

    def contrastive_loss(self, images, texts):
        """TODO-09 对一批按顺序配对的图文，分别计算图找文和文找图的交叉熵，取两个方向的平均值。"""
        # [TODO-09] 第 1 步　检查图文数量是否相等且非空。配对顺序由输入保证，第 i 张图应对应第 i 段文字。
        if len(images) == 0 or len(images) != len(texts):  # 只查相似度时，两边数量可以不同。
            raise ValueError('Expected a nonempty batch of paired images and texts')
        scores = self.similarity(images, texts)  # 若有 B 对图文，得到 [B,B]，其中 B 个对角线项是目标。

        # 第 2 步（课程提供）　对模型学到的对数缩放参数取指数，得到正的缩放系数。
        scale = np.exp(self.weights['logit_scale'])  # 这组权重对应的缩放系数约为 100。

        # [TODO-09] 第 3 步　同乘一个正数不会改变候选排名，但会改变 softmax 概率的集中程度，从而影响损失。
        logits = scores * scale  # 例如 0.81 和 0.80 的差距由 0.01 放大到约 1。

        # 第 4 步（循环由课程提供）　按行算图找文，把矩阵转置后再按行算文找图。
        # 两个方向的正确项都在第 i 行第 i 列，因此可以共用同一套计算。
        losses = []
        for direction in (logits, logits.T):  # 同一批数据，交换查询和候选的角色。
            # 第 5 步（课程提供）　每行减去自己的最大值，避免取指数时溢出，同时保持归一化后的概率不变。
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max  # 例如 [9,7] 变为 [0,-2]，两项之差仍是 2。

            # [TODO-09] 第 6 步　每行对应一次查询。沿列求指数之和，得到该查询的 softmax 分母。
            totals = np.exp(shifted).sum(axis=1)  # 换成 axis=0 仍有 B 个结果，却用错了分母。

            # [TODO-09] 第 7 步　取正确配对概率的负对数。正确项的概率越高，这一行的损失就越小。
            # 利用对数公式，log(分母) − 正确项分数等于 −log(正确项概率)，避免先算极小的概率再取对数。
            row_losses = []  # 收集每个查询的损失，随后在当前方向取平均。
            for i, total in enumerate(totals):  # i 是查询编号，total 是该行所有候选的指数之和。
                row_losses.append(math.log(float(total)) - float(shifted[i, i]))  # [i,i] 取正确项，不取最高分。
                # 例如正确项的概率从 0.9 降到 0.1，损失就从约 0.105 升到 2.303。
            # [TODO-09] 第 8 步　对当前方向所有查询的损失取平均，保存这个方向的结果。
            losses.append(sum(row_losses) / len(row_losses))  # 取平均让每条查询的权重为 1/B。

        # [TODO-09] 第 9 步　两个方向各占一半。返回的损失衡量整批配对情况，单次检索仍按相似度排序。
        return (losses[0] + losses[1]) / 2.0  # 若两个方向的损失分别为 0.1、0.3，最终返回 0.2。

    def rank(self, scores):
        """课程提供。对候选项的下标做稳定排序，保留分数与原始图文记录的对应关系。"""
        # 第 1 步　生成所有候选项的下标，后面只调整下标顺序。
        order = list(range(len(scores)))  # 若分数是 [0.2, 0.9, 0.7]，原始下标是 [0, 1, 2]。

        # 第 2 步　对分数取负再升序排，原始分数最高的排在最前面。同分时保持原顺序。
        order.sort(key=lambda index: -float(scores[index]))  # 排完得到 [1, 2, 0]。

        # 第 3 步　返回整数下标数组。取前 K 个下标即可找到排名最高的 K 条记录。
        return np.array(order, dtype='int64')  # 第一个下标指向得分最高的候选，调用方再取对应记录。
