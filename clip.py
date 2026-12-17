import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """课程提供。加载已微调的 OpenCLIP 权重和原始 BPE 分词规则，初始化图像与文本两条编码路径。"""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08 计算 N 张图片与 M 段文字的余弦相似度。结果有 N 行、M 列，每行对应一张图，每列对应一段文字。"""
        # 第 1 步（课程提供）　文本矩阵从 [M,512] 转置为 [512,M]，使图像和文本的 512 维特征对齐。
        transposed = texts.T

        # [TODO-08] 第 2 步　@ 做矩阵乘法，逐对计算图文向量的点积。两边都已归一化，所以点积就是余弦相似度。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09 对一批按顺序配对的图文，分别计算图找文和文找图的交叉熵，取两个方向的平均值。"""
        # [TODO-09] 第 1 步　损失要求至少一对图文，且图文数相等。第 i 张图对应第 i 段文字，正确项在分数矩阵的对角线上。
        if len(images) == 0 or len(images) != len(texts):
            raise ValueError('Expected a nonempty batch of paired images and texts')
        scores = self.similarity(images, texts)

        # 第 2 步（课程提供）　对模型学到的对数缩放参数取指数，得到正的缩放系数。
        scale = np.exp(self.weights['logit_scale'])

        # [TODO-09] 第 3 步　同乘一个正数不会改变候选排名，但会改变 softmax 概率的集中程度，从而影响损失。
        logits = scores * scale

        # 第 4 步（循环由课程提供）　按行算图找文，把矩阵转置后再按行算文找图。
        # 两个方向的正确项都在第 i 行第 i 列，因此可以共用同一套计算。
        losses = []
        for direction in (logits, logits.T):
            # 第 5 步（课程提供）　每行减去自己的最大值，避免取指数时溢出，同时保持归一化后的概率不变。
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # [TODO-09] 第 6 步　每行对应一次查询。沿列求指数之和，得到该查询的 softmax 分母。
            totals = np.exp(shifted).sum(axis=1)

            # [TODO-09] 第 7 步　取正确配对概率的负对数。正确项的概率越高，这一行的损失就越小。
            # 利用对数公式，直接用分母的对数减去对角线分数，避免先求很小的概率再取对数。
            row_losses = []
            for i, total in enumerate(totals):
                row_losses.append(math.log(float(total)) - float(shifted[i, i]))

            # [TODO-09] 第 8 步　对当前方向所有查询的损失取平均，保存这个方向的结果。
            losses.append(sum(row_losses) / len(row_losses))

        # [TODO-09] 第 9 步　两个方向各占一半。返回的损失衡量整批配对情况，单次检索仍按相似度排序。
        return (losses[0] + losses[1]) / 2.0

    def rank(self, scores):
        """课程提供。对候选项的下标做稳定排序，保留分数与原始图文记录的对应关系。"""
        # 第 1 步　生成所有候选项的下标，后面只调整下标顺序。
        order = list(range(len(scores)))

        # 第 2 步　对分数取负再升序排，原始分数最高的排在最前面。同分时保持原顺序。
        order.sort(key=lambda index: -float(scores[index]))

        # 第 3 步　返回整数下标数组。取前 K 个下标即可找到排名最高的 K 条记录。
        return np.array(order, dtype='int64')
