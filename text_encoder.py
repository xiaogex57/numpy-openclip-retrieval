import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # 词表中 49408 个编号各对应一个 512 维向量
        self.position = weights['positional_embedding']    # 序列有 77 个位置，每个位置有 512 个特征
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # 输入输出均为 512 维，投影会改变特征的方向

    def embed(self, tokens):
        """课程提供。按词元编号查表取得词向量，再加上对应位置的向量。"""
        # 第 1 步　对每个编号查表，得到 [B,77,512]。B 是文本条数，77 是统一后的序列长度。
        words = self.embedding[tokens]

        # 第 2 步　利用广播给每条文本加上同一套位置编码，让模型区分词序。
        return words + self.position

    def __call__(self, tokens):
        """TODO-07 每条文本取第一个结束标记 EOT 的特征，投影并归一化，输出 [B,512]。"""
        # 第 1 步（课程提供）　用词元编号和位置编码构造输入序列 [B,77,512]。
        x = self.embed(tokens)

        # [TODO-07] 第 2 步　依次运行 12 层 Transformer。启用因果掩码后，每个位置只能读取自己和前文。
        # EOT 能汇总前面的文字。模型没有单独的填充掩码，关闭因果掩码会让 EOT 也看到后面的填充位置。
        for block in self.blocks:
            x = block(x, causal=True)

        # 第 3 步（课程提供）　对每个位置分别做层归一化，形状仍为 [B,77,512]。
        x = self.post_norm(x)

        # [TODO-07] 第 4 步　49407 是 EOT 的编号。每条文本长度不同，固定取末尾容易选中填充位置。
        # 找到首个 EOT 就跳出内层循环。没有遇到 break 时，循环末尾的 else 会报告缺少结束标记。
        positions = []
        for row in tokens:
            for index, token in enumerate(row):
                if token == 49407:
                    positions.append(index)
                    break
            else:
                raise ValueError("Missing EOT (49407) in token sequence")

        # [TODO-07] 第 5 步　b 是样本编号，index 是该句的 EOT 位置。每句取一个向量，再按批次叠成 [B,512]。
        pooled = np.stack([x[b, index] for b, index in enumerate(positions)])

        # [TODO-07] 第 6 步　用训练好的投影把文本特征映射到图文共享空间。维度相同并不保证特征已经对齐。
        # 权重已按 [输入维,输出维] 保存。因为它是方阵，错误转置也能运行，但计算结果会改变。
        output = pooled @ self.projection

        # 第 7 步（课程提供）　对每条文本的 512 个特征求平方和，再开根号，得到长度 [B,1]。
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # 第 8 步（课程提供）　将小于 1e-12 的长度替换为该下限，避免除零。
        lengths[lengths < 1e-12] = 1e-12

        # 第 9 步（课程提供）　利用广播让每个文本向量除以自己的长度，得到归一化的文本特征。
        return output / lengths
