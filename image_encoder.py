import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """课程提供。LayerNorm 对每个位置的 D 个特征分别做归一化，输入和输出都是 [B,L,D]。"""
        # 第 1 步　沿最后一维求均值。保留该维度得到 [B,L,1]，方便每个位置减去自己的均值。
        mean = x.mean(axis=-1, keepdims=True)

        # 第 2 步　各特征减去均值，得到中心化后的特征 [B,L,D]。
        centered = x - mean

        # 第 3 步　对偏差的平方取平均，得到每个位置的方差 [B,L,1]。
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # 第 4 步　用方差加 1e-5 后的平方根作分母，避免所有特征相同时除以零。
        normalized = centered / np.sqrt(variance + 1e-5)

        # 第 5 步　按模型学到的权重和偏置缩放、平移。参数在批次和序列位置上共享。
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # Q、K、V 的权重按行拼在一起，形状为 [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # 三组偏置共用一个长度为 3D 的向量
        self.out_weight = weights[prefix + '.out_proj.weight'] # 合并各头后的输出投影，形状为 [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 每个头有 64 维。图像为 768 ÷ 12，文本为 512 ÷ 8

    def split_heads(self, x):
        """TODO-02 将每个位置的 D 维特征分给 H 个注意力头。B 是批量大小，L 是序列长度。"""
        # [TODO-02] 第 1 步　拆开特征维，得到 [B,L,H,64]。每个头处理连续的 64 个特征。
        split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)

        # [TODO-02] 第 2 步　换成 [B,H,L,64]，让每个头独立比较 L 个位置。省略换轴会把头当成位置。
        return split.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03 多头自注意力。每个位置先给所有可见位置打分，再按权重汇总内容。输入输出均为 [B,L,D]。"""
        # [TODO-03] 第 1 步　一次矩阵乘法加偏置，同时得到查询 Q、键 K 和值 V，形状为 [B,L,3D]。
        # 线性层按 [输出维,输入维] 保存权重。转置成 [D,3D]，才能和输入的最后一维 D 对齐。
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # [TODO-03] 第 2 步　沿最后一维每 D 个特征切一段。Q 和 K 决定关注谁，V 提供要汇总的内容。
        q = qkv[:, :, :self.width]
        k = qkv[:, :, self.width:2*self.width]
        v = qkv[:, :, 2*self.width:]

        # 第 3 步（课程提供）　把 Q、K、V 分别拆成多头，每个数组都是 [B,H,L,64]。
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # [TODO-03] 第 4 步　只交换 K 的最后两轴，得到 [B,H,64,L]。直接用 .T 还会颠倒批次和头的顺序。
        keys = k.transpose(0, 1, 3, 2)

        # [TODO-03] 第 5 步　Q 与各个键做点积，得到 [B,H,L,L]。除以 √64，避免分数过大使权重过于集中。
        scores = (q @ keys) / math.sqrt(self.head_dim)

        # 第 6 步（课程提供）　该模型没有单独屏蔽文本填充位置的掩码。
        # 正常输入中填充符在 EOT 之后，下面的因果掩码会阻止 EOT 读取它们。

        # 第 7 步（课程提供）　文本启用因果掩码。序列从 0 开始计数，第 i 个位置只能看到 0 到 i。
        # 把后面位置的分数设为极小值，经过 softmax 后，它们的权重接近零。
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # [TODO-03] 第 8 步　每行减去自身最大值，取指数后最大值为 1。这能避免指数溢出，且不改变 softmax 的比例。
        shifted = scores - scores.max(axis=-1, keepdims=True)

        # [TODO-03] 第 9 步　将平移后的分数取指数，分数越高，对应的权重越大。
        exp_scores = np.exp(shifted)

        # [TODO-03] 第 10 步　沿最后一轴求和并保留维度，让每行除以自己的总和。归一化后每行权重之和为 1。
        probabilities = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

        # [TODO-03] 第 11 步　用权重对 V 加权求和，得到每个位置从上下文提取的 64 维特征，形状为 [B,H,L,64]。
        context = probabilities @ v

        # [TODO-03] 第 12 步　换回 [B,L,H,64]，把同一位置的各个头排在一起，避免合并时混入其他位置的特征。
        context = context.transpose(0, 2, 1, 3)

        # [TODO-03] 第 13 步　将 H 个头的特征拼回 D 维，恢复输入形状 [B,L,D]。
        merged = context.reshape(x.shape)

        # [TODO-03] 第 14 步　用输出投影混合各头的信息。权重虽是方阵，漏掉转置仍会改变计算结果。
        return merged @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """课程提供。用标准库的误差函数 erf 逐元素计算精确形式的 GELU 激活函数。"""
        # 第 1 步　先将数组展平，便于 Python 循环逐个处理标量。
        values = x.reshape(-1)
        activated = []

        # 第 2 步　逐个计算 erf(x/√2)，其中 math.erf 来自 Python 标准库。
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # 第 3 步　把计算结果转回 float32，并恢复输入数组的形状。
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # 第 4 步　按模型使用的公式计算 GELU(x) = 0.5 × x × (1 + erf(x/√2))。
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # 将每个位置的特征从 D 维扩展到 4D 维
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # 将 4D 维特征映射回 D 维
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04 连接注意力层与前馈网络。两个子层都先归一化，再将更新加回输入，形状保持 [B,L,D]。"""
        # [TODO-04] 第 1 步　先对每个位置做层归一化，把原始 x 留给后面的残差连接。
        normalized = self.norm1(x)

        # [TODO-04] 第 2 步　按调用方的设置计算注意力。图像可看全部位置，文本只能看自己和前文。
        update = self.attention(normalized, causal=causal)

        # [TODO-04] 第 3 步　第一次残差连接，保留原输入并加入注意力更新。只写 x = update 会丢掉原输入这条路径。
        x = x + update

        # [TODO-04] 第 4 步　对更新后的 x 再做一次层归一化，让前馈网络读到注意力更新后的特征。
        normalized = self.norm2(x)

        # [TODO-04] 第 5 步　第一层把每个位置的特征从 D 维扩展到 4D 维，图像为 3072 维，文本为 2048 维。
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        # [TODO-04] 第 6 步　用 GELU 引入非线性。去掉它，两层带偏置的线性变换就能合并为一次仿射变换。
        hidden = self.gelu(hidden)

        # [TODO-04] 第 7 步　第二层把 4D 维映射回 D 维，才能与原来的 x 逐元素相加。
        update = hidden @ self.fc2_weight.T + self.fc2_bias

        # [TODO-04] 第 8 步　第二次残差连接，将前馈网络的更新加回 x，输出交给下一层。
        return x + update

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # 每块的 3072 个数投影到 768 维
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # 1 个 CLS 和 49 个图块各有一个位置向量
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # 将图像特征从 768 维映射到共享的 512 维空间

    def patchify(self, images):
        """TODO-01 将一批 RGB 图片 [B,3,224,224] 切成 49 个 32×32 的图块，输出 [B,49,3072]。"""
        # [TODO-01] 第 1 步　224 = 7 × 32。把高和宽各拆成两轴，依次表示批次、通道、块行、块内行、块列、块内列。
        grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)

        # [TODO-01] 第 2 步　把块行和块列（轴 2、4）放到一起，得到 [B,7,7,3,32,32]。直接展平会读到相邻图块。
        patches = grid.transpose(0, 2, 4, 1, 3, 5)

        # [TODO-01] 第 3 步　按从左到右、从上到下的顺序展开 7×7 个图块。每块有 3×32×32 = 3072 个数。
        return patches.reshape(images.shape[0], 49, 3072)

    def embed(self, images):
        """TODO-05 把图块转换成模型的输入序列。49 个图块加一个 CLS，共 50 个位置，每个位置 768 维。"""
        # 第 1 步（课程提供）　调用切图函数，每张图得到 49 个图块，形状为 [B,49,3072]。
        patches = self.patchify(images)

        # [TODO-05] 第 2 步　所有图块共用同一组权重，将每块的 3072 个像素分量映射成 768 个特征。
        # 原卷积层没有偏置。权重展平后是 [768,3072]，转置后才能与图块的最后一维相乘。
        projected = patches @ self.patch_weight.T

        # 第 3 步（课程提供）　给每张图片复制一个初始 CLS 标记，形状由 [1,1,768] 变为 [B,1,768]。
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # [TODO-05] 第 4 步　沿序列轴拼接，把 CLS 放在第 0 个位置。图像编码器最后会从这个位置读取整图特征。
        tokens = np.concatenate((cls, projected), axis=1)

        # [TODO-05] 第 5 步　给各位置加上训练好的位置向量，让模型能区分图块在原图中的位置。
        return tokens + self.position

    def __call__(self, images):
        """TODO-06 用 12 层 Transformer 汇总图像信息，每张图片输出一个归一化的 512 维向量。"""
        # 第 1 步（课程提供）　构造带位置编码的图像序列 [B,50,768]，开头是 CLS。
        x = self.embed(images)

        # [TODO-06] 第 2 步　进入第一层之前，按位置对 768 维特征做层归一化。
        x = self.pre_norm(x)

        # [TODO-06] 第 3 步　依次通过 12 层。关闭因果掩码，让开头的 CLS 可以读取后面所有图块。
        for block in self.blocks:
            x = block(x, causal=False)

        # [TODO-06] 第 4 步　两个冒号保留所有图片和全部特征，0 取每张图的 CLS。换成 1 就取到了第一个图块。
        cls = x[:, 0, :]

        # [TODO-06] 第 5 步　对整图特征做层归一化，再投影到与文本共享的 512 维空间。
        # 最终投影权重已按 [输入维,输出维] 保存，形状为 [768,512]，这里无需转置。
        output = self.post_norm(cls) @ self.projection

        # [TODO-06] 第 6 步　沿最后一轴求平方和再开根号。保留维度得到 [B,1]，每张图片有自己的向量长度。
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))

        # [TODO-06] 第 7 步　分母最小取 1e-12，避免零向量导致除零。
        lengths[lengths < 1e-12] = 1e-12

        # [TODO-06] 第 8 步　每行除以自己的长度。归一化后，和单位文本向量的点积就是余弦相似度。
        return output / lengths

