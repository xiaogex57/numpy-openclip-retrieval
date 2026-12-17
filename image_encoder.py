import math
import numpy as np

# 图像路径按 patchify → embed → 12 层 Transformer → 取 CLS → 投影 → 归一化运行。
class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """课程提供。LayerNorm 对每个位置的 D 个特征分别做归一化，输入和输出都是 [B,L,D]。"""
        # 第 1 步　沿最后一维求均值。保留该维度得到 [B,L,1]，方便每个位置减去自己的均值。
        mean = x.mean(axis=-1, keepdims=True)  # axis=-1 指最后一轴，逐个位置处理，样本之间互不影响。

        # 第 2 步　各特征减去均值，得到中心化后的特征 [B,L,D]。
        centered = x - mean

        # 第 3 步　对偏差的平方取平均，得到每个位置的方差 [B,L,1]。
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # 第 4 步　用方差加 1e-5 后的平方根作分母，避免所有特征相同时除以零。
        normalized = centered / np.sqrt(variance + 1e-5)  # 这里调整特征分布，最后的 L2 归一化才调整向量长度。

        # 第 5 步　按模型学到的权重和偏置缩放、平移。参数在批次和序列位置上共享。
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # Q、K、V 的权重按行拼在一起，形状为 [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # 三组偏置共用一个长度为 3D 的向量
        self.out_weight = weights[prefix + '.out_proj.weight'] # 合并各头后的输出投影，形状为 [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads  # 图像用 12 个头，文本用 8 个头，两者各有自己的权重。
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 每个头有 64 维。图像为 768 ÷ 12，文本为 512 ÷ 8

    def split_heads(self, x):
        """TODO-02 将每个位置的 D 维特征分给 H 个注意力头。B 是批量大小，L 是序列长度。"""
        # [TODO-02] 第 1 步　拆开特征维，得到 [B,L,H,64]。每个头处理连续的 64 个特征。
        split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)  # 图像示例为 [B,50,12,64]。

        # [TODO-02] 第 2 步　把位置轴和头轴交换，得到 [B,H,L,64]。不交换就会计算头与头之间的分数。
        return split.transpose(0, 2, 1, 3)  # 每个头保留全部 L 个位置，各自使用 64 维特征。

    def __call__(self, x, causal=False):
        """TODO-03 多头自注意力。每个位置先给所有可见位置打分，再按权重汇总内容。输入输出均为 [B,L,D]。"""
        # [TODO-03] 第 1 步　一次矩阵乘法加偏置，同时得到查询 Q、键 K 和值 V，形状为 [B,L,3D]。
        # 线性层按 [输出维,输入维] 保存权重。转置成 [D,3D]，才能和输入的最后一维 D 对齐。
        qkv = x @ self.qkv_weight.T + self.qkv_bias  # 图像每个位置得到 3 × 768 = 2304 个数。

        # [TODO-03] 第 2 步　沿最后一维每 D 个特征切一段。Q 和 K 决定关注谁，V 提供要汇总的内容。
        q = qkv[:, :, :self.width]  # 查询 Q 表示这个位置要找什么。切片取前 D 维。
        k = qkv[:, :, self.width:2*self.width]  # 键 K 供别的位置匹配。取中间 D 维，不含右端点。
        v = qkv[:, :, 2*self.width:]  # 值 V 是实际传递的内容。取最后 D 维。

        # 第 3 步（课程提供）　把 Q、K、V 分别拆成多头，每个数组都是 [B,H,L,64]。
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # [TODO-03] 第 4 步　只交换 K 的最后两轴，得到 [B,H,64,L]。直接用 .T 还会颠倒批次和头的顺序。
        keys = k.transpose(0, 1, 3, 2)  # 每个图像头的键矩阵从 [50,64] 变为 [64,50]。

        # [TODO-03] 第 5 步　Q 和 K 做点积得到 [B,H,L,L]。除以每头维度的平方根，避免权重过于集中。
        scores = (q @ keys) / math.sqrt(self.head_dim)  # 每个头宽 64，所以除以 √64 = 8。
        # 图像每个头产生 50×50 个分数。第 i 行第 j 列表示位置 i 对位置 j 的关注分数。
        # 第 6 步（课程提供）　该模型没有单独屏蔽文本填充位置的掩码。
        # 正常输入中填充符在 EOT 之后，下面的因果掩码会阻止 EOT 读取它们。

        # 第 7 步（课程提供）　文本启用因果掩码。序列从 0 开始计数，第 i 个位置只能看到 0 到 i。
        # 把后面位置的分数设为极小值，经过 softmax 后，它们的权重接近零。
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9  # 从下一格开始遮挡，保留自己。

        # [TODO-03] 第 8 步　每行减去自身最大值，取指数后最大值为 1。这能避免指数溢出，且不改变 softmax 的比例。
        shifted = scores - scores.max(axis=-1, keepdims=True)  # 例如 [1000,999] 变为 [0,-1]。

        # [TODO-03] 第 9 步　将平移后的分数取指数，分数越高，对应的权重越大。
        exp_scores = np.exp(shifted)  # 例子中两项变为 1 和约 0.368，比例没有变。

        # [TODO-03] 第 10 步　沿最后一轴求和，每个查询的权重之和为 1。keepdims 保留末轴，便于广播。
        probabilities = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # 例中权重约为 0.731 和 0.269。

        # [TODO-03] 第 11 步　用权重对 V 加权求和，得到每个位置从上下文提取的 64 维特征，形状为 [B,H,L,64]。
        context = probabilities @ v  # 例如两处权重为 0.7、0.3，就取 0.7×V₁ + 0.3×V₂。

        # [TODO-03] 第 12 步　换回 [B,L,H,64]，把同一位置的各个头排在一起，避免合并时混入其他位置的特征。
        context = context.transpose(0, 2, 1, 3)  # 例如图像从 [B,12,50,64] 换回 [B,50,12,64]。

        # [TODO-03] 第 13 步　将 H 个头的特征拼回 D 维，恢复输入形状 [B,L,D]。
        merged = context.reshape(x.shape)  # 图像的 12 × 64 恢复为 768，文本的 8 × 64 恢复为 512。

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
        normalized = self.norm1(x)  # 若覆盖 x，残差分支就会接收到归一化后的值。

        # [TODO-04] 第 2 步　按调用方的设置计算注意力。图像可看全部位置，文本只能看自己和前文。
        update = self.attention(normalized, causal=causal)  # 注意力负责在位置之间交换信息。

        # [TODO-04] 第 3 步　第一次残差连接。输入 x 保留原信息，update 补充从其他位置得到的信息。
        x = x + update  # 删去这一行，刚算出的注意力更新就不会传给下一步。

        # [TODO-04] 第 4 步　对更新后的 x 再做一次层归一化，让前馈网络读到注意力更新后的特征。
        normalized = self.norm2(x)  # 若省略，下面会误用第一次归一化的旧值。

        # [TODO-04] 第 5 步　第一层把每个位置的特征从 D 维扩展到 4D 维，图像为 3072 维，文本为 2048 维。
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias  # 前馈网络分别处理每个位置，不混合位置。

        # [TODO-04] 第 6 步　用 GELU 引入非线性。去掉它，两层带偏置的线性变换就能合并为一次仿射变换。
        hidden = self.gelu(hidden)  # 输入和输出的形状相同，改变的是数值。

        # [TODO-04] 第 7 步　第二层把扩展的特征重新组合，输出 [B,L,D]。
        update = hidden @ self.fc2_weight.T + self.fc2_bias  # 若省略，下一行会把先前的注意力更新再加一次。

        # [TODO-04] 第 8 步　第二次残差连接，将前馈网络的更新加回 x，输出交给下一层。
        return x + update  # 仅返回 x 会跳过前馈网络的贡献，仅返回 update 则丢掉原来的 x。

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # 每块的 3072 个数投影到 768 维
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # 1 个 CLS 和 49 个图块各有一个位置向量
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):  # 12 层依次运行，每层内部再分 12 个头。
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # 将图像特征从 768 维映射到共享的 512 维空间

    def patchify(self, images):
        """TODO-01 将一批 RGB 图片 [B,3,224,224] 切成 49 个 32×32 的图块，输出 [B,49,3072]。"""
        # [TODO-01] 第 1 步　224 = 7 × 32。高和宽都拆成 7 个区间，每段有 32 个像素。
        grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)  # 轴号从 0 开始，0 是批次，1 是颜色通道。
        # 轴 2、4 决定取哪一块，轴 3、5 决定取块内哪一行、哪一列。
        # [TODO-01] 第 2 步　(0,2,4,1,3,5) 对应批次、块行、块列、通道、块内行、块内列，得到 [B,7,7,3,32,32]。
        patches = grid.transpose(0, 2, 4, 1, 3, 5)  # 先选图片和图块，再读通道与块内像素。
        # 以首个通道为例，第 33 个数应取下一行的第 1 列。跳过换轴会读到右边图块的第 1 列。
        # [TODO-01] 第 3 步　按从左到右、从上到下的顺序展开 7×7 个图块。每块有 3×32×32 = 3072 个数。
        return patches.reshape(images.shape[0], 49, 3072)  # 块行 r、块列 c 对应序号 7*r+c，从 0 开始。

    def embed(self, images):
        """TODO-05 把图块转换成模型的输入序列。49 个图块加一个 CLS，共 50 个位置，每个位置 768 维。"""
        # 第 1 步（课程提供）　调用切图函数，每张图得到 49 个图块，形状为 [B,49,3072]。
        patches = self.patchify(images)

        # [TODO-05] 第 2 步　所有图块共用同一组权重，将每块的 3072 个像素分量映射成 768 个特征。
        # 原卷积层没有偏置。权重展平后是 [768,3072]，转置后才能与图块的最后一维相乘。
        projected = patches @ self.patch_weight.T  # 每块单独做 [1,3072] @ [3072,768]。

        # 第 3 步（课程提供）　给每张图片复制一个初始 CLS 标记，形状由 [1,1,768] 变为 [B,1,768]。
        cls = np.tile(self.cls, (images.shape[0], 1, 1))  # 初始化时各图的 CLS 相同，经过注意力后才带有各图的信息。

        # [TODO-05] 第 4 步　沿序列轴拼接，把 CLS 放在第 0 个位置。图像编码器最后会从这个位置读取整图特征。
        tokens = np.concatenate((cls, projected), axis=1)  # 沿位置轴拼接，1 + 49 = 50。

        # [TODO-05] 第 5 步　给各位置加上训练好的位置向量，让模型能区分图块在原图中的位置。
        return tokens + self.position  # 同样的图块放到左上角或右下角，会加上不同的位置向量。

    def __call__(self, images):
        """TODO-06 用 12 层 Transformer 汇总图像信息，每张图片输出一个归一化的 512 维向量。"""
        # 第 1 步（课程提供）　构造带位置编码的图像序列 [B,50,768]，开头是 CLS。
        x = self.embed(images)

        # [TODO-06] 第 2 步　每个位置独立处理自己的 768 个特征，CLS 和 49 个图块互不混合。
        x = self.pre_norm(x)  # 在第一层之前统一输入尺度，保持 [B,50,768]。

        # [TODO-06] 第 3 步　依次通过 12 层。关闭因果掩码，让开头的 CLS 可以读取后面所有图块。
        for block in self.blocks:
            x = block(x, causal=False)  # 若改为 True，首位 CLS 只能看自己，无法读取图块。

        # [TODO-06] 第 4 步　两个冒号保留所有图片和全部特征，0 取每张图的 CLS。换成 1 就取到了第一个图块。
        cls = x[:, 0, :]  # x[0] 会只选第一张图，x[:, 0, :] 则每张图各取一个位置。

        # [TODO-06] 第 5 步　对整图特征做层归一化，再投影到与文本共享的 512 维空间。
        # 最终投影权重已按 [输入维,输出维] 保存，形状为 [768,512]，这里无需转置。
        output = self.post_norm(cls) @ self.projection  # [B,768] @ [768,512] 得到 [B,512]。

        # [TODO-06] 第 6 步　沿最后一轴计算每张图向量的长度。* 将各特征逐个相乘，@ 才表示矩阵乘法。
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))  # [B,1] 可按行广播。

        # [TODO-06] 第 7 步　分母最小取 1e-12，避免零向量导致除零。
        lengths[lengths < 1e-12] = 1e-12  # 若向量全零，相除后仍是零。

        # [TODO-06] 第 8 步　每行除以自己的长度。归一化后，和单位文本向量的点积就是余弦相似度。
        return output / lengths  # 例如 [3,4] 的长度为 5，除完得 [0.6,0.8]，方向不变。

