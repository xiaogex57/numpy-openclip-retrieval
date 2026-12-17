import html
import unicodedata
import numpy as np


class PreprocessText:
    def __init__(self, merges):
        """课程提供。根据合并规则构建 OpenCLIP 原始的字节级 BPE 词表，共 49408 个词元。"""
        values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        codes = values.copy()
        extra = 0
        for byte in range(256):
            if byte not in values:
                values.append(byte)
                codes.append(256 + extra)
                extra += 1
        self.byte_encoder = dict(zip(values, map(chr, codes)))
        merges = [tuple(pair) for pair in merges]
        vocab = list(self.byte_encoder.values())
        vocab += [value + '</w>' for value in vocab]
        vocab += [''.join(pair) for pair in merges]
        vocab += ['<start_of_text>', '<end_of_text>']
        self.vocab = dict(zip(vocab, range(len(vocab))))
        self.ranks = dict(zip(merges, range(len(merges))))
        self.cache = {'<start_of_text>': '<start_of_text>', '<end_of_text>': '<end_of_text>'}

    def clean(self, text):
        """课程提供。还原 HTML 转义字符，统一 Unicode 表示、引号、连字、空白和大小写。"""
        text = html.unescape(html.unescape(text))
        c1 = {code: bytes([code]).decode('cp1252', errors='ignore') for code in range(128, 160)}
        text = text.translate(c1)
        quotes = str.maketrans({c: "'" for c in '\u2018\u2019\u201a\u201b'})
        text = text.translate(quotes).translate(str.maketrans({c: '"' for c in '\u201c\u201d\u201e\u201f'}))
        ligatures = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
                     '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}
        text = text.translate(str.maketrans(ligatures))
        text = ''.join(unicodedata.normalize('NFKC', c) if 0xFF00 <= ord(c) <= 0xFFEF else c for c in text)
        text = unicodedata.normalize('NFC', text)
        return ' '.join(text.split()).lower()

    def tokenize(self, text):
        """课程提供。按 Unicode 字符类别拆分连续字母、单个数字、英文缩写和标点。
        逐字符处理特殊标记和英文缩写，无需安装 regex 或 ftfy。
        输入可以包含中文、表情符号等 Unicode 字符。
        """
        parts, index = [], 0
        while index < len(text):
            if text[index].isspace():
                index += 1
                continue
            special = next((s for s in ('<start_of_text>', '<end_of_text>', "'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
                            if text.startswith(s, index)), None)
            if special:
                parts.append(special)
                index += len(special)
                continue
            start = index
            category = unicodedata.category(text[index])[0]
            index += 1
            if category == 'L':
                while index < len(text) and unicodedata.category(text[index])[0] == 'L':
                    index += 1
            elif category != 'N':
                while index < len(text) and not text[index].isspace() and unicodedata.category(text[index])[0] not in ('L', 'N'):
                    index += 1
            parts.append(text[start:index])
        return parts

    def bpe(self, token):
        """课程提供。反复合并优先级最高的相邻符号对，BPE 排名数值越小，优先级越高。"""
        if token in self.cache:
            return self.cache[token].split()
        word = tuple(token[:-1]) + (token[-1] + '</w>',)
        while len(word) > 1:
            pairs = set(zip(word, word[1:]))
            pair = min(pairs, key=lambda value: self.ranks.get(value, float('inf')))
            if pair not in self.ranks:
                break
            result, index = [], 0
            while index < len(word):
                if index + 1 < len(word) and (word[index], word[index + 1]) == pair:
                    result.append(word[index] + word[index + 1])
                    index += 2
                else:
                    result.append(word[index])
                    index += 1
            word = tuple(result)
        self.cache[token] = ' '.join(word)
        return list(word)

    def token_ids(self, text):
        """课程提供。将 UTF-8 字节映射为可逆的 Unicode 符号，做 BPE 分词，再查词表得到编号。"""
        ids = []
        for token in self.tokenize(self.clean(text)):
            encoded = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            ids.extend(self.vocab[piece] for piece in self.bpe(encoded))
        return ids

    def __call__(self, article):
        """课程提供。接受单段文字、字符串列表或含图注和标题的字典。字典按图注在前、标题在后的顺序拼接。"""
        if isinstance(article, dict):
            article = ' '.join(str(article.get(key, '')) for key in ('caption', 'headline'))
        return self.encode([article] if isinstance(article, str) else article)

    def encode(self, texts):
        """课程提供。使用与模型权重配套的 OpenCLIP BPE 词表，把一批文本转换为编号序列。
        输入是 B 个 Unicode 字符串，输出是形状 [B,77] 的 int64 数组。
        第 1 步　每条文本预留 77 个位置，初值为 0，未写入的位置保留为填充符。
        第 2 步　逐条调用 self.token_ids(text)，取得 BPE 词元编号。
        第 3 步　在开头加起始标记 SOT（49406），在结尾加结束标记 EOT（49407）。
        第 4 步　超过 77 个位置时截断，并把最后一个保留的位置设成 EOT。
        第 5 步　将序列写入当前行，剩余位置继续保留 0。
        文本编码器使用因果掩码，EOT 看不到后面的填充位置，无需另传填充掩码。
        编码器会查找首个 EOT，不能把第 77 个位置一律当作句末。
        按空格拆词或自行更换特殊标记的编号，都会破坏与原词表的对应关系。
        """
        tokens = np.array([[0] * 77 for text in texts], dtype='int64')
        for index, text in enumerate(texts):
            ids = [49406] + self.token_ids(text) + [49407]
            ids = ids[:77]
            ids[-1] = 49407
            tokens[index, :len(ids)] = ids
        return tokens
