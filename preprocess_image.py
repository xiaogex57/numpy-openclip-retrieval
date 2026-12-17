import numpy as np
from PIL import Image


class PreprocessImage:
    def __call__(self, path):
        """课程提供。用双三次插值把短边缩放到 224 像素，保持宽高比，再从中心裁出 224×224 的 RGB 图像。"""
        with Image.open(path) as image:
            width, height = image.size
            if width <= height:
                size = (224, int(224 * height / width))
            else:
                size = (int(224 * width / height), 224)
            image = image.resize(size, Image.Resampling.BICUBIC)
            left = round((size[0] - 224) / 2)
            top = round((size[1] - 224) / 2)
            image = image.crop((left, top, left + 224, top + 224)).convert('RGB')
            return self.to_tensor(image)

    def to_tensor(self, image):
        """课程提供。将裁剪后的 PIL 图像转换为 OpenCLIP 所需的输入数组。
        输入为 224×224 的 RGB 图像，输出为形状 [1,3,224,224] 的 float32 数组。
        第 1 步　读取像素，得到 [224,224,3] 的浮点数组，像素值除以 255 后落在 0 到 1 之间。
        第 2 步　按 (2,0,1) 调换轴顺序，将通道放在高、宽之前，得到 [3,224,224]。
        第 3 步　分别为红、绿、蓝三个通道准备训练时使用的均值和标准差。
        两个数组都转成 float32，并整理为 [3,1,1]，供同一通道的所有像素共用。
        第 4 步　利用广播，逐通道计算（像素值 − 均值）÷ 标准差。
        第 5 步　在最前面增加批次维度，表示本次输入只有一张图。
        缩放、裁剪和标准化参数都要与模型训练时的设置保持一致。
        """
        pixels = np.array(image, dtype='float32').transpose(2, 0, 1) / np.float32(255)
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
        return ((pixels - mean) / std)[None]
