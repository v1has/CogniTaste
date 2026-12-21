import importlib.util

import numpy as np
from PIL import Image, ImageOps

from taste.aesthetic import Aesthetic
from taste.encode import Onnx, Pixels, unit

from .assets import CACHE

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def pixels(im, aladin=False):
    im = im.convert("RGB")
    if aladin:
        im = im.resize((224, 224), Image.Resampling.BILINEAR)
        a = (np.asarray(im, dtype=np.float32) / 255 - 0.5) / 0.5
    else:
        im = ImageOps.fit(im, (224, 224), method=Image.Resampling.BICUBIC)
        a = (np.asarray(im, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(a.transpose(2, 0, 1))


class TorchEncoder:
    def __init__(self, name):
        import torch

        torch.set_num_threads(4)
        self.name = name
        if name == "aladin":
            spec = importlib.util.spec_from_file_location(
                "aladin_vit", CACHE / "vit_networks.py"
            )
            source = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(source)
            self.model = source.VisionTransformer()
            state = torch.load(
                CACHE / "aladin.pt", map_location="cpu", weights_only=True
            )
            self.model.load_state_dict(
                {k.removeprefix("enc_style."): v for k, v in state.items()}
            )
        else:
            from transformers import CLIPVisionModelWithProjection

            self.model = CLIPVisionModelWithProjection.from_pretrained(
                CACHE / "clip", local_files_only=True
            )
        self.model.eval()

    def images(self, images):
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(
                np.stack([pixels(im, self.name == "aladin") for im in images])
            )
            if self.name == "aladin":
                v = self.model(x, just_style_code=True)[0]
            elif self.name == "clip-final":
                v = self.model(x).image_embeds
            else:
                vision = self.model.vision_model
                x = vision.pre_layrnorm(vision.embeddings(x))
                for layer in vision.encoder.layers[:4]:
                    x = layer(x, attention_mask=None, causal_attention_mask=None)[0]
                tokens = x[:, 1:]
                v = torch.cat([tokens.mean(1), tokens.std(1, unbiased=False)], dim=-1)
            return unit(v.cpu().numpy())


class CSD:
    def __init__(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(CACHE / "csd.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        self.output = next(
            o.name for o in self.session.get_outputs() if "style" in o.name.lower()
        )

    def images(self, images):
        dtype = np.float16 if self.input.type == "tensor(float16)" else np.float32
        return unit(
            np.concatenate(
                [
                    self.session.run(
                        [self.output], {self.input.name: pixels(im)[None].astype(dtype)}
                    )[0]
                    for im in images
                ]
            )
        )


def encoder(name):
    if name == "pixels":
        return Pixels("pixels")
    if name in ("edges", "mixed"):
        return Aesthetic(color=name == "mixed")
    if name == "clip-int8":
        return Onnx(name)
    if name == "csd":
        return CSD()
    return TorchEncoder(name)
