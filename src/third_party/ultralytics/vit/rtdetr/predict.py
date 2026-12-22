# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch

from ultralytics.yolo.data.augment import LetterBox
from ultralytics.yolo.engine.predictor import BasePredictor
from ultralytics.yolo.engine.results import Results
from ultralytics.yolo.utils import ops

class RTDETRPredictor(BasePredictor):

    def postprocess(self, preds, img, orig_imgs):

        bboxes, scores = preds[:2]
        bboxes, scores = bboxes.squeeze_(0), scores.squeeze_(0)
        results = []
        for i, bbox in enumerate(bboxes):
            bbox = ops.xywh2xyxy(bbox)
            score, cls = scores[i].max(-1, keepdim=True)
            idx = score.squeeze(-1) > self.args.conf
            if self.args.classes is not None:
                idx = (cls == torch.tensor(self.args.classes, device=cls.device)).any(1) & idx
            pred = torch.cat([bbox, score, cls], dim=-1)[idx]
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            oh, ow = orig_img.shape[:2]
            if not isinstance(orig_imgs, torch.Tensor):
                pred[..., [0, 2]] *= ow
                pred[..., [1, 3]] *= oh
            path = self.batch[0]
            img_path = path[i] if isinstance(path, list) else path
            results.append(Results(orig_img=orig_img, path=img_path, names=self.model.names, boxes=pred))
        return results

    def pre_transform(self, im):

        return [LetterBox(self.imgsz, auto=False, scaleFill=True)(image=x) for x in im]
