# Ultralytics YOLO 🚀, AGPL-3.0 license

import collections
from copy import deepcopy

from .augment import LetterBox

class MixAndRectDataset:

    def __init__(self, dataset):

        self.dataset = dataset
        self.imgsz = dataset.imgsz

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        labels = deepcopy(self.dataset[index])
        for transform in self.dataset.transforms.tolist():

            if hasattr(transform, 'get_indexes'):
                indexes = transform.get_indexes(self.dataset)
                if not isinstance(indexes, collections.abc.Sequence):
                    indexes = [indexes]
                labels['mix_labels'] = [deepcopy(self.dataset[index]) for index in indexes]
            if self.dataset.rect and isinstance(transform, LetterBox):
                transform.new_shape = self.dataset.batch_shapes[self.dataset.batch[index]]
            labels = transform(labels)
            if 'mix_labels' in labels:
                labels.pop('mix_labels')
        return labels
