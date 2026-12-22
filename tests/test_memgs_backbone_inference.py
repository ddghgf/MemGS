import ast
import copy
from pathlib import Path
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'src/model/encoder/memgs_encoder.py'

def encoder_class():
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'MemGSEncoder')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == '_forward_backbone')
    scope = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(SOURCE), 'exec'), scope)

    class Encoder(nn.Module):
        _forward_backbone = scope['_forward_backbone']

        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Conv2d(2, 2, 1), nn.BatchNorm2d(2), nn.Dropout(.5))

    return Encoder

class BackboneInferenceTests(unittest.TestCase):
    def setUp(self):
        self.encoder = encoder_class()()
        self.images = torch.arange(64, dtype=torch.float32).reshape(2, 2, 4, 4) / 10

    def test_eval_overrides_stale_train_without_buffers_or_rng_changes(self):
        model = self.encoder.eval()
        buffers = {k: v.clone() for k, v in model.backbone.named_buffers()}
        weights = {k: v.clone() for k, v in model.named_parameters()}
        flags = [v.requires_grad for v in model.parameters()]
        rng = torch.get_rng_state().clone()
        outputs = []
        for _ in range(3):
            model.backbone.train()
            outputs.append(model._forward_backbone(self.images))
        for out in outputs[1:]:
            torch.testing.assert_close(out, outputs[0], rtol=0, atol=0)
        for k, v in model.backbone.named_buffers():
            torch.testing.assert_close(v, buffers[k], rtol=0, atol=0)
        for k, v in model.named_parameters():
            torch.testing.assert_close(v, weights[k], rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(flags, [v.requires_grad for v in model.parameters()])
        self.assertFalse(any(m.training for m in model.backbone.modules()))

    def test_testing_flag_handles_parent_train_mode_and_training_can_resume(self):
        model = self.encoder.train()
        model._forward_backbone(self.images, is_testing=True)
        self.assertTrue(model.training)
        self.assertFalse(model.backbone.training)
        self.assertEqual(int(model.backbone[1].num_batches_tracked), 0)
        model._forward_backbone(self.images).square().mean().backward()
        self.assertTrue(model.backbone.training)
        self.assertEqual(int(model.backbone[1].num_batches_tracked), 1)
        self.assertIsNotNone(model.backbone[0].weight.grad)
        self.assertTrue(torch.isfinite(model.backbone[0].weight.grad).all())
        self.assertGreater(float(model.backbone[0].weight.grad.abs().sum()), 0)

    def test_matches_validated_forward_guard_across_scenes(self):
        model = self.encoder.eval()
        reference = copy.deepcopy(model)

        def guard(module, args):
            module.eval()

        reference.backbone.register_forward_pre_hook(guard)
        for scene in range(2):
            model.eval()
            reference.eval()
            for image in [self.images, self.images[:1] + scene, self.images[:1] * 2]:

                reference.backbone.train()
                rng = torch.get_rng_state().clone()
                expected = reference.backbone(image)
                actual = model._forward_backbone(image, is_testing=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in reference.backbone.state_dict().items():
            torch.testing.assert_close(model.backbone.state_dict()[key], value, rtol=0, atol=0)

    def test_warmup_and_online_use_mode_control(self):
        tree = ast.parse(SOURCE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'MemGSEncoder')
        for name in ['warmup_construct', 'forward']:
            method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [n for n in ast.walk(method) if isinstance(n, ast.Call)]
            routed = [n for n in calls if ast.unparse(n.func) == 'self._forward_backbone']
            self.assertEqual(len(routed), 1, name)
            self.assertTrue(any(k.arg == 'is_testing' and ast.unparse(k.value) == 'is_testing'
                                for k in routed[0].keywords), name)
            self.assertFalse(any(ast.unparse(n.func) in ['self.backbone', 'self.backbone.train']
                                 for n in calls), name)

if __name__ == '__main__':
    unittest.main(verbosity=2)
