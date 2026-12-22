import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dacite import Config, from_dict
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/dataset/view_sampler/view_sampler_evaluation.py"


class SamplerBase:
    def __class_getitem__(cls, item):
        return cls

    def __init__(self, cfg, *args):
        self.cfg = cfg


def sampler_class():
    source = ast.parse(SOURCE.read_text())
    entry_source = ast.parse((ROOT / "src/evaluation/evaluation_index_generator.py").read_text())
    entry = next(n for n in entry_source.body if isinstance(n, ast.ClassDef) and n.name == "IndexEntry")
    sampler = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "ViewSamplerEvaluation")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, entry, sampler], type_ignores=[]))
    scope = dict(__file__=str(SOURCE), __name__=__name__, dataclass=dataclass, Path=Path,
                 json=json, torch=torch, Config=Config, from_dict=from_dict,
                 ViewSampler=SamplerBase, ViewSamplerEvaluationCfg=SimpleNamespace)
    exec(compile(tree, str(SOURCE), "exec"), scope)
    return scope["ViewSamplerEvaluation"]


class EvaluationIndexTests(unittest.TestCase):
    def make_sampler(self, path):
        cfg = SimpleNamespace(index_path=Path(path), num_context_views=103, domain="3d")
        return sampler_class()(cfg, "test", False, False, None)

    def write_index(self, directory):
        path = Path(directory) / "evaluation_index.json"
        path.write_text(json.dumps({"scene0000_01_0": {
            "context": [0, 2, 7], "target": [1, 3], "extrapolation": [8, 9]}}))
        return path

    def test_config_loader_resolves_index_interpolation_before_path_cast(self):
        config_source = ROOT / "src/config.py"
        tree = ast.parse(config_source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_typed_config")
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[]))
        scope = dict(OmegaConf=OmegaConf, Config=Config, from_dict=from_dict, TYPE_HOOKS={Path: Path})
        exec(compile(module, str(config_source), "exec"), scope)

        @dataclass
        class Settings:
            index_path: Path

        raw = OmegaConf.create({"root": "dataset/scannet", "sampler": {
            "index_path": "${root}/evaluation_index.json"}})
        result = scope["load_typed_config"](raw.sampler, Settings)
        self.assertEqual(result.index_path, Path("dataset/scannet/evaluation_index.json"))

    def test_external_index_preserves_frame_ids_and_order(self):
        with TemporaryDirectory() as directory:
            sampler = self.make_sampler(self.write_index(directory))
            context, target, count = sampler.sample("scene0000_01_0", None, None)
            self.assertEqual(context[0].tolist(), [0, 2, 7])
            self.assertEqual(target.tolist(), [1, 3, 8, 9])
            self.assertEqual(count, 2)

    def test_missing_index_has_actionable_error(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "MEMGS_EVAL_INDEX"):
                self.make_sampler(Path(directory) / "missing.json")

    def test_relative_index_resolves_from_project_not_working_directory(self):
        with TemporaryDirectory() as directory, TemporaryDirectory() as elsewhere:
            path = self.write_index(directory)
            relative = os.path.relpath(path, ROOT)
            previous = Path.cwd()
            try:
                os.chdir(elsewhere)
                sampler = self.make_sampler(relative)
            finally:
                os.chdir(previous)
            self.assertEqual(sampler.index["scene0000_01_0"].context, (0, 2, 7))


if __name__ == "__main__":
    unittest.main(verbosity=2)
