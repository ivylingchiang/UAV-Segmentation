import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.config import load_config
from src.engine.distill import TeacherEnsemble, distill_ramp, distill_weight, load_teachers, resolve_teachers
from src.losses.seg_losses import consistency_kl, kd_kl
from src.models.factory import build_model

ROOT = Path(__file__).resolve().parents[1]
SMALL = str(ROOT / "configs/e01_unet_r34.yaml")


def test_kd_kl_zero_for_identical_and_positive_otherwise():
    torch.manual_seed(0)
    s = torch.randn(2, 16, 8, 8)
    masks = torch.zeros(2, 8, 8, dtype=torch.long)
    for t in (1.0, 2.0):
        assert kd_kl(s, (s / t).softmax(1), masks, t).abs() < 1e-5
        assert kd_kl(s, (torch.randn_like(s) / t).softmax(1), masks, t) > 0.01


def test_consistency_kl_unchanged():
    """E25 now goes through kd_kl; it must equal the original formula."""
    torch.manual_seed(1)
    s, te = torch.randn(2, 16, 6, 6), torch.randn(2, 16, 6, 6)
    masks = torch.randint(0, 16, (2, 6, 6))
    masks[0, 0] = 255
    t = 2.0
    log_s, log_t = F.log_softmax(s / t, 1), F.log_softmax(te / t, 1)
    valid = (masks != 255).float()
    ref = ((log_t.exp() * (log_t - log_s)).sum(1) * valid).sum() / valid.sum() * t * t
    assert torch.allclose(consistency_kl(s, te, masks, t), ref, atol=1e-5)


def test_e31_config_and_teachers_per_fold():
    cfg = load_config(str(ROOT / "configs/v8/e31_kd_convnext_tiny.yaml"))
    assert distill_weight(cfg) == 1.0 and cfg.distill.t == 2.0
    assert cfg.model.encoder == "tu-convnext_tiny" and cfg.train.epochs == 40
    assert distill_weight(load_config(str(ROOT / "configs/v6/e12a_40ep.yaml"))) == 0.0
    for fold in range(5):
        teachers = resolve_teachers(cfg, fold)
        assert [w for *_, w in teachers] == [0.3, 0.3, 0.4]
        assert all(f"fold{fold}/" in ckpt for _, ckpt, _ in teachers)


def _fake_members(tmp_path, ckpt_fold: int) -> str:
    cfg = load_config(SMALL, ["model.pretrained=null"])
    torch.manual_seed(0)
    model = build_model(cfg)
    ckpt = tmp_path / "fold0" / "best.pt"
    ckpt.parent.mkdir()
    torch.save({"ema": model.state_dict(), "fold": ckpt_fold, "cfg": cfg.to_dict(), "epoch": 1, "best": 0.5}, ckpt)
    members = tmp_path / "members.json"
    members.write_text(json.dumps({"A": {"0": f"{SMALL}:{ckpt}"}, "B": {"0": f"{SMALL}:{ckpt}"}}))
    return str(members)


def _student_cfg(members: str):
    return load_config(SMALL, ["model.pretrained=null", "train.amp=false",
                               f"distill={{weight: 1.0, t: 2.0, members: '{members}', teachers: {{A: 1.0, B: 3.0}}}}"])


def test_load_teachers_rejects_other_fold(tmp_path):
    cfg = _student_cfg(_fake_members(tmp_path, ckpt_fold=1))
    with pytest.raises(ValueError, match="distill teacher"):
        load_teachers(cfg, 0, torch.device("cpu"))


def test_teacher_ensemble_probs_and_student_gradient(tmp_path):
    cfg = _student_cfg(_fake_members(tmp_path, ckpt_fold=0))
    teachers = load_teachers(cfg, 0, torch.device("cpu"))
    assert teachers.weights == [0.25, 0.75]
    teachers.train()                                   # must stay frozen and in eval mode
    assert not teachers.models[0].training
    assert not any(p.requires_grad for p in teachers.parameters())

    images = torch.rand(2, 3, 64, 64)
    p = teachers.probs(images, 2.0)
    assert p.shape == (2, 16, 64, 64)
    assert torch.allclose(p.sum(1), torch.ones(2, 64, 64), atol=1e-5)

    student = build_model(cfg)
    loss = kd_kl(student(images)["logits"], p, torch.zeros(2, 64, 64, dtype=torch.long), 2.0)
    loss.backward()
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in student.parameters())


@pytest.mark.parametrize("path, epochs, sec_per_epoch", [
    ("configs/v8/e31_kd_convnext_tiny.yaml", 40, 500),   # estimate: student 243 s + three teachers
    ("configs/v8/e31b_kd_a05_t1.yaml", 40, 387),         # measured for E31 in v8-c26
    ("configs/v8/e31c_kd_a025_t2.yaml", 40, 387),
    ("configs/v7/e12b_60ep.yaml", 60, 311),              # measured in v7-c17
])
def test_kaggle_budgets(path, epochs, sec_per_epoch):
    cfg = load_config(str(ROOT / path))
    assert cfg.train.epochs == epochs
    assert cfg.train.time_budget_hours * 3600 > epochs * sec_per_epoch
    assert cfg.train.time_budget_hours < 9          # a Kaggle session stops at 12 h; predict runs after


def test_kaggle_runner_resolves_one_fold(tmp_path, monkeypatch):
    """attach_teachers keeps only the training fold's teachers and maps them to /kaggle/input."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("runner", ROOT / "kaggle/run_experiment.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "CODE", ROOT)
    monkeypatch.setattr(runner, "WORK", tmp_path)
    monkeypatch.setattr(runner.glob, "glob", lambda pat, recursive=False: [pat.replace("**", "kaggle/input/k")])
    sets = runner.attach_teachers("configs/v8/e31_kd_convnext_tiny.yaml", 0, "e31")
    path = sets[0].split("=", 1)[1]
    spec = json.loads(Path(path).read_text())
    assert set(spec) == {"B4", "SegFormer", "ConvNeXt"} and all(list(v) == ["0"] for v in spec.values())
    assert spec["ConvNeXt"]["0"].endswith("/kaggle/input/k/e12a_40ep/fold0/best.pt")
    assert runner.attach_teachers("configs/v6/e12a_40ep.yaml", 0, "e12a") == []


def _runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location("runner", ROOT / "kaggle/run_experiment.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_run_version_keeps_stage1_names():
    runner = _runner()
    assert runner.run_version("configs/v6/ensemble_members.json") == "v6"
    assert runner.run_version("configs/v7/ensemble_members.json") == "v7"
    assert runner.run_version("configs/v7/ensemble_members_s2.json") == "v7s2"


def test_stage2_members():
    """Four architectures x five folds; every checkpoint was trained with its own fold held out."""
    spec = json.loads((ROOT / "configs/v7/ensemble_members_s2.json").read_text())
    assert list(spec) == ["B4", "SegFormer", "ConvNeXtT60", "ConvNeXtS40"]
    for arch, folds in spec.items():
        assert sorted(folds) == ["0", "1", "2", "3", "4"]
        for f, entry in folds.items():
            cfg_path, ckpt = entry.split(":", 1)
            assert (ROOT / cfg_path).exists() and ckpt.endswith(f"/fold{f}/best.pt")
            assert "/outputs/" in ckpt                      # attached_members maps the part after it
    from src.engine.ensemble_tune import equal_index, weight_grid
    grid = weight_grid(4)
    assert len(grid) == 286 and [0.2, 0.2, 0.3, 0.3] in grid.tolist()     # best fold-0 arm (e07_report §4.1)
    assert grid[equal_index(grid)].tolist() in ([0.2, 0.2, 0.3, 0.3], [0.3, 0.3, 0.2, 0.2], [0.2, 0.3, 0.2, 0.3],
                                                 [0.3, 0.2, 0.3, 0.2], [0.2, 0.3, 0.3, 0.2], [0.3, 0.2, 0.2, 0.3])


def test_e31b_e31c_weaker_kd_with_warmup():
    """Only alpha, T and the warmup differ from E31; E31 itself keeps no warmup."""
    e31 = load_config(str(ROOT / "configs/v8/e31_kd_convnext_tiny.yaml"))
    assert distill_ramp(e31, 0.0) == 1.0
    for name, alpha, t in (("e31b_kd_a05_t1", 0.5, 1.0), ("e31c_kd_a025_t2", 0.25, 2.0)):
        cfg = load_config(str(ROOT / f"configs/v8/{name}.yaml"))
        assert cfg.exp_name == name and distill_weight(cfg) == alpha and cfg.distill.t == t
        assert cfg.distill.members == e31.distill.members and cfg.model.encoder == e31.model.encoder
        assert [distill_ramp(cfg, e) for e in (0.0, 2.5, 5.0, 30.0)] == [0.0, 0.5, 1.0, 1.0]
        assert resolve_teachers(cfg, 0) == resolve_teachers(e31, 0)


def test_v8_ensemble_members_swap_and_add():
    """swap: Small 60 replaces Small 40 (four architectures); add: Small 60 as a fifth architecture."""
    runner = _runner()
    swap = json.loads((ROOT / "configs/v8/ensemble_members_swap.json").read_text())
    add = json.loads((ROOT / "configs/v8/ensemble_members_add.json").read_text())
    s2 = json.loads((ROOT / "configs/v7/ensemble_members_s2.json").read_text())
    assert list(swap) == ["B4", "SegFormer", "ConvNeXtT60", "ConvNeXtS60"]
    assert list(add) == list(s2) + ["ConvNeXtS60"]
    assert swap["ConvNeXtS60"] == add["ConvNeXtS60"] and {k: add[k] for k in s2} == s2
    for f, entry in add["ConvNeXtS60"].items():
        cfg_path, ckpt = entry.split(":", 1)
        assert cfg_path == "configs/v7/e12b_60ep.yaml" and ckpt.endswith(f"e12b_60ep/fold{f}/best.pt")
    assert sorted(add["ConvNeXtS60"]) == ["0", "1", "2", "3", "4"]
    assert runner.run_version("configs/v8/ensemble_members_swap.json") == "v8swap"
    assert runner.run_version("configs/v8/ensemble_members_add.json") == "v8add"
    # PREVIOUS (S22) has one weight per architecture of swap, in the same slot order
    prev = json.loads((ROOT / "configs/presence/v7s2_ens.json").read_text())["meta"]
    assert len(prev["weights"]) == len(swap)
    from src.engine.ensemble_tune import equal_index, weight_grid
    assert len(weight_grid(5)) == 1001 and len(weight_grid(5, 5)) == 126
    g = weight_grid(5, 5)
    assert g[equal_index(g)].tolist() == [0.2] * 5


def test_package_sets_steps():
    import re
    src = (ROOT / "kaggle/run_experiment.py").read_text()
    assert "\nSTEPS = None\n" in src          # package_kaggle.py replaces exactly this line
    assert re.search(r'\["--steps", str\(STEPS\)\] if STEPS', src)
