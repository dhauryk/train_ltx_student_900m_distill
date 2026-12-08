import json

import pytest
import torch
from diffusers import LTXVideoTransformer3DModel
from diffusers.models.transformers.transformer_ltx import apply_rotary_emb

from ltx09b.config import StudentConfig
from ltx09b.model import (
    ActivationCalibrator,
    build_student,
    convert_teacher_to_student,
    restore_student,
    save_initial_student,
)


def _tiny(heads, layers=1):
    return LTXVideoTransformer3DModel(
        in_channels=4, out_channels=4, num_layers=layers,
        num_attention_heads=heads, attention_head_dim=4, cross_attention_dim=heads * 4,
        caption_channels=7, patch_size=2, patch_size_t=3,
    )


def _student(teacher, heads, path):
    head_dim = teacher.config.attention_head_dim
    return build_student(teacher, StudentConfig(
        num_layers=len(teacher.transformer_blocks), num_attention_heads=heads,
        attention_head_dim=head_dim, cross_attention_dim=heads * head_dim,
        caption_channels=teacher.config.caption_channels, calibration_samples=0,
        initialization_path=path,
    ))


@pytest.mark.parametrize("explicit_coords", [False, True])
def test_selected_rotations_match_full_width_teacher(tmp_path, explicit_coords):
    # Real 2048 -> 1536 geometry, without allocating transformer weights.
    with torch.device("meta"):
        teacher = LTXVideoTransformer3DModel(num_layers=0, patch_size=2, patch_size_t=3)
        student = _student(teacher, 24, tmp_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    heads = [h for h in range(32) if h % 4 != 2]
    channels = torch.arange(2048, device=device).reshape(32, 64)[heads].flatten()
    tokens = torch.empty(2, 12, 4, device=device)
    if explicit_coords:
        coords = {"video_coords": torch.linspace(0, 1000, 72, device=device).reshape(2, 3, 12)}
    else:
        coords = dict(num_frames=2, height=2, width=3, rope_interpolation_scale=(0.7, 32, 16))
    full = teacher.rope(tokens, **coords)
    stock = student.rope(tokens, **coords)
    student.register_to_config(_ltx09b_rope={"source_width": 2048, "selected_heads": heads})
    actual = restore_student(student).rope(tokens, **coords)
    for selected, teacher_table, compact_table in zip(actual, full, stock):
        assert selected.shape == compact_table.shape == (2, 12, 1536)
        assert torch.equal(selected, teacher_table.index_select(-1, channels))
        assert not torch.equal(selected, compact_table)
    # The unrotated leading pair and all other adjacent Q/K pairs stay intact.
    for qk in torch.randn(2, 2, 12, 2048, dtype=torch.bfloat16, device=device):
        expected = apply_rotary_emb(qk, full).index_select(-1, channels)
        assert torch.equal(apply_rotary_emb(qk.index_select(-1, channels), actual), expected)


def _inputs():
    return dict(
        hidden_states=torch.randn(1, 8, 4), encoder_hidden_states=torch.randn(1, 3, 7),
        timestep=torch.ones(1, 8), encoder_attention_mask=torch.ones(1, 3),
        num_frames=2, height=2, width=2, rope_interpolation_scale=(0.75, 32, 16),
        return_dict=False,
    )


@torch.no_grad()
def test_conversion_save_reload_and_inference_preserve_selected_heads(tmp_path):
    teacher = _tiny(5)
    # Force the actual selection algorithm to retain heads 0, 2, 4.
    block = teacher.transformer_blocks[0]
    for attn in (block.attn1, block.attn2):
        for proj in (attn.to_q, attn.to_k, attn.to_v):
            proj.weight.unflatten(0, (5, 4))[1::2].zero_()

    initial = tmp_path / "initial"
    student = _student(teacher, 3, initial)
    keys, count = set(student.state_dict()), student.num_parameters()
    report = convert_teacher_to_student(teacher, student, torch.arange(20).float())
    assert report.selected_heads == [0, 2, 4]
    channels = torch.arange(20).view(5, 4)[report.selected_heads].flatten()
    assert report.attention_channels == channels.tolist()
    assert report.parameter_count == student.num_parameters() == count
    assert set(student.state_dict()) == keys

    inputs = _inputs()
    args = (inputs["hidden_states"], 2, 2, 2, inputs["rope_interpolation_scale"], None)
    expected_tables = [t.index_select(-1, channels) for t in teacher.rope(*args)]
    for actual, expected in zip(student.rope(*args), expected_tables):
        assert torch.equal(actual, expected)
    prediction = student.eval()(**inputs)[0]
    save_initial_student(student, report, initial)
    checkpoint = tmp_path / "checkpoint"
    for path in (initial, checkpoint):
        spec = json.loads((path / "config.json").read_text())["_ltx09b_rope"]
        assert spec == {"source_width": 20, "selected_heads": [0, 2, 4]}
        loaded = LTXVideoTransformer3DModel.from_pretrained(path, local_files_only=True)
        assert not torch.equal(loaded.rope(*args)[0], expected_tables[0])
        assert restore_student(loaded) is loaded
        rope = loaded.rope
        assert restore_student(loaded).rope is rope
        for actual, expected in zip(loaded.rope(*args), expected_tables):
            assert torch.equal(actual, expected)
        assert set(loaded.state_dict()) == keys and loaded.num_parameters() == count
        # Tables/parameters must be exact; different SDPA/linear layouts on
        # reloaded tensors can round the final FP32 output a few ULPs apart.
        for key, tensor in student.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], tensor)
        torch.testing.assert_close(loaded.eval()(**inputs)[0], prediction, rtol=1e-5, atol=1e-6)
        if path == initial:
            loaded.save_pretrained(checkpoint)


def test_weights_only_resume_needs_the_selection_on_the_live_model():
    live, checkpoint = _tiny(3, layers=0), _tiny(3, layers=0)
    stock = live.rope
    for model, heads in [(live, [0, 1, 2]), (checkpoint, [4, 2, 0])]:
        model.register_to_config(_ltx09b_rope={"source_width": 20, "selected_heads": heads})
        restore_student(model)
    args = (torch.empty(1, 8, 4), 2, 2, 2)
    expected = checkpoint.rope(*args)
    live.load_state_dict(checkpoint.state_dict(), strict=True)
    assert not torch.equal(live.rope(*args)[0], expected[0])
    live.register_to_config(_ltx09b_rope=checkpoint.config["_ltx09b_rope"])
    for actual, wanted in zip(restore_student(live).rope(*args), expected):
        assert torch.equal(actual, wanted)
    live.register_to_config(_ltx09b_rope=None)
    assert restore_student(live).rope is stock and stock.dim == 12


@torch.no_grad()
def test_full_width_conversion_and_unmarked_models_keep_stock_rope():
    teacher, student = _tiny(5), _tiny(5)
    original = student.rope
    convert_teacher_to_student(teacher, student)
    assert student.config.get("_ltx09b_rope") is None
    assert restore_student(student).rope is original
    inputs = _inputs()
    assert torch.equal(student(**inputs)[0], teacher(**inputs)[0])
    legacy = _tiny(3)
    stock = legacy.rope
    assert restore_student(legacy).rope is stock


@pytest.mark.parametrize("width, heads", [
    (19, [0, 2, 4]), (20, [0, 0, 4]), (20, [0, 2, 5]), (20, [0, 2]),
])
def test_invalid_saved_selection_is_rejected(width, heads):
    model = _tiny(3, layers=0)
    model.register_to_config(_ltx09b_rope={"source_width": width, "selected_heads": heads})
    with pytest.raises(ValueError, match="_ltx09b_rope"):
        restore_student(model)


def test_calibration_preserves_per_token_scores_and_removes_hooks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = _tiny(3, layers=0).to(device)
    teacher.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    calibrator = ActivationCalibrator(teacher)
    batches = [torch.randn(b, s, 12, device=device).bfloat16() for b, s in [(2, 3), (1, 7)]]
    sums = [x.float().square().sum((0, 1)).cpu().double() for x in batches]
    expected = ((sums[0] + sums[1]) / 13).float()
    for block, batch in zip(teacher.transformer_blocks, batches):
        block(batch)
    actual = calibrator.close()
    assert actual.device.type == "cpu" and torch.equal(actual, expected)
    teacher.transformer_blocks[0](batches[0])
    assert calibrator.count == 13
