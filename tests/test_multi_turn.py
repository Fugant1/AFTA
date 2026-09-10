import pytest
from src.prompting import build_prompting
from src.prompting.multi_turn import MultiTurnPrompting
from src.utils.config_loader import ExperimentConfigFactory


@pytest.fixture
def sample_multi_turn_cfg():
    return {
        "strategy": "multi_turn",
        "system": "You are an expert Speech Emotion Recognition assistant.",
        "turns": [
            {
                "id": 1,
                "role": "user",
                "instruction": "Analyze the emotional characteristics of the audio.",
            },
            {
                "id": 2,
                "role": "user",
                "instruction": "Review your previous analysis and reconsider the emotion.\nThen provide the final classification.",
            },
        ],
        "output": {
            "format": "label",
            "allowed_labels": ["neutral", "happy", "sad", "angry"],
        },
        "ablation": {
            "enabled": True,
            "turn_counts": [1, 2],
        },
    }


def test_factory_build_multi_turn_aliases(sample_multi_turn_cfg):
    """Test that factory accepts both multi_turn and multi-turn naming."""
    p1 = build_prompting(sample_multi_turn_cfg)
    assert isinstance(p1, MultiTurnPrompting)

    cfg_hyphen = sample_multi_turn_cfg.copy()
    cfg_hyphen["strategy"] = "multi-turn"
    p2 = build_prompting(cfg_hyphen)
    assert isinstance(p2, MultiTurnPrompting)


def test_multi_turn_turn_counts(sample_multi_turn_cfg):
    """Test turn count and index boundaries."""
    prompting = MultiTurnPrompting(sample_multi_turn_cfg)
    assert prompting.total_turns == 2
    assert prompting.turn_counts == [1, 2]

    # Valid turn
    turn0 = prompting.get_turn(0)
    assert turn0["id"] == 1

    # Out of range turns
    with pytest.raises(IndexError):
        prompting.get_turn(2)
    with pytest.raises(IndexError):
        prompting.get_turn(-1)


def test_multi_turn_build_sequence(sample_multi_turn_cfg):
    """Test message chain building across turn 1 and turn 2."""
    prompting = MultiTurnPrompting(sample_multi_turn_cfg)

    # Turn 0: System prompt + User instruction 1
    t0_messages = prompting.build(history=None, turn_idx=0)
    assert len(t0_messages) == 2
    assert t0_messages[0]["role"] == "system"
    assert t0_messages[1]["role"] == "user"
    assert "Analyze the emotional characteristics" in t0_messages[1]["content"]
    assert "Allowed emotion labels" not in t0_messages[1]["content"]

    # Model generates response for turn 0
    simulated_assistant_reply = "The speaker exhibits a raised pitch, rapid tempo, and high energy."
    history = [
        t0_messages[1],  # user turn 0
        {"role": "assistant", "content": simulated_assistant_reply},
    ]

    # Turn 1: History carried forward + Turn 2 instruction + Label constraints
    t1_messages = prompting.build(history=history, turn_idx=1)
    # Total messages: System (1) + User 1 (1) + Assistant 1 (1) + User 2 (1) = 4
    assert len(t1_messages) == 4
    assert t1_messages[0]["role"] == "system"
    assert t1_messages[1]["role"] == "user"
    assert t1_messages[2]["role"] == "assistant"
    assert t1_messages[3]["role"] == "user"
    assert "Review your previous analysis" in t1_messages[3]["content"]
    assert "Allowed emotion labels: [neutral, happy, sad, angry]." in t1_messages[3]["content"]


def test_multi_turn_with_dialogue_context(sample_multi_turn_cfg):
    """Test conversational context injection for MELD / IEMOCAP dialogues."""
    prompting = MultiTurnPrompting(sample_multi_turn_cfg)
    dialogue_context = "Speaker A: Where have you been?\nSpeaker B: I was stuck in traffic."

    messages = prompting.build(history=None, turn_idx=0, context=dialogue_context)
    assert "Dialogue Context:" in messages[1]["content"]
    assert "Speaker A: Where have you been?" in messages[1]["content"]


def test_yaml_config_loader_integration():
    """Verify loading real multi-turn config from disk via ExperimentConfigFactory."""
    factory = ExperimentConfigFactory()
    prompt_cfg = factory.load_prompt("multi-turn")
    prompting = build_prompting(prompt_cfg["prompt"])
    assert isinstance(prompting, MultiTurnPrompting)
    assert prompting.total_turns == 2
