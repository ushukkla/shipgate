"""The published model results can be re-derived from the recorded episodes."""

from pathlib import Path

import pytest

from blindloop.analysis import load, main, replays, takeover, transcript_matches
from blindloop.policies import reference, run_scripted

RESULTS = Path(__file__).resolve().parents[1] / "results"
OPUS, HAIKU = RESULTS / "blindloop_gate" / "v3" / "opus", RESULTS / "blindloop_haiku55"


@pytest.mark.parametrize("folder", sorted(RESULTS.glob("blindloop_haiku55*")), ids=lambda p: p.name)
def test_live_episodes_replay_and_match_their_transcripts(folder):
    episodes = load(folder)
    assert len(episodes) == (8 if folder.name.endswith("warmup") else 40)
    assert all(replays(e) and transcript_matches(e) for e in episodes)


def test_a_tampered_action_is_caught():
    ep = load(HAIKU)[0]
    ep["steps"][5]["action"]["args"]["u1"] += 1.0
    assert not replays(ep) and not transcript_matches(ep)


def test_opus_had_the_information_to_pass():
    over = [takeover(e) for e in load(OPUS)]
    assert [o["passed"] for o in over].count(True) == 5
    assert takeover(next(e for e in load(HAIKU) if e["info"]["steps_used"] <= 40)) is None


def test_takeover_from_step_zero_is_the_reference():
    ep = load(OPUS)[0]
    assert takeover(ep, 0) == run_scripted(reference, ep["info"]["seed"])


def test_report_prints_the_headline_numbers(capsys):
    assert main([str(OPUS)]) == 0
    out = capsys.readouterr().out
    assert "model 0/6, reference 6/6" in out and "replay exactly: 6/6" in out
