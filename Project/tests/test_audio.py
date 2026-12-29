"""Tests for 2_audioft_extraction.ipynb with artificial audio and transcripts; PARLO is never touched."""
import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# only the definitions; the other cells need PARLO_ROOT and process the real data
CELLS = ("cell-04", "cell-08", "participant-code", "cell-10", "cell-12")
NOTEBOOK = Path(__file__).resolve().parent.parent / "Notebooks" / "2_audioft_extraction.ipynb"


@pytest.fixture(scope="module")
def audio():
    module = types.ModuleType("notebook_audio_pipeline")
    cells = {c.get("id"): c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
    exec("from pathlib import Path", module.__dict__)
    for cell_id in CELLS:
        exec(compile("".join(cells[cell_id]["source"]), cell_id, "exec"), module.__dict__)
    return module


CHA = ("@UTF8\n@Begin\n@Participants:\tPAR Participant, INV Investigator\n"
       "*INV:\tDie Kurzgeschichte die Sie vorgelesen haben . \x150_2000\x15\n"
       "*PAR:\tja also da war ein Mann \x152000_6000\x15\n"
       "%wor:\tja \x152000_2300\x15 also \x152300_2600\x15\n"
       "*INV:\tmhm . \x154000_4500\x15\n"            # overlaps the participant
       "*PAR:\tder ging mit dem Hund\n"
       "\tin den Wald . 7000_9000\n"                 # mark on a continuation line, without \x15
       "@End\n")


def test_speaker_intervals(audio):
    marks = audio.speaker_intervals(CHA)
    assert marks == {"INV": [(0, 2000), (4000, 4500)], "PAR": [(2000, 6000), (7000, 9000)]}
    assert audio.speaker_intervals(CHA.replace("\n", "\r\n")) == marks


def test_participant_regions(audio):
    sr = audio.SAMPLE_RATE
    regions = audio.participant_regions(CHA, 10 * sr)
    assert [(r.start / sr, r.end / sr) for r in regions] == [(2, 4), (4.5, 6), (7, 9)]
    # time marks after the end of the recording are cut at its end
    assert audio.participant_regions(CHA, int(8.5 * sr))[-1].end == int(8.5 * sr)
    assert audio.participant_regions("@Begin\n*PAR:\tohne Zeitmarke .\n@End", sr) == []


def test_segments_never_contain_the_interviewer(audio):
    sr, S = audio.SAMPLE_RATE, audio.Segment
    chunker = audio.VADChunker(max_s=10, min_s=0.5, max_pause_s=2)
    chunker.detect_speech = lambda a: [S(0, len(a))]   # "speech everywhere", no model needed
    regions = audio.participant_regions(CHA, 10 * sr)
    segments = audio.participant_segments(chunker, np.zeros(10 * sr, np.float32), regions)
    assert [(s.start / sr, s.end / sr) for s in segments] == [(2, 4), (4.5, 6), (7, 9)]
    inside = [any(r.start <= s.start and s.end <= r.end for r in regions) for s in segments]
    assert all(inside)


def test_process_dataset_with_transcripts(audio, tmp_path):
    sr = audio.SAMPLE_RATE
    t = np.arange(10 * sr) / sr
    (tmp_path / "HC").mkdir()
    for name in ("887_pictdes", "12_animal"):
        sf.write(tmp_path / "HC" / f"{name}.wav", (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), sr)
    (tmp_path / "HC" / "887_PictDes.cha").write_text(CHA, encoding="utf-8")   # case does not matter
    files = sorted((tmp_path / "HC").glob("*.wav"))

    class Extractor:
        def __call__(self, clip):
            return {"n": len(clip)}

    chunker = audio.VADChunker(max_s=10, min_s=0.5, max_pause_s=2)
    chunker.detect_speech = lambda a: [audio.Segment(0, len(a))]
    transcripts = audio.find_transcripts(tmp_path)
    rows, report = audio.process_dataset(files, tmp_path, chunker, Extractor(),
                                         transcripts=transcripts)
    report = report.set_index("file")
    assert report.loc["HC/887_pictdes.wav", "status"] == "ok"
    assert report.loc["HC/887_pictdes.wav", "participant_s"] == pytest.approx(5.5)
    assert report.loc["HC/12_animal.wav", "status"] == "no transcript"
    assert list(rows["start_s"]) == [2, 4.5, 7] and set(rows["file"]) == {"HC/887_pictdes.wav"}
    # without transcripts: the whole recording, as before
    rows, report = audio.process_dataset(files[:1], tmp_path, chunker, Extractor())
    assert report["status"].tolist() == ["ok"] and rows["start_s"].min() == 0
