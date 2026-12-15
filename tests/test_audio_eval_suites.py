# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline unit tests for Pillar 9 audio evaluation suites and audio_common."""

import base64
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from gbench.runners.eval_suites import SUITES
from gbench.runners.eval_suites.audio_common import (
    CER_LANGUAGES,
    TARGET_SAMPLE_RATE,
    audio_input_part,
    corpus_cer_pct,
    corpus_wer_pct,
    encode_audio_to_wav_b64,
    encode_waveform_to_wav_bytes,
    normalize_asr_text,
    probe_audio_capability,
    squad_exact_match,
    squad_token_f1,
)
from gbench.runners.eval_suites.fleurs_asr import run_fleurs_asr
from gbench.runners.eval_suites.librispeech_asr import run_librispeech_asr
from gbench.runners.eval_suites.mmau import run_mmau, score_mmau_response
from gbench.runners.eval_suites.spoken_squad import run_spoken_squad
from gbench.runners.evals import (
    NAMED_ONLY_SUITES,
    builtin_all_suites,
    builtin_audio_suites,
    resolve_eval_names,
)


def _make_wav_bytes(duration_s: float = 0.25, sr: int = 16000, channels: int = 1) -> bytes:
    n_frames = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n_frames, endpoint=False, dtype=np.float32)
    wave_1d = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm = (wave_1d * 32767.0).astype(np.int16)
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_audio_encoding_resample_mono_and_cap():
    stereo_48k = _make_wav_bytes(duration_s=2.0, sr=48000, channels=2)
    b64 = encode_audio_to_wav_b64({"bytes": stereo_48k, "path": None}, max_duration_s=0.5)
    decoded = base64.b64decode(b64)
    with wave.open(io.BytesIO(decoded), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == TARGET_SAMPLE_RATE
        assert wf.getnframes() == int(0.5 * TARGET_SAMPLE_RATE)

    part = audio_input_part({"array": np.zeros(800, dtype=np.float32), "sampling_rate": 8000})
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    assert len(part["input_audio"]["data"]) > 20


def test_wer_cer_and_squad_scoring_math():
    assert corpus_wer_pct(["Hello, world!"], ["hello world"]) == 0.0
    assert corpus_wer_pct(["the cat sat down"], ["the dog sat down"]) == 25.0
    assert corpus_cer_pct(["你好世界"], ["你好地球"]) == 50.0

    assert squad_exact_match("The Paris.", ["paris"]) == 1.0
    assert squad_exact_match("London", ["paris"]) == 0.0
    assert squad_token_f1("quick brown fox", ["the quick brown dog"]) == pytest.approx(
        2.0 / 3.0, abs=1e-4
    )


def test_normalize_asr_text_preserves_unicode_combining_marks_and_apostrophes():
    # Hindi (Devanagari matras and virama are Unicode Mc/Mn combining marks).
    assert normalize_asr_text("नमस्ते भारत, आज मौसम अच्छा है।") == "नमस्ते भारत आज मौसम अच्छा है"
    assert corpus_wer_pct(["किताब"], ["कताब"]) == 100.0

    # Arabic diacritics (Mn) must not split words into single-letter fragments.
    arabic = "السَّلَامُ عَلَيْكُمْ"
    assert len(normalize_asr_text(arabic).split()) == 2
    assert normalize_asr_text(arabic) == arabic

    # Thai vowel and tone marks (Mn) must be preserved in char-level CER mode.
    assert normalize_asr_text("สวัสดีครับ!", char_level=True) == "สวัสดีครับ"
    assert corpus_cer_pct(["สวัสดี"], ["สวสด"]) > 0.0

    # Yoruba stacked combining tone marks must not split words.
    assert normalize_asr_text("Ọ̀rọ̀ yìí dára.") == "ọ̀rọ̀ yìí dára"

    # Typographic apostrophes (French/English) match straight apostrophes.
    assert normalize_asr_text("L\u2019homme n\u2019est pas là.") == "l'homme n'est pas là"
    assert corpus_wer_pct(["L\u2019homme n\u2019est pas là."], ["L'homme n'est pas là."]) == 0.0
    assert normalize_asr_text("\u2018quoted\u2019 word") == "quoted word"
    assert "yue_hant_hk" in CER_LANGUAGES


def test_mmau_response_scoring():
    gold = {"letter": "B", "answer": "dog barking", "choices": ["car horn", "dog barking"]}
    assert score_mmau_response("B", gold) is True
    assert score_mmau_response("The answer is (B).", gold) is True
    assert score_mmau_response("The answer is **B**.", gold) is True
    assert score_mmau_response("**B**", gold) is True
    assert score_mmau_response("B. dog barking", gold) is True
    assert score_mmau_response("Option: B", gold) is True
    assert score_mmau_response("I hear a dog, so the answer is B.", gold) is True
    assert score_mmau_response("dog barking", gold) is True
    assert score_mmau_response("A", gold) is False

    # Prose answers starting with "A" must not be misparsed as option letter A.
    gold_b = {"letter": "B", "answer": "A dog barking", "choices": ["Silence", "A dog barking"]}
    gold_a = {"letter": "A", "answer": "Silence", "choices": ["Silence", "A dog barking"]}
    assert score_mmau_response("A dog barking", gold_b) is True
    assert score_mmau_response("A dog barking", gold_a) is False
    assert score_mmau_response("The answer is A dog barking", gold_a) is False


def test_audio_meta_target_named_only_and_license_guards():
    audio_suites = builtin_audio_suites()
    assert set(audio_suites) == {"librispeech_asr", "fleurs_asr", "mmau", "spoken_squad"}
    for s in audio_suites:
        assert s in SUITES
        assert s in NAMED_ONLY_SUITES
        assert s not in builtin_all_suites()

    cfg = SimpleNamespace(
        evals=["audio"],
        exclude_nc=False,
        exclude_gated=False,
        exclude_undeclared=True,
    )
    filtered = resolve_eval_names(cfg, discover=False)
    assert set(filtered) == {"librispeech_asr", "fleurs_asr"}


def _start_stub_audio_server(reject_audio: bool, reply_fn):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if reject_audio:
                msg = b'{"error": "input_audio is not supported by this model"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            reply = reply_fn(body)
            out = json.dumps({
                "id": "chatcmpl-stub",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_capability_probe_fails_closed_on_text_only_endpoint():
    srv, url = _start_stub_audio_server(reject_audio=True, reply_fn=lambda _: "ok")
    try:
        ok, reason = probe_audio_capability(url, "text-only-model")
        assert ok is False
        assert "HTTP 400" in reason

        res = run_librispeech_asr("text-only-model", url, concurrency=1, limit=2)
        assert res["status"] == "infra_required"
        assert res["failed"] is True
        assert res["accuracy"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_all_four_audio_suites_end_to_end(monkeypatch):
    wav_bytes = encode_waveform_to_wav_bytes(np.zeros(1600, dtype=np.float32), 16000)
    part = audio_input_part({"bytes": wav_bytes, "path": None})

    def reply_fn(body):
        content = body["messages"][0]["content"]
        text_parts = [p["text"] for p in content if p.get("type") == "text"]
        prompt = " ".join(text_parts)
        if "Reply OK." in prompt:
            return "OK"
        if "language code 'ja_jp'" in prompt:
            return "こんにちは"
        if "language code 'en_us'" in prompt:
            return "hello world"
        if "multiple-choice" in prompt:
            return "B"
        if "Question:" in prompt:
            return "Paris"
        return "hello world"

    srv, url = _start_stub_audio_server(reject_audio=False, reply_fn=reply_fn)
    try:
        # 1. LibriSpeech
        monkeypatch.setattr(
            "gbench.runners.eval_suites.librispeech_asr._load_librispeech_samples",
            lambda limit=None: (
                [
                    (
                        [{"role": "user", "content": [part, {"type": "text", "text": "Transcribe."}]}],
                        "hello world",
                        {"category": "test_clean", "split": "clean", "sample_id": "1",
                         "sample_key": "clean:1", "global_idx": 0},
                    ),
                    (
                        [{"role": "user", "content": [part, {"type": "text", "text": "Transcribe."}]}],
                        "hello there",
                        {"category": "test_other", "split": "other", "sample_id": "2",
                         "sample_key": "other:2", "global_idx": 1},
                    ),
                ],
                {"test_clean": 1, "test_other": 1},
            ),
        )
        r_libri = run_librispeech_asr("audio-model", url, concurrency=2, limit=2)
        assert r_libri["higher_is_better"] is False
        assert r_libri["headline_metrics"]["test_clean_wer_pct"] == 0.0
        assert r_libri["headline_metrics"]["test_other_wer_pct"] == 50.0
        assert r_libri["accuracy"] == 25.0

        # 2. FLEURS
        monkeypatch.setattr(
            "gbench.runners.eval_suites.fleurs_asr._load_fleurs_samples",
            lambda limit=None: (
                [
                    (
                        [{"role": "user", "content": [
                            part, {"type": "text", "text": "language code 'en_us'"}
                        ]}],
                        "hello world",
                        {"category": "en_us", "lang": "en_us", "sample_id": "e1",
                         "sample_key": "en_us:e1", "global_idx": 0},
                    ),
                    (
                        [{"role": "user", "content": [
                            part, {"type": "text", "text": "language code 'ja_jp'"}
                        ]}],
                        "こんにちは",
                        {"category": "ja_jp", "lang": "ja_jp", "sample_id": "j1",
                         "sample_key": "ja_jp:j1", "global_idx": 1},
                    ),
                ],
                {"en_us": 1, "ja_jp": 1},
            ),
        )
        r_fleurs = run_fleurs_asr("audio-model", url, concurrency=2, limit=2)
        assert r_fleurs["higher_is_better"] is False
        assert r_fleurs["headline_metrics"]["en_us_wer_pct"] == 0.0
        assert r_fleurs["headline_metrics"]["ja_jp_cer_pct"] == 0.0
        assert r_fleurs["accuracy"] == 0.0

        # 3. MMAU
        monkeypatch.setattr(
            "gbench.runners.eval_suites.mmau._load_mmau_samples",
            lambda limit=None: [
                (
                    [{"role": "user", "content": [
                        part, {"type": "text", "text": "Answer the multiple-choice question."}
                    ]}],
                    {"letter": "B", "answer": "dog", "choices": ["cat", "dog"]},
                    {"category": "sound", "task": "sound", "sample_id": "m1",
                     "sample_key": "m1", "global_idx": 0},
                )
            ],
        )
        r_mmau = run_mmau("audio-model", url, concurrency=1, limit=1)
        assert r_mmau["higher_is_better"] is True
        assert r_mmau["accuracy"] == 100.0
        assert r_mmau["headline_metrics"]["sound_accuracy_pct"] == 100.0

        # 4. Spoken-SQuAD
        monkeypatch.setattr(
            "gbench.runners.eval_suites.spoken_squad._load_spoken_squad_samples",
            lambda limit=None: [
                (
                    [{"role": "user", "content": [
                        part, {"type": "text", "text": "Question: Capital of France?"}
                    ]}],
                    ["Paris"],
                    {"category": "spoken_qa", "sample_id": "s1",
                     "sample_key": "s1", "global_idx": 0},
                )
            ],
        )
        r_sq = run_spoken_squad("audio-model", url, concurrency=1, limit=1)
        assert r_sq["higher_is_better"] is True
        assert r_sq["accuracy"] == 100.0
        assert r_sq["headline_metrics"]["exact_match_pct"] == 100.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_audio_loaders_sampling_sharding_and_fleurs_cmn(monkeypatch):
    """Exercise the real _load_*_samples paths (allocate_limit, apply_shard, stratified_sample, cmn_hans_cn)."""
    import sys
    import types
    from gbench.runners.eval_suites.audio_common import CER_LANGUAGES
    from gbench.runners.eval_suites.fleurs_asr import DEFAULT_FLEURS_LANGS, _load_fleurs_samples
    from gbench.runners.eval_suites.librispeech_asr import _load_librispeech_samples
    from gbench.runners.eval_suites.mmau import _load_mmau_samples
    from gbench.runners.eval_suites.spoken_squad import _load_spoken_squad_samples

    assert "cmn_hans_cn" in DEFAULT_FLEURS_LANGS
    assert "zh_cn" not in DEFAULT_FLEURS_LANGS
    assert "cmn_hans_cn" in CER_LANGUAGES

    wav_bytes = encode_waveform_to_wav_bytes(np.zeros(800, dtype=np.float32), 16000)
    fake_audio = {"bytes": wav_bytes, "path": None}

    class FakeDS(list):
        def __init__(self, rows, cols):
            super().__init__(rows)
            self.column_names = cols

        def cast_column(self, col, feat):
            return self

    def fake_load_dataset(dataset_id, config_name=None, split=None):
        if dataset_id == "openslr/librispeech_asr":
            return FakeDS(
                [{"id": f"{config_name}_{i}", "text": f"sample text {i}", "audio": fake_audio} for i in range(4)],
                ["id", "text", "audio"],
            )
        if dataset_id == "google/fleurs":
            return FakeDS(
                [{"id": f"{config_name}_{i}", "raw_transcription": f"hello {i}", "audio": fake_audio} for i in range(3)],
                ["id", "raw_transcription", "audio"],
            )
        if dataset_id == "lmms-lab/MMAU":
            return FakeDS(
                [
                    {
                        "id": f"m_{i}",
                        "task": ["sound", "music", "speech"][i % 3],
                        "question": f"What is {i}?",
                        "choices": ["A1", "B2"],
                        "answer": "A1",
                        "audio": fake_audio,
                    }
                    for i in range(6)
                ],
                ["id", "task", "question", "choices", "answer", "audio"],
            )
        if dataset_id == "AudioLLMs/spoken_squad_test":
            return FakeDS(
                [
                    {"id": f"s_{i}", "question": f"Q {i}?", "answers": {"text": ["Paris"]}, "audio": fake_audio}
                    for i in range(5)
                ],
                ["id", "question", "answers", "audio"],
            )
        raise AssertionError(f"Unexpected dataset: {dataset_id}")

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    fake_datasets.Audio = lambda decode=False: None
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    libri_samples, libri_plan = _load_librispeech_samples(limit=4)
    assert len(libri_samples) == 4
    assert libri_plan == {"test_clean": 2, "test_other": 2}

    fleurs_samples, fleurs_plan = _load_fleurs_samples(limit=10)
    assert len(fleurs_samples) == 10
    assert fleurs_plan["cmn_hans_cn"] == 1

    mmau_samples = _load_mmau_samples(limit=3)
    assert len(mmau_samples) == 3

    sq_samples = _load_spoken_squad_samples(limit=3)
    assert len(sq_samples) == 3
