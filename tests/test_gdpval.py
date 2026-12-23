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

"""gdpval: attachments in, PAIRWISE WIN-RATE vs the expert reference out.

The canonical GDPval metric is a blind pairwise comparison of the model's deliverable against
the human-expert reference (`deliverable_files`), reported as a win-rate. This suite reproduces
that: the reference file is rendered to text, the model answer and reference are shown to the
judge as A/B, the comparison is position-swapped to cancel order bias, and the headline is the
win-rate. It is not OpenAI's number (a text endpoint cannot emit the file), and says so.

Nothing here touches the network or the judge API.
"""

import asyncio
import json
import os
from unittest import mock

import pytest

from gbench.runners.eval_suites import gdpval as G


# --------------------------------------------------------------------------- #
# attachments (input + reference rendering)
# --------------------------------------------------------------------------- #
def test_an_unrenderable_attachment_produces_a_note_never_silence():
    """5 of 261 inputs are .mp4/.step/.psd. A task whose input vanished without a word
    would be scored as though the model simply failed."""
    with mock.patch.object(G, "_fetch", return_value="/tmp/x.step"):
        text, note = G.render_attachment("reference_files/a/model.step")
    assert text is None
    assert note and "model.step" in note and "unavailable" in note


def test_a_failed_download_is_reported_not_swallowed():
    """A failed download is missing infra: a hard error naming the file, not a prompt note."""
    with mock.patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")):
        with pytest.raises(RuntimeError, match="INFRA REQUIRED.*Book.xlsx"):
            G.render_attachment("reference_files/a/Book.xlsx")


def test_a_corrupt_file_is_a_hard_error_not_a_silent_exclusion():
    with mock.patch.object(G, "_fetch", return_value="/dev/null"):
        with pytest.raises(RuntimeError, match="could not read 'Book.xlsx'"):
            G.render_attachment("reference_files/a/Book.xlsx")


def test_oversized_attachments_are_clipped():
    """A single spreadsheet can otherwise consume the whole context window."""
    big = "x" * (G._MAX_CHARS_PER_FILE + 5000)
    out = G._clip(big, "Huge.xlsx")
    assert len(out) < len(big) and "truncated" in out


def test_unavailable_attachments_are_counted_for_the_result():
    with mock.patch.object(G, "_fetch", return_value=None):
        parts, rendered, unavailable = G.attachment_parts(["reference_files/a/b.mp4"])
    assert rendered == 0 and unavailable == 1
    assert any("unavailable" in p.get("text", "") or "could not" in p.get("text", "")
               for p in parts)


def test_reference_render_of_a_text_file_returns_content():
    # The rendered reference carries no label that marks it as the expert's (blind judge).
    with mock.patch.object(G, "render_attachment", return_value=("A,B\n1,2\n", None)):
        text, note = G.render_reference(["deliverable_files/a/Sample.xlsx"])
    assert text == "A,B\n1,2\n" and "reference" not in text.lower()
    assert note is None


def test_reference_render_with_no_files_is_a_note_not_a_crash():
    text, note = G.render_reference([])
    assert text is None and "no reference deliverable" in note


def test_reference_render_of_an_image_only_reference_is_excluded():
    """An image reference cannot be compared to a text answer -> note, and (upstream) the
    task is excluded from the win-rate rather than scored as a loss."""
    text, note = G.render_reference(["deliverable_files/a/chart.png"])
    assert text is None and "image" in note.lower()


_OOXML = "http://schemas.openxmlformats.org"
_DIAGRAM_TYPE = "application/vnd.openxmlformats-officedocument.drawingml.diagramData+xml"
_DIAGRAM = (f'<d:dataModel xmlns:d="{_OOXML}/drawingml/2006/diagram" '
            f'xmlns:a="{_OOXML}/drawingml/2006/main"><d:ptLst>'
            '<d:pt><d:t><a:p><a:r><a:t>Step </a:t></a:r><a:r><a:t>one</a:t></a:r></a:p></d:t></d:pt>'
            '<d:pt><d:t><a:p/></d:t></d:pt></d:ptLst></d:dataModel>').encode()


def _diagram_graphic(rel_id):
    return (f'<a:graphic xmlns:a="{_OOXML}/drawingml/2006/main"><a:graphicData '
            f'uri="{_OOXML}/drawingml/2006/diagram"><d:relIds '
            f'xmlns:d="{_OOXML}/drawingml/2006/diagram" '
            f'xmlns:r="{_OOXML}/officeDocument/2006/relationships" r:dm="{rel_id}"/>'
            '</a:graphicData></a:graphic>')


def test_a_slide_renders_its_tables_groups_and_smartart(tmp_path):
    """None of the three has `.text`. One expert deck of the pinned dataset keeps all its numbers
    in tables, so the judge compared the model's answer with four slide titles."""
    pptx = pytest.importorskip("pptx")
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI
    from pptx.oxml import parse_xml
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Fees"
    table = slide.shapes.add_table(2, 2, 0, 0, 100, 100).table
    for row, texts in enumerate([("Fee", "Rate"), ("Rider", "0.9%")]):
        for col, text in enumerate(texts):
            table.cell(row, col).text = text
    group = slide.shapes.add_group_shape().shapes.add_group_shape()
    group.shapes.add_textbox(0, 0, 100, 100).text_frame.text = "In a nested group"
    rel_id = slide.part.relate_to(
        Part(PackURI("/ppt/diagrams/data1.xml"), _DIAGRAM_TYPE, deck.part.package, _DIAGRAM),
        f"{_OOXML}/officeDocument/2006/relationships/diagramData")
    slide.shapes._spTree.append(parse_xml(
        f'<p:graphicFrame xmlns:p="{_OOXML}/presentationml/2006/main"><p:nvGraphicFramePr>'
        '<p:cNvPr id="99" name="Diagram"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>'
        f'<p:xfrm/>{_diagram_graphic(rel_id)}</p:graphicFrame>'))
    deck.save(tmp_path / "deck.pptx")
    text, note = G.render_local_file(str(tmp_path / "deck.pptx"), "deck.pptx")
    assert note is None
    assert text == "### slide 1\nFees\nFee | Rate\nRider | 0.9%\nIn a nested group\nStep one"


def test_a_word_file_renders_its_text_boxes_once_and_its_smartart(tmp_path):
    """A flowchart drawn with text boxes is a real expert deliverable, and `paragraphs` has none of
    them. Word stores each box twice: the second copy is for versions that cannot read the first."""
    docx = pytest.importorskip("docx")
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part
    from docx.oxml import parse_xml
    doc = docx.Document()
    run = doc.add_paragraph("Roadmap").add_run()._r
    w = f"{_OOXML}/wordprocessingml/2006/main"
    box = ("<w:txbxContent><w:p><w:r><w:t>Call the patient</w:t></w:r></w:p></w:txbxContent>")
    run.append(parse_xml(
        f'<mc:AlternateContent xmlns:mc="{_OOXML}/markup-compatibility/2006" xmlns:w="{w}">'
        f'<mc:Choice Requires="wps"><w:drawing>{box}</w:drawing></mc:Choice>'
        f'<mc:Fallback><w:pict>{box}</w:pict></mc:Fallback></mc:AlternateContent>'))
    rel_id = doc.part.relate_to(
        Part(PackURI("/word/diagrams/data1.xml"), _DIAGRAM_TYPE, _DIAGRAM, doc.part.package),
        f"{_OOXML}/officeDocument/2006/relationships/diagramData")
    run.append(parse_xml(f'<w:drawing xmlns:w="{w}">{_diagram_graphic(rel_id)}</w:drawing>'))
    doc.save(tmp_path / "roadmap.docx")
    text, note = G.render_local_file(str(tmp_path / "roadmap.docx"), "roadmap.docx")
    assert note is None
    assert text == "Roadmap\nCall the patient\nStep one"


# --------------------------------------------------------------------------- #
# the loader
# --------------------------------------------------------------------------- #
_ROW = {
    "task_id": "t1", "prompt": "Do the thing.", "occupation": "Accountants",
    "sector": "Prof", "reference_files": ["reference_files/a/Book.xlsx"],
    "deliverable_files": [],
    "rubric_json": json.dumps([
        {"score": 2, "criterion": "The deliverable is an .xlsx workbook"},
        {"score": 3, "criterion": "The analysis identifies the largest variance"},
    ]),
}


def _load(rows, **kw):
    with mock.patch("datasets.load_dataset", return_value=rows), \
         mock.patch.object(G, "attachment_parts",
                           return_value=([{"type": "text", "text": "\n--- attachment ---\nA,B\n"}], 1, 0)):
        return G._load_gdpval_samples(**kw)


def test_loader_returns_samples_and_a_reference_map():
    samples, references = _load([_ROW])
    assert isinstance(samples, list) and isinstance(references, dict)
    assert "t1" in references


def test_loader_attaches_the_reference_files():
    samples, _ = _load([_ROW])
    content = samples[0][0][0]["content"]
    assert isinstance(content, list), "attachments must reach the model as content parts"
    assert "attachment" in content[1]["text"]
    assert samples[0][2]["attachments"] == 1
    assert samples[0][2]["attachments_rendered"] == 1


def test_reference_text_is_not_put_in_sample_metadata():
    """base.run_eval_suite merges sample metadata into the request payload sent to the model,
    so the (potentially 20 KB) reference deliverable must stay on the side channel, never in
    the per-sample metadata dict."""
    with mock.patch.object(G, "render_reference", return_value=("A,B\n1,2", None)):
        samples, references = _load([dict(_ROW, deliverable_files=["deliverable_files/a/Sample.xlsx"])])
    assert references["t1"]["text"] == "A,B\n1,2"
    meta = samples[0][2]
    assert "reference_text" not in meta and "reference" not in json.dumps(meta).lower()


def test_a_task_with_no_attachments_stays_plain_text():
    row = dict(_ROW, reference_files=[])
    samples, _ = _load([row])
    assert samples[0][0][0]["content"] == "Do the thing."


def test_gold_carries_the_structured_rubric_not_prose():
    """The pairwise judge grades against the rubric; a flattened string cannot guide it well."""
    samples, _ = _load([_ROW])
    crits = json.loads(samples[0][1])
    assert isinstance(crits, list) and crits[0]["score"] == 2


def test_loader_refuses_a_task_with_no_rubric():
    row = dict(_ROW, rubric_json="[]")
    with pytest.raises(RuntimeError, match="empty rubric"):
        _load([row])


def test_loader_refuses_a_bad_schema():
    with pytest.raises(RuntimeError, match="refusing to fabricate"):
        _load([{"prompt": "x"}])


# --------------------------------------------------------------------------- #
# the old rubric-fraction / keyword scorers are gone
# --------------------------------------------------------------------------- #
def test_the_keyword_overlap_scorer_is_deleted():
    """`_eval_gdpval` passed a criterion when 70% of its 4+ character words appeared
    anywhere in the response - it credited a model for restating the rubric."""
    assert not hasattr(G, "_eval_gdpval"), "the fake-score heuristic must not come back"


def test_the_rubric_fraction_scorer_is_replaced_by_pairwise():
    """The headline is now the canonical pairwise win-rate, not a rubric-point fraction."""
    assert not hasattr(G, "_JUDGE_PROMPT"), "the per-criterion rubric prompt is retired"
    assert hasattr(G, "_PAIRWISE_PROMPT")


# --------------------------------------------------------------------------- #
# the pairwise prompt + verdict scoring
# --------------------------------------------------------------------------- #
def test_the_pairwise_prompt_is_blind_and_warns_against_order_bias():
    p = G._PAIRWISE_PROMPT
    for tok in ("{prompt}", "{rubric}", "{a}", "{b}", "DELIVERABLE A", "DELIVERABLE B"):
        assert tok in p
    assert "order is arbitrary" in p.lower()
    # the prompt must not reveal which candidate is the model vs the expert reference
    lo = p.lower()
    for tell in ("the reference", "reference deliverable", "human expert", "the model", "candidate a is"):
        assert tell not in lo, f"pairwise prompt leaks candidate identity: {tell!r}"


def test_model_score_win_tie_loss_and_unparseable():
    # model in slot A
    assert G._model_score("a", "a") == 1.0
    assert G._model_score("b", "a") == 0.0
    assert G._model_score("tie", "a") == 0.5
    # model in slot B
    assert G._model_score("b", "b") == 1.0
    assert G._model_score("a", "b") == 0.0
    # an unparseable / unexpected winner never reaches scoring (it is a judge outage, not a tie)
    with pytest.raises(ValueError):
        G._model_score("", "a")
    with pytest.raises(ValueError):
        G._model_score("garbage", "b")


def test_task_prompt_extracts_text_from_string_or_multimodal():
    assert G._task_prompt({"messages": [{"role": "user", "content": "hello"}]}) == "hello"
    mm = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "the task"}, {"type": "image_url", "image_url": {"url": "x"}}]}]}
    assert G._task_prompt(mm) == "the task"
    assert G._task_prompt({}) == ""


# --------------------------------------------------------------------------- #
# the scorer end to end (fake judge, no network)
# --------------------------------------------------------------------------- #
_MARK = "__MODEL_DELIVERABLE__"


def _winner_by_marker(prompt: str) -> str:
    """Return the A/B slot whose deliverable contains the model marker (model 'wins')."""
    a = prompt.split("# DELIVERABLE A", 1)[1].split("# DELIVERABLE B", 1)[0]
    b = prompt.split("# DELIVERABLE B", 1)[1]
    if _MARK in a:
        return "A"
    if _MARK in b:
        return "B"
    return "tie"


def _trace(task_id="t1", response=None, rubric=None):
    return {
        "extra_payload": {"task_id": task_id},
        "gold_answer": json.dumps(rubric or [{"score": 5, "criterion": "identifies the variance"}]),
        "response_text": response if response is not None else f"My analysis {_MARK}.",
        "messages": [{"role": "user", "content": "Do the audit."}],
    }


def _score(traces, references, judge):
    """Run the async scorer with a fake judge. `judge(prompt)->winner|None`."""
    metrics = {}

    async def fake_cascade(prompt):
        w = judge(prompt)
        if w is None:
            return None, None
        return json.dumps({"winner": w, "reason": "test"}), "gemini-test"

    with mock.patch.object(G, "judge_generate_cascade", fake_cascade):
        asyncio.run(G._make_scorer("j", 4, metrics, references)(traces))
    return metrics


def test_model_wins_both_positions_gives_win_rate_one():
    traces = [_trace()]
    refs = {"t1": {"text": "The expert workbook content.", "note": None, "n_files": 1}}
    metrics = _score(traces, refs, _winner_by_marker)
    rep = metrics["gdpval_report"]
    assert traces[0]["pairwise_score"] == 1.0
    assert traces[0]["pairwise_detail"]["consistent"] is True
    assert rep["win_rate"] == 1.0 and rep["wins"] == 1 and rep["losses"] == 0
    assert rep["tasks_in_win_rate"] == 1


def test_model_loses_both_positions_gives_win_rate_zero():
    traces = [_trace()]
    refs = {"t1": {"text": "Expert content.", "note": None, "n_files": 1}}
    # judge always picks the slot WITHOUT the marker -> the reference wins
    def ref_wins(prompt):
        return "B" if _winner_by_marker(prompt) == "A" else "A"
    metrics = _score(traces, refs, ref_wins)
    assert traces[0]["pairwise_score"] == 0.0
    assert metrics["gdpval_report"]["win_rate"] == 0.0
    assert metrics["gdpval_report"]["losses"] == 1


def test_a_tie_scores_half():
    traces = [_trace()]
    refs = {"t1": {"text": "Expert content.", "note": None, "n_files": 1}}
    metrics = _score(traces, refs, lambda p: "tie")
    assert traces[0]["pairwise_score"] == 0.5
    # GDPval's win rate counts a tie ("as good as the expert"); the tie-0.5 mean is secondary.
    assert metrics["gdpval_report"]["win_rate"] == 1.0
    assert metrics["gdpval_report"]["mean_pairwise_score"] == 0.5
    assert metrics["gdpval_report"]["ties_or_split"] == 1


def test_a_task_with_no_reference_is_excluded_not_a_loss():
    traces = [_trace(task_id="t1"), _trace(task_id="t2")]
    refs = {"t1": {"text": "Expert content.", "note": None, "n_files": 1},
            "t2": {"text": None, "note": "[no reference deliverable shipped]", "n_files": 0}}
    metrics = _score(traces, refs, _winner_by_marker)
    assert traces[1]["status"] == "NO_REFERENCE" and traces[1].get("scoring_excluded") is True
    rep = metrics["gdpval_report"]
    assert rep["tasks_in_win_rate"] == 1 and rep["tasks_no_reference"] == 1
    assert rep["win_rate"] == 1.0     # the excluded task did not deflate the rate


def test_an_empty_model_deliverable_is_counted_as_a_loss():
    traces = [_trace(response="")]
    refs = {"t1": {"text": "Expert content.", "note": None, "n_files": 1}}
    metrics = _score(traces, refs, _winner_by_marker)
    assert traces[0]["pairwise_score"] == 0.0 and traces[0]["status"] == "OK"
    assert metrics["gdpval_report"]["win_rate"] == 0.0
    assert metrics["gdpval_report"]["losses"] == 1


def test_a_judge_outage_is_excluded_from_the_win_rate():
    traces = [_trace()]
    refs = {"t1": {"text": "Expert content.", "note": None, "n_files": 1}}
    metrics = _score(traces, refs, lambda p: None)   # cascade exhausted
    assert traces[0]["judge_grade"] == "JUDGE_OUTAGE"
    rep = metrics["gdpval_report"]
    assert rep["win_rate"] is None and rep["tasks_in_win_rate"] == 0
    assert rep["tasks_judge_outage"] == 1


def test_the_report_exposes_the_win_rate_breakdown():
    traces = [_trace()]
    refs = {"t1": {"text": "Expert content.", "note": None, "n_files": 1}}
    rep = _score(traces, refs, _winner_by_marker)["gdpval_report"]
    for key in ("win_rate", "tasks_in_win_rate", "wins", "ties_or_split", "losses",
                "consistent_pairs", "tasks_no_reference", "tasks_judge_outage"):
        assert key in rep, f"the report must record {key}"


# --------------------------------------------------------------------------- #
# honest reporting
# --------------------------------------------------------------------------- #
def test_the_suite_requires_a_judge_and_hard_errors_without_one():
    # The gate reads GEMINI_API_KEYS first, and `import gbench` copies GEMINI_API_KEY into it, so
    # both must be cleared for the no-key path.
    saved = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GEMINI_API_KEYS")}
    try:
        # No-skip policy: a missing judge key is missing infra -> hard-error, not a skip.
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            G.run_gdpval("m", "http://x", 1, limit=1)
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_results_are_marked_not_leaderboard_comparable():
    import inspect
    src = inspect.getsource(G.run_gdpval)
    assert 'result["leaderboard_comparable"] = False' in src


def test_the_comparability_reason_is_the_text_vs_file_limit_not_the_judge():
    """Per the gbench convention the Gemini judge is intentional, not a defect; the reason a
    gdpval run is not OpenAI's number is that a text endpoint cannot emit the file deliverable."""
    import inspect
    src = inspect.getsource(G.run_gdpval)
    assert "text endpoint" in src and ".xlsx" in src


def test_the_headline_names_how_many_tasks_the_win_rate_covers():
    import inspect
    src = inspect.getsource(G.run_gdpval)
    assert "tasks_scored" in src
    assert "tasks_no_reference" in src
    assert "not counted as losses" in src


def test_docx_fallback_recovers_files_python_docx_cannot_parse(tmp_path):
    """python-docx raises XMLSyntaxError on some real-but-nonstandard .docx (2 gdpval files,
    2026-08-20). The raw word/document.xml is still readable - the loader must fall back to it
    rather than dropping the attachment as '[could not be read]'."""
    import zipfile
    from gbench.runners.eval_suites.gdpval import render_local_file
    p = tmp_path / "d.docx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml",
                   "<w:document><w:body><w:p><w:r><w:t>Hello Contract</w:t>"
                   "</w:r></w:p></w:body></w:document>")
    text, note = render_local_file(str(p), "d.docx")
    assert note is None, f"should render, got note={note!r}"
    assert "Hello Contract" in text


# --------------------------------------------------------------------------- #
# sampling: no temperature without thinking; 1.0 (base's rule) with it
# --------------------------------------------------------------------------- #
def test_a_thinking_run_samples_at_one_and_the_reason_says_who_set_it(monkeypatch):
    from gbench.runners.eval_suites import base
    monkeypatch.delenv("GBENCH_GDPVAL_TEMPERATURE", raising=False)
    monkeypatch.setattr(base, "_RUN_KNOBS", {})
    assert base.resolve_official_sampling("gdpval", G.GDPVAL_SAMPLING, thinking=False) == (
        0.0, "default")
    assert base.resolve_official_sampling("gdpval", G.GDPVAL_SAMPLING, thinking=True) == (
        1.0, "thinking")
    seen = {}

    def fake_suite(**kw):
        seen.update(kw)
        return {"total_questions": 0, "temperature": 1.0, "temperature_source": "thinking"}

    monkeypatch.setattr(G, "gemini_required_skip", lambda *a: None)
    monkeypatch.setattr(G, "_load_gdpval_samples", lambda limit=None: ([], {}))
    monkeypatch.setattr(G, "run_eval_suite", fake_suite)
    r = G.run_gdpval("m", "http://x", 1, enable_thinking=True)
    assert seen["thinking"] is True and seen["official_sampling"] is G.GDPVAL_SAMPLING
    assert ("temperature 1.0 set by gbench's rule (1.0 with --thinking, 0.0 without)"
            in r["leaderboard_comparable_reason"])


# --------------------------------------------------------------------------- #
# coverage breakdown by sector and occupation (Issue #12)
# --------------------------------------------------------------------------- #
def test_loader_retains_sector_and_occupation_in_sample_metadata():
    row = dict(_ROW, sector="Information", occupation="Software Developers")
    samples, _ = _load([row])
    meta = samples[0][2]
    assert meta["sector"] == "Information"
    assert meta["occupation"] == "Software Developers"


@pytest.mark.parametrize("bad", [None, "", "   "])
def test_loader_missing_or_empty_sector_and_occupation_fallback_to_unknown(bad):
    row = dict(_ROW, sector=bad, occupation=bad)
    row_missing = {k: v for k, v in _ROW.items() if k not in ("sector", "occupation")}
    samples, _ = _load([row, row_missing])
    for sample in samples:
        meta = sample[2]
        assert meta["sector"] == "Unknown"
        assert meta["occupation"] == "Unknown"


def test_input_clipping_counts_use_the_scored_denominator():
    clip = [
        {"file": "a.pdf", "cut": "pdf_pages"},
        {"file": "a.pdf", "cut": "chars"},
    ]
    task = {"task_prompt": {"full": 25000, "kept": 24000}}
    other = {"reference": {"files": clip}, "rubric": {}, "deliverable": {}}
    meta = {"task_id": "one", "inputs_clipped": clip}
    traces = [
        {"pairwise_score": .75, "extra_payload": meta, "inputs_clipped": []},
        {"pairwise_score": .25, "extra_payload": meta},
        {"pairwise_score": .5, "inputs_clipped": clip,
         "judge_input_clipped": task},
        {"pairwise_score": 0, "inputs_clipped": clip,
         "judge_input_clipped": task},
        {"pairwise_score": 0, "inputs_clipped": [],
         "judge_input_clipped": task},
        {"pairwise_score": 1, "inputs_clipped": [],
         "judge_input_clipped": other},
        {"pairwise_score": 1, "judge_input_clipped": task,
         "pairwise_detail": "unavailable"},
        {"pairwise_score": 0, "pairwise_detail": {"empty_response": True}},
        {"pairwise_score": 1, "judge_grade": "JUDGE_OUTAGE"},
        {"pairwise_score": 0, "scoring_excluded": True},
        {"status": "NO_REFERENCE"},
    ]
    eligible = G._eligible_traces(traces)
    groups = G.compute_coverage(traces, eligible)["by_input_clipping"]
    assert len(eligible) == 8
    assert sum(g["scored_comparisons"] for g in groups.values()) == 8
    assert groups["file_only"] == dict(
        scored_comparisons=2, wins=1, ties=0, losses=1)
    assert groups["both"] == dict(
        scored_comparisons=2, wins=0, ties=1, losses=1)
    assert groups["judge_task_only"] == dict(
        scored_comparisons=1, wins=0, ties=0, losses=1)
    assert groups["none_recorded"] == dict(
        scored_comparisons=1, wins=1, ties=0, losses=0)
    assert groups["empty_response"] == groups["judge_task_only"]
    assert groups["missing_file_metadata"] == groups["none_recorded"]
    empty = G.compute_coverage([], [])["by_input_clipping"]
    assert all(not any(g.values()) for g in empty.values())


def test_input_clipping_counts_follow_the_scorer(monkeypatch):
    monkeypatch.setattr(G, "_MAX_JUDGE_CHARS", 40)
    traces = [_trace(), _trace(response="")]
    clip = [{"file": "source.csv", "cut": "chars"}]
    for tr in traces:
        tr["messages"][0]["content"] = "x" * 41
        tr["extra_payload"]["inputs_clipped"] = clip
    refs = {"t1": {"text": "Expert"}}
    rep = _score(traces, refs, lambda prompt: "tie")["gdpval_report"]
    groups = rep["coverage"]["by_input_clipping"]
    assert rep["tasks_with_clipped_inputs"] == 1
    assert rep["comparisons_task_prompt_clipped"] == 1
    assert rep["comparisons_in_win_rate"] == 2 and rep["win_rate"] == .5
    assert groups["both"]["ties"] == groups["empty_response"]["losses"] == 1
    for field in ("wins", "ties", "losses"):
        assert sum(g[field] for g in groups.values()) == rep[field]


def test_input_clipping_merge_when_only_the_overlap_differs(monkeypatch):
    monkeypatch.setattr(G, "_MAX_JUDGE_CHARS", 40)
    cut = [{"file": "a.csv", "cut": "chars"}]

    def shard(node):
        traces, refs = [], {}
        for i in range(2):
            task = f"t{2 * i + node}"
            refs[task] = {"text": "Expert"}
            for attempt in range(3):
                tr = _trace(task)
                tr.update(sample_key=task, global_idx=2 * i + node,
                          attempt_idx=attempt)
                tr["extra_payload"]["inputs_clipped"] = cut if i == 0 else []
                if i == node:
                    tr["messages"][0]["content"] = "x" * 41
                traces.append(tr)
        rep = _score(traces, refs, lambda prompt: "tie")["gdpval_report"]
        assert rep["tasks_with_clipped_inputs"] == 1
        assert rep["comparisons_task_prompt_clipped"] == 3
        return dict(shard=f"{node + 1}/2", sample_traces=traces,
                    gdpval_report=rep, coverage=rep["coverage"],
                    status="success", accuracy=100.0)

    # Same marginal counts. The cuts coincide only on the first shard.
    merged = G.merge_shards([shard(0), shard(1)])
    assert merged["accuracy"] == 100.0
    groups = merged["coverage"]["by_input_clipping"]
    for name in ("file_only", "judge_task_only", "both", "none_recorded"):
        assert groups[name]["scored_comparisons"] == groups[name]["ties"] == 3
    assert sum(g["scored_comparisons"] for g in groups.values()) == 12
    reports = merged["merge_unreconciled_fields"]["gdpval_report"]
    assert set(reports) == {"1/2", "2/2"}
    for label, count in (("1/2", 3), ("2/2", 0)):
        local = reports[label]["coverage"]["by_input_clipping"]
        assert local["both"]["ties"] == count


def test_compute_coverage_unknown_fallback_and_unrounded_macro_rates():
    # Missing, None, or empty sector/occupation must fall back to "Unknown",
    # even when `category` is populated on extra_payload.
    traces_unknown = [
        {"extra_payload": {"task_id": "t_none", "category": "Information",
                           "sector": None, "occupation": None},
         "status": "OK", "pairwise_score": 1.0, "pairwise_outcome": "win"},
        {"extra_payload": {"task_id": "t_empty", "category": "Manufacturing",
                           "sector": "", "occupation": "   "},
         "status": "OK", "pairwise_score": 0.0, "pairwise_outcome": "loss"},
        {"extra_payload": {"task_id": "t_missing", "category": "Retail"},
         "status": "OK", "pairwise_score": 1.0, "pairwise_outcome": "win"},
    ]
    cov_u = G.compute_coverage(traces_unknown, traces_unknown)
    assert list(cov_u["by_sector"]) == ["Unknown"]
    assert list(cov_u["by_occupation"]) == ["Unknown"]
    assert cov_u["by_sector"]["Unknown"]["scored_tasks"] == 3
    assert cov_u["by_sector"]["Unknown"]["wins"] == 2
    assert cov_u["by_sector"]["Unknown"]["losses"] == 1

    # Unrounded macro averaging avoids double-rounding drift:
    # 1/6 (0.1667), 1/6 (0.1667), 2/3 (0.6667) -> exact mean is 1/3 (33.33%),
    # whereas averaging the rounded 4-decimal rates gives 0.333367 -> 33.34%.
    def _group(tid, sec, occ, wins, total):
        return [
            {"extra_payload": {"task_id": tid, "sector": sec, "occupation": occ},
             "status": "OK",
             "pairwise_score": 1.0 if i < wins else 0.0,
             "pairwise_outcome": "win" if i < wins else "loss"}
            for i in range(total)
        ]

    traces_prec = (
        _group("t1", "S1", "OccA", 1, 6)
        + _group("t2", "S2", "OccB", 1, 6)
        + _group("t3", "S3", "OccC", 2, 3)
    )
    cov_p = G.compute_coverage(traces_prec, traces_prec)
    assert cov_p["macro_win_rate_by_occupation"] == 0.3333
    assert cov_p["macro_win_rate_by_occupation_pct"] == 33.33
    assert cov_p["macro_win_rate_by_sector"] == 0.3333
    assert cov_p["macro_win_rate_by_sector_pct"] == 33.33


def _position_aware_judge(prompt: str):
    """Judge helper that reads deliverable A and B text to return deterministic
    position-swapped verdicts (or simulate JUDGE_OUTAGE).
    """
    a = prompt.split("# DELIVERABLE A\n", 1)[1].split("\n\n# DELIVERABLE B\n", 1)[0].strip()
    b = prompt.split("# DELIVERABLE B\n", 1)[1].split("\n\nReply with ONLY", 1)[0].strip()
    if "OUTAGE" in a or "OUTAGE" in b:
        return None, "JUDGE_OUTAGE"
    if "TIE" in a or "TIE" in b:
        return json.dumps({"winner": "tie"}), "gemini-3.6-flash"
    if "WIN" in a:
        return json.dumps({"winner": "A"}), "gemini-3.6-flash"
    if "WIN" in b:
        return json.dumps({"winner": "B"}), "gemini-3.6-flash"
    if "LOSS" in a:
        return json.dumps({"winner": "B"}), "gemini-3.6-flash"
    if "LOSS" in b:
        return json.dumps({"winner": "A"}), "gemini-3.6-flash"
    return json.dumps({"winner": "tie"}), "gemini-3.6-flash"


def test_make_scorer_computes_coverage_end_to_end():
    """Execute the real _make_scorer async pipeline with unequal groups, mixed
    outcomes (win/tie/loss), no_text_rendering, JUDGE_OUTAGE, and TIMEOUT.
    """
    rubric = json.dumps([{"score": 5, "criterion": "c"}])

    def _tr(tid, sec, occ, resp, status=None):
        tr = {"extra_payload": {"task_id": tid, "sector": sec, "occupation": occ},
              "gold_answer": rubric, "response_text": resp,
              "messages": [{"role": "user", "content": f"Prompt {tid}"}]}
        if status is not None:
            tr["status"] = status
        return tr

    traces = [
        # Information: 5 starting tasks, 3 reference-eligible, 1 scored (1 win)
        _tr("t1", "Information", "Software Developers", "Answer WIN"),
        _tr("t2", "Information", "Technical Writers", "Answer WIN"),      # no_text_rendering
        _tr("t3", "Information", "Editors", "Answer WIN"),                # no_deliverable_shipped
        _tr("t4", "Information", "Software Developers", "Answer OUTAGE"), # JUDGE_OUTAGE
        _tr("t5", "Information", "Editors", None, status="TIMEOUT"),      # generation failed
        # Manufacturing: 2 starting tasks, 2 reference-eligible, 2 scored (5 comparisons)
        # Industrial Engineers: 1 win, 1 tie, 1 loss -> win_rate=2/3, wins_only=1/3
        _tr("t6", "Manufacturing", "Industrial Engineers", "Answer WIN"),
        _tr("t6", "Manufacturing", "Industrial Engineers", "Answer TIE"),
        _tr("t6", "Manufacturing", "Industrial Engineers", "Answer LOSS"),
        # Mechanical Engineers: 2 losses -> win_rate=0.0, wins_only=0.0
        _tr("t7", "Manufacturing", "Mechanical Engineers", "Answer LOSS"),
        _tr("t7", "Manufacturing", "Mechanical Engineers", "Answer LOSS"),
    ]
    refs = {
        "t1": {"text": "Expert t1", "note": None, "n_files": 1},
        "t2": {"text": None, "note": "[attachment 'Scan.pdf' has no text]", "n_files": 1},
        "t3": {"text": None, "note": "no reference deliverable", "n_files": 0},
        "t4": {"text": "Expert t4", "note": None, "n_files": 1},
        "t5": {"text": "Expert t5", "note": None, "n_files": 1},
        "t6": {"text": "Expert t6", "note": None, "n_files": 1},
        "t7": {"text": "Expert t7", "note": None, "n_files": 1},
    }

    async def fake_judge(prompt):
        return _position_aware_judge(prompt)

    metrics = {}
    with mock.patch.object(G, "judge_generate_cascade", fake_judge):
        asyncio.run(G._make_scorer(None, 2, metrics, refs)(traces))

    rep = metrics["gdpval_report"]
    cov = rep["coverage"]

    # Pooled micro-average: 3 wins+ties out of 6 scored comparisons -> 0.5
    assert rep["win_rate"] == 0.5
    assert rep["wins_only_rate"] == 0.3333

    # Overall stage counts
    assert cov["starting_tasks"] == 7
    assert cov["reference_eligible_tasks"] == 5
    assert cov["scored_tasks"] == 3

    # Information breakdown
    info = cov["by_sector"]["Information"]
    assert info["starting_tasks"] == 5
    assert info["reference_eligible_tasks"] == 3
    assert info["no_reference_tasks"] == 2
    assert info["no_reference_by_reason"] == {
        "no_deliverable_shipped": 1, "no_text_rendering": 1,
    }
    assert info["scored_tasks"] == 1
    assert info["scored_comparisons"] == 1
    assert info["attempts"] == 5
    assert info["wins"] == 1 and info["ties"] == 0 and info["losses"] == 0
    assert info["win_rate"] == 1.0 and info["wins_only_rate"] == 1.0

    # Manufacturing breakdown
    mfg = cov["by_sector"]["Manufacturing"]
    assert mfg["starting_tasks"] == 2
    assert mfg["reference_eligible_tasks"] == 2
    assert mfg["no_reference_tasks"] == 0
    assert mfg["scored_tasks"] == 2
    assert mfg["scored_comparisons"] == 5
    assert mfg["attempts"] == 5
    assert mfg["wins"] == 1 and mfg["ties"] == 1 and mfg["losses"] == 3
    assert mfg["win_rate"] == 0.4 and mfg["win_rate_pct"] == 40.0
    assert mfg["wins_only_rate"] == 0.2 and mfg["wins_only_pct"] == 20.0

    # Occupation breakdown (scored vs unscored)
    ind = cov["by_occupation"]["Industrial Engineers"]
    assert ind["win_rate"] == 0.6667 and ind["wins_only_rate"] == 0.3333
    assert cov["by_occupation"]["Mechanical Engineers"]["win_rate"] == 0.0
    assert cov["by_occupation"]["Technical Writers"]["win_rate"] is None
    assert cov["by_occupation"]["Technical Writers"]["no_reference_by_reason"] == {
        "no_deliverable_shipped": 0, "no_text_rendering": 1,
    }
    assert cov["by_occupation"]["Editors"]["win_rate"] is None

    # Macro vs pooled divergence:
    # Sector macro: (1.0 + 0.4) / 2 = 0.7 (70.0%) vs pooled 0.5 (50.0%)
    assert cov["macro_win_rate_by_sector"] == 0.7
    assert cov["macro_win_rate_by_sector_pct"] == 70.0
    # Occupation macro: (1.0 + 2/3 + 0.0) / 3 = 5/9 = 0.5556 (55.56%)
    assert cov["macro_win_rate_by_occupation"] == 0.5556
    assert cov["macro_win_rate_by_occupation_pct"] == 55.56


def test_run_gdpval_zero_scored_tasks_withholds_coverage_rates(monkeypatch):
    """When 0 tasks can be scored (NO_REFERENCE, FAILED, JUDGE_OUTAGE), win_rate is None,
    top-level macro_win_rate_by_*_pct are omitted, and no 0.0 or ZeroDivisionError occurs.
    """
    from gbench.runners.eval_suites import base

    rubric = json.dumps([{"score": 5, "criterion": "c"}])
    samples = [
        ([{"role": "user", "content": "P1"}], rubric,
         {"task_id": "t1", "sector": "Information", "occupation": "Writers", "category": "Writers"}),
        ([{"role": "user", "content": "P2"}], rubric,
         {"task_id": "t2", "sector": "Information", "occupation": "Editors", "category": "Editors"}),
        ([{"role": "user", "content": "P3"}], rubric,
         {"task_id": "t3", "sector": "Manufacturing", "occupation": "Engineers",
          "category": "Engineers"}),
        ([{"role": "user", "content": "P4"}], rubric,
         {"task_id": "t4", "sector": "Manufacturing", "occupation": "Chemists",
          "category": "Chemists"}),
    ]
    refs = {
        "t1": {"text": None, "note": "no deliverable shipped", "n_files": 0},
        "t2": {"text": None, "note": "scan pdf without text", "n_files": 1},
        "t3": {"text": "Expert t3", "note": None, "n_files": 1},
        "t4": {"text": "Expert t4", "note": None, "n_files": 1},
    }

    async def fake_send(**kw):
        prompt = kw["messages"][0]["content"]
        if prompt == "P3":
            return base.Reply(text=None, tool_calls=None, error="HTTP 500")
        return base.Reply(text="Answer OUTAGE", tool_calls=None, finish_reason="stop")

    async def fake_judge(prompt):
        return _position_aware_judge(prompt)

    monkeypatch.setattr(G, "gemini_required_skip", lambda *a: None)
    monkeypatch.setattr(G, "_load_gdpval_samples", lambda limit=None: (samples, refs))
    monkeypatch.setattr(base, "_send_single_request", fake_send)
    monkeypatch.setattr(G, "judge_generate_cascade", fake_judge)

    res = G.run_gdpval("test-model", "http://127.0.0.1:8000/v1", 1, attempt_count=1)

    assert res["accuracy"] is None
    assert res["status"] == "failed"
    assert res["accuracy_withheld_reason"]
    assert "macro_win_rate_by_sector_pct" not in res
    assert "macro_win_rate_by_occupation_pct" not in res

    cov = res["coverage"]
    assert cov["starting_tasks"] == 4
    assert cov["reference_eligible_tasks"] == 2
    assert cov["scored_tasks"] == 0
    assert cov["macro_win_rate_by_sector"] is None
    assert cov["macro_win_rate_by_sector_pct"] is None
    assert cov["macro_win_rate_by_occupation"] is None
    assert cov["macro_win_rate_by_occupation_pct"] is None
    for cell in list(cov["by_sector"].values()) + list(cov["by_occupation"].values()):
        assert cell["win_rate"] is None
        assert cell["win_rate_pct"] is None
        assert cell["wins_only_rate"] is None
        assert cell["wins_only_pct"] is None


def test_run_gdpval_full_pipeline_coverage_reporting(monkeypatch):
    """Execute the full run_gdpval suite through base.run_eval_suite without mocking
    _make_scorer, ensuring unequal groups produce divergent pooled vs macro rates.
    """
    from gbench.runners.eval_suites import base

    rubric = json.dumps([{"score": 5, "criterion": "c"}])
    samples = [
        ([{"role": "user", "content": "Prompt t1"}], rubric,
         {"task_id": "t1", "sector": "Information", "occupation": "Software Developers",
          "category": "Software Developers"}),
        ([{"role": "user", "content": "Prompt t2"}], rubric,
         {"task_id": "t2", "sector": "Information", "occupation": "Technical Writers",
          "category": "Technical Writers"}),
        ([{"role": "user", "content": "Prompt t3"}], rubric,
         {"task_id": "t3", "sector": "Manufacturing", "occupation": "Mechanical Engineers",
          "category": "Mechanical Engineers"}),
        ([{"role": "user", "content": "Prompt t4"}], rubric,
         {"task_id": "t4", "sector": "Manufacturing", "occupation": "Industrial Engineers",
          "category": "Industrial Engineers"}),
    ]
    refs = {
        "t1": {"text": "Expert t1", "note": None, "n_files": 1},
        "t2": {"text": None, "note": "no deliverable shipped", "n_files": 0},
        "t3": {"text": "Expert t3", "note": None, "n_files": 1},
        "t4": {"text": "Expert t4", "note": None, "n_files": 1},
    }

    async def fake_send(**kw):
        prompt = kw["messages"][0]["content"]
        # t1 wins; t3 wins; t4 loses -> Information 1/1 (100%), Manufacturing 1/2 (50%)
        text = "Answer LOSS" if prompt == "Prompt t4" else "Answer WIN"
        return base.Reply(text=text, tool_calls=None, finish_reason="stop")

    async def fake_judge(prompt):
        return _position_aware_judge(prompt)

    monkeypatch.setattr(G, "gemini_required_skip", lambda *a: None)
    monkeypatch.setattr(G, "_load_gdpval_samples", lambda limit=None: (samples, refs))
    monkeypatch.setattr(base, "_send_single_request", fake_send)
    monkeypatch.setattr(G, "judge_generate_cascade", fake_judge)

    res = G.run_gdpval("test-model", "http://127.0.0.1:8000/v1", 1, attempt_count=1)

    # Pooled: 2/3 = 66.67%; Sector macro: (100% + 50%) / 2 = 75.0%
    assert res["accuracy"] == 66.67
    assert res["macro_win_rate_by_sector_pct"] == 75.0
    # Occupation macro: (100% + 100% + 0%) / 3 = 66.67%
    assert res["macro_win_rate_by_occupation_pct"] == 66.67

    cov = res["coverage"]
    assert cov["starting_tasks"] == 4
    assert cov["reference_eligible_tasks"] == 3
    assert cov["scored_tasks"] == 3
    assert cov["by_sector"]["Information"]["no_reference_tasks"] == 1
    assert cov["by_sector"]["Manufacturing"]["scored_tasks"] == 2
    assert "Coverage breakdown by sector and occupation" in res["scoring_note"]


def test_merge_shards_recomputes_coverage_and_macro_rates():
    """merge_shards recomputes coverage and macro win rates over the union of traces,
    even when shards happen to agree on the rounded shard-level macro percentage.
    """
    from gbench.merge import merge_suite

    def _trace(tid, idx, sec, occ, ok=True, status="OK", no_ref_reason=None,
               judge_grade=None):
        tr = {
            "sample_key": f"sha256:{tid}-{idx}",
            "global_idx": idx,
            "attempt_idx": 0,
            "category": occ,
            "extra_payload": {"task_id": tid, "sector": sec, "occupation": occ},
            "status": status,
        }
        if no_ref_reason:
            tr["no_reference_reason"] = no_ref_reason
            tr["scoring_excluded"] = True
            tr["is_correct"] = False
        elif judge_grade == "JUDGE_OUTAGE":
            tr["judge_grade"] = "JUDGE_OUTAGE"
            tr["is_correct"] = False
        else:
            tr["pairwise_score"] = 1.0 if ok else 0.0
            tr["pairwise_outcome"] = "win" if ok else "loss"
            tr["is_correct"] = ok
        return tr

    # Shard 1: Info 1/1 (100%), Mfg 0/2 (0%) -> shard macro = 50.0%
    s1_traces = (
        [_trace("t_info_1", 0, "Information", "Software Developers", ok=True)]
        + [_trace(f"t_mfg_1_{i}", 1 + i, "Manufacturing", "Industrial Engineers", ok=False)
           for i in range(2)]
        + [_trace("t_noref", 3, "Information", "Technical Writers",
                  status="NO_REFERENCE", no_ref_reason="no_text_rendering")]
    )
    # Shard 2: Info 1/9 (11.11%), Mfg 8/9 (88.89%) -> shard macro = 50.0%
    s2_traces = (
        [_trace(f"t_info_2_{i}", 10 + i, "Information", "Software Developers", ok=(i == 0))
         for i in range(9)]
        + [_trace(f"t_mfg_2_{i}", 20 + i, "Manufacturing", "Industrial Engineers", ok=(i < 8))
           for i in range(9)]
        + [_trace("t_outage", 30, "Manufacturing", "Industrial Engineers",
                  judge_grade="JUDGE_OUTAGE")]
    )

    def _make_shard(shard_label, traces):
        scored = [t for t in traces if t.get("pairwise_score") is not None]
        correct = sum(1 for t in scored if t["is_correct"])
        cov = G.compute_coverage(traces, scored)
        return {
            "eval_name": "gdpval",
            "shard": shard_label,
            "status": "success",
            "accuracy": round(correct / len(scored) * 100.0, 2) if scored else None,
            "sample_traces": traces,
            "coverage": cov,
            "macro_win_rate_by_sector_pct": cov["macro_win_rate_by_sector_pct"],
            "macro_win_rate_by_occupation_pct": cov["macro_win_rate_by_occupation_pct"],
            "gdpval_report": {"coverage": cov},
        }

    s1_traces[0]["inputs_clipped"] = [{"file": "x.csv", "cut": "chars"}]
    s2_traces[0]["inputs_clipped"] = []
    cut = {"full": 25000, "kept": 24000}
    s2_traces[0]["judge_input_clipped"] = {"task_prompt": cut}
    s1 = _make_shard("1/2", s1_traces)
    s2 = _make_shard("2/2", s2_traces)
    assert s1["macro_win_rate_by_sector_pct"] == 50.0
    assert s2["macro_win_rate_by_sector_pct"] == 50.0

    merged = merge_suite("gdpval", [s1, s2])
    # Union: 10/21 wins -> 47.62%; Info 2/10 (0.2), Mfg 8/11 (0.72727...) -> macro 46.36%
    assert merged["accuracy"] == 47.62
    assert merged["macro_win_rate_by_sector_pct"] == 46.36
    assert merged["macro_win_rate_by_occupation_pct"] == 46.36
    assert "coverage" in merged
    cov = merged["coverage"]
    groups = cov["by_input_clipping"]
    assert groups["file_only"]["wins"] == 1
    assert groups["judge_task_only"]["wins"] == 1
    assert groups["missing_file_metadata"]["scored_comparisons"] == 19
    assert cov["starting_tasks"] == 23
    assert cov["reference_eligible_tasks"] == 22
    assert cov["scored_tasks"] == 21
    assert cov["by_sector"]["Information"]["no_reference_by_reason"]["no_text_rendering"] == 1
    assert "coverage" not in (merged.get("merge_unreconciled_fields") or {})
    assert "macro_win_rate_by_sector_pct" not in (merged.get("merge_unreconciled_fields") or {})
    assert "macro_win_rate_by_occupation_pct" not in (
        merged.get("merge_unreconciled_fields") or {}
    )

    # Merging shards with 0 scored tasks omits macro_win_rate_by_*_pct
    empty_s1 = _make_shard("1/2", [
        _trace("t_e1", 0, "Information", "Writers",
               status="NO_REFERENCE", no_ref_reason="no_deliverable_shipped")
    ])
    empty_s2 = _make_shard("2/2", [
        _trace("t_e2", 1, "Manufacturing", "Engineers", judge_grade="JUDGE_OUTAGE")
    ])
    merged_empty = G.merge_shards([empty_s1, empty_s2])
    assert merged_empty["accuracy"] is None
    assert merged_empty["coverage"]["scored_tasks"] == 0
    assert "macro_win_rate_by_sector_pct" not in merged_empty
    assert "macro_win_rate_by_occupation_pct" not in merged_empty


