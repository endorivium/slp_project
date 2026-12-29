"""Tests with artificial data only; PARLO is never touched."""
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest

from conftest import load_notebook

matplotlib.use("Agg")
features = load_notebook("1_textfeature_extraction")
training = load_notebook("3_training")
clean_transcript, find_files = features.clean_transcript, features.find_files
TASKS, VARIANTS, FoldRunner = training.TASKS, training.VARIANTS, training.FoldRunner

CLASSES = ["HC", "MCI", "AD"]


@pytest.fixture
def cfg():
    c = training.load_config()
    c["data"]["classes"] = {k: k for k in CLASSES}
    return c


def make_tables(n=20, signal=1.5):
    """n participants per class; participant 000 has no speech, 001 only one task."""
    rng, speech, text = np.random.default_rng(0), [], []
    words = [f"wort{i}" for i in range(40)]
    for i in range(3 * n):
        pid, k = f"{i:03d}", i % 3
        for t, task in enumerate(TASKS):
            if pid == "001" and t:
                continue
            if pid != "000":
                for _ in range(4):
                    x = rng.normal(size=6)
                    x[0] += signal * k
                    speech.append({"participant": pid, "label": CLASSES[k], "task": task,
                                   "recording": 10 * i + t, "duration": rng.uniform(1, 10),
                                   **{f"f{j}": v for j, v in enumerate(x)}})
            doc = " ".join(list(rng.choice(words, 25)) + [f"klasse{k}"] * (rng.random() < signal))
            text.append({"participant": pid, "label": CLASSES[k], "task": task,
                         **dict.fromkeys(["base", "lem", "stop", "lem_stop"], doc),
                         "pos": " ".join(rng.choice(["DET", "NOUN", "VERB"], 10)),
                         "ud": "VERB>nsubj>NOUN ROOT>root>VERB"})
    tables = {"speech": pd.DataFrame(speech), "text": pd.DataFrame(text)}
    labels = pd.Series({f"{i:03d}": CLASSES[i % 3] for i in range(3 * n)})
    folds = pd.Series({f"{i:03d}": (i // 3) % 4 for i in range(3 * n)})
    return tables, labels, folds


def test_clean_transcript():
    raw = ("A: Was sehen Sie? #00:00:03-1#\n"
           "B: Ähm (...) ein HAUS (4) und/ (lacht) ein (Baum?) // ja (unv., mit Ski) mhm (bejahend)\n"
           "noch ein Satz. [00:01:07]\n"
           "A: Danke.\n")
    assert clean_transcript(raw, "B") == "Ähm ein HAUS und ein Baum ja mhm noch ein Satz."
    assert clean_transcript(raw, "B", keep_pauses=True).count("pausemarker") == 2
    assert clean_transcript("Hund, Katze (.) Maus") == "Hund, Katze Maus"
    assert clean_transcript("A: Hund, Katze") == "Hund, Katze"   # monologue


def test_chat_transcript():
    raw = ("@UTF8\n@Begin\n@Languages:\tdeu\n@Participants:\tPAR Participant, INV Investigator\n"
           "@ID:\tdeu|PARLO|PAR|70;|female|patient_ad||Participant|||\n"
           "*INV:\twas sehen Sie ? \x150_1500\x15\n"
           "*PAR:\t&-ähm (..) <ein Mann> [/] ein Mann \x151500_2500\x15 geht &=lacht (1.5) mit\n"
           "\tdem Hun(d) [* p] xxx &+wa Wald@l . \x152500_4000\x15\n"
           "%wor:\tähm \x151500_1600\x15 geheim .\n"
           "%mor:\tnoun|geheim\n"
           "*INV:\tmhm .\n"
           "*PAR:\tund ei:ne Haus+tür &*INV:ja +...\n@End\n")
    expected = "ähm ein Mann ein Mann geht mit dem Hund Wald . und eine Haustür ."
    assert clean_transcript(raw) == expected
    assert clean_transcript(raw.replace("\n", "\r\n")) == expected
    assert clean_transcript(raw, keep_pauses=True).count("pausemarker") == 2
    assert clean_transcript("@UTF8\n@Begin\n@ID:\tdeu|patient_ad\n@End\n") == ""


def test_find_files(cfg, tmp_path):
    cfg["data"]["transcripts_excel"] = None
    names = {"pictdes": "pictdesc", "animal": "aninam", "pictrecall": "pictre", "recall": "store"}
    for c, pid in zip(CLASSES, (887, 12, 1003)):
        (tmp_path / c / "sub").mkdir(parents=True)
        for name in (*names, "reading", "pataka"):
            (tmp_path / c / "sub" / f"{pid}_{name}.wav").touch()
            (tmp_path / c / f"{pid}_{name}.cha").touch()
    files = find_files(cfg, tmp_path)
    assert len(files) == 3 * 4 * 2
    assert set(files.participant) == {"887", "12", "1003"}
    for row in files.itertuples():
        name = row.path.replace("\\", "/").split("/")[-1].split("_")[1].split(".")[0]
        assert row.task == names[name]
    (tmp_path / "HC" / "1003_recall.char").touch()
    with pytest.raises(SystemExit):   # same person in two classes
        find_files(cfg, tmp_path)


CHAT_TEXT = "@Begin\n@ID:\tdeu|geheim\n*INV:\tbitte .\n*PAR:\tein Hund \x15100_200\x15 bellt .\n%wor:\tgeheim\n@End"


@pytest.mark.parametrize("layout", ["file", "long", "wide", "sheets", "configured", "utterances", "target"])
def test_excel(cfg, tmp_path, layout):
    cfg["data"]["excel_columns"] = None   # independent of the current config.yaml
    names = ["pictdes", "animal", "pictrecall", "recall", "pataka"]
    people = {887: "HC", 12: "MCI", 1003: "AD", 5: None}   # 5 has no recording
    files = pd.DataFrame([(str(p), c, "store", "audio", "") for p, c in people.items() if c],
                         columns=["participant", "label", "task", "kind", "path"])
    long = pd.DataFrame([(p, n, 70, CHAT_TEXT.replace("\x15", "_x0015_")) for p in people for n in names],
                        columns=["Patient_ID", "Task", "Age", "Transcript"])
    sheets = {"Sheet1": long}
    if layout == "file":
        name = long["Patient_ID"].astype(str) + "_" + long["Task"] + ".cha"
        sheets = {"Sheet1": pd.DataFrame({"Datei": name, "Inhalt": long["Transcript"]})}
    elif layout == "wide":
        sheets = {"Sheet1": long.pivot(index="Patient_ID", columns="Task", values="Transcript").reset_index()}
    elif layout == "sheets":
        sheets = {n: g.drop(columns="Task") for n, g in long.groupby("Task")}
    elif layout == "configured":
        sheets = {"Sheet1": long.rename(columns={"Patient_ID": "x", "Task": "y"}).assign(notes="n" * 999)}
        cfg["data"]["excel_columns"] = {"participant": "x", "task": "y", "text": "Transcript"}
    elif layout == "target":   # most rows belong to tasks that are not used
        rows = [(f"{p}_{n}", CHAT_TEXT.replace("\x15", "_x0015_"), "det|noun " * 99) for p in people
                for n in names + [f"other{i}" for i in "abcdefgh"]]
        sheets = {"Sheet1": pd.DataFrame(rows, columns=["target", "!PAR", "!UD"])}
        cfg["data"]["excel_columns"] = {"file": "target", "text": "!PAR"}
    elif layout == "utterances":
        sheets = {"Sheet1": pd.concat([long.assign(Transcript="*INV: bitte ."),
                                       long.assign(Transcript="*PAR: ein Hund bellt .")])}
    path = cfg["data"]["transcripts_excel"] = tmp_path / "t.xlsx"
    with pd.ExcelWriter(path) as writer:
        for name, sheet in sheets.items():
            sheet.to_excel(writer, sheet_name=name, index=False)
    out = features.load_transcripts(cfg, files)
    assert len(out) == 3 * 4 and set(out.task) == set(TASKS)
    assert dict(zip(out.participant, out.label)) == {"887": "HC", "12": "MCI", "1003": "AD"}
    assert {clean_transcript(raw) for raw in out.raw} == {"ein Hund bellt ."}


def test_unknown_excel_layout(cfg, tmp_path):
    cfg["data"]["excel_columns"] = None
    cfg["data"]["transcripts_excel"] = tmp_path / "t.xlsx"
    pd.DataFrame({"foo": ["a"], "bar": ["b"]}).to_excel(tmp_path / "t.xlsx", index=False)
    files = pd.DataFrame({"participant": ["1"], "label": ["HC"], "kind": ["audio"]})
    with pytest.raises(SystemExit, match="foo"):
        features.load_transcripts(cfg, files)


@pytest.mark.parametrize("codes", [{c: c for c in CLASSES}, {"HC": 0, "MCI": 1, "AD": 2}])
def test_excel_without_patient_numbers(cfg, tmp_path, codes, capsys):
    """Shuffled rows (target, !PAR, !UD) get their patient number from the .cha files."""
    rng = np.random.default_rng(0)
    vocabulary = ["".join(rng.choice(list("abcdefghiklmnoprstu"), 6)) for _ in range(300)]
    rows, truth = [], {}
    for i in range(30):
        label = CLASSES[i % 3]
        for name, task in (("pictdes", "pictdesc"), ("animal", "aninam")):
            words = list(rng.choice(vocabulary, 30))
            if name == "animal" and i in (0, 3):
                words = ["hund", "katze", "maus"]   # the same text twice: ambiguous
            (tmp_path / label).mkdir(exist_ok=True)
            (tmp_path / label / f"{i + 1}_{name}.wav").touch()
            (tmp_path / label / f"{i + 1}_{name}.cha").write_text(
                f"@Begin\n*INV:\tbitte .\n*PAR:\t&-ähm {' '.join(words)} (..) .\n@End", encoding="utf-8")
            rows.append((codes[label], " ".join(words), f"ud{i}{name}"))   # cleaned differently
            truth[f"ud{i}{name}"] = (str(i + 1), label, task)
    table = pd.DataFrame(rows, columns=["target", "!PAR", "!UD"]).astype({"target": object})
    table.loc[4, "target"] = None                 # "No label found": folder is used
    table.loc[8, "target"] = codes["HC"]          # wrong target (MCI folder): left out
    table = pd.concat([table, pd.DataFrame({"target": [codes["AD"]], "!PAR": ["ganz anderer text"], "!UD": ["x"]})])
    path = cfg["data"]["transcripts_excel"] = tmp_path / "t.xlsx"
    table.sample(frac=1, random_state=1).to_excel(path, index=False)
    cfg["data"]["excel_columns"] = {"file": None, "text": "!PAR", "ud": "!UD", "target": "target"}
    out = features.load_transcripts(cfg, find_files(cfg, tmp_path))
    assert len(out) == 60 - 2 - 1
    for r in out.itertuples():
        assert truth[r.ud] == (r.participant, r.label, r.task)
    assert "58 of 61 rows matched" in capsys.readouterr().out


def test_load_speech(cfg, tmp_path):
    names = ["HC/887_pictdes.wav", "HC/887_pictdes.wav", "AD/12_animal.wav", "AD/12_boston.wav"]
    pd.DataFrame({"file": names, "label": ["HC", "HC", "AD", "AD"], "segment": [0, 1, 0, 0],
                  "start_s": 0., "end_s": 3., "duration_s": [0.6, 9., 5., 5.], "gap_before_s": 1.,
                  "F0": [1., 2., 3., 4.]}).to_csv(tmp_path / "s.csv", index=False)
    cfg["audio"]["segments_csv"] = tmp_path / "s.csv"
    speech = training.load_speech(cfg)
    assert list(speech.columns) == ["participant", "label", "task", "recording", "duration", "F0"]
    assert speech.participant.tolist() == ["887", "887", "12"] and speech.recording.nunique() == 2
    assert speech.label.tolist() == ["HC", "HC", "AD"]
    assert training.removed_by_quantile(speech).loc["pictdesc", "segments"] == 2
    cfg["audio"]["segments_csv"] = tmp_path / "missing.csv"
    with pytest.raises(SystemExit, match="2_audioft_extraction"):
        training.load_speech(cfg)


def test_same_participant_ids_in_both_notebooks(cfg):
    for name in ("HC/887_pictdes.wav", "0887_Pict_Recall.cha", "a/b/12_animal.mp3", "5_pataka.wav"):
        assert training.parse_name(name, cfg) == features.parse_name(name, cfg)


def test_chat_in_one_line():
    assert clean_transcript("*INV: bitte . *PAR: ein Hund . %wor: geheim . *INV: ja .") == "ein Hund ."


def _word(text, upos, head, deprel, lemma=None):
    return SimpleNamespace(text=text, upos=upos, head=head, deprel=deprel, lemma=lemma or text.lower())


def test_text_variants_pos_and_ud():
    """'Der Hund bellt zum Mond.' as Stanza would parse it ('zum' = 'zu' + 'dem')."""
    words = [_word("Der", "DET", 2, "det", "der"), _word("Hund", "NOUN", 3, "nsubj"),
             _word("bellt", "VERB", 0, "root", "bellen"), _word("zu", "ADP", 6, "case"),
             _word("dem", "DET", 6, "det", "der"), _word("Mond", "NOUN", 3, "obl"),
             _word(".", "PUNCT", 3, "punct")]
    tokens = [SimpleNamespace(text=w.text, words=[w]) for w in words[:3]]
    tokens += [SimpleNamespace(text="zum", words=words[3:5])]
    tokens += [SimpleNamespace(text=w.text, words=[w]) for w in words[5:]]
    doc = SimpleNamespace(sentences=[SimpleNamespace(tokens=tokens, words=words)])
    out = features.text_variants(doc, stop={"der", "zum", "zu", "dem"})
    assert out["base"] == "der hund bellt zum mond"
    assert out["stop"] == "hund bellt mond"
    assert out["lem"] == "der hund bellen zu der mond"
    assert out["pos"] == "DET NOUN VERB ADP DET NOUN"
    assert out["ud"].split() == ["NOUN>det>DET", "VERB>nsubj>NOUN", "ROOT>root>VERB",
                                 "NOUN>case>ADP", "NOUN>det>DET", "VERB>obl>NOUN"]


def test_suffix_and_pos_blocks(cfg):
    assert training.suffixes("die katzen und ein hund laufen") == ["zen", "und", "fen"]
    tables, labels, _ = make_tables()
    encoder = training.TextEncoder(cfg, "base").fit(tables["text"])
    blocks = {name.split(":")[0] for name in encoder.names}
    assert blocks == {"unigram", "bigram", "char4", "suffix3", "pos_bigram", "ud"}
    assert "pos_bigram:DET NOUN" in encoder.names and "suffix3:rt1" in encoder.names
    X, _ = encoder.transform(tables["text"])
    assert X.shape[1] == len(encoder.names)
    with pytest.raises(SystemExit, match="pos"):   # cache/text.pkl from before the change
        training.TextEncoder(cfg, "base").fit(tables["text"].drop(columns="pos"))


def test_weights_and_voting():
    rows = pd.DataFrame({"participant": list("aaab"), "recording": [1, 1, 2, 3]})
    w = training.balanced_weights(np.array([0, 0, 0, 1]), rows)
    assert w[:3].sum() == pytest.approx(w[3])
    assert training.soft_vote(np.array([[0.], [1.], [1.], [.3]]), rows).loc["a", 0] == .75


def test_shortest_segments_are_dropped(cfg):
    df = make_tables()[0]["speech"]
    encoder = training.SpeechEncoder(cfg).fit(df)
    X, rows = encoder.transform(df)
    assert 0.85 * len(df) < len(X) < len(df)
    assert set(rows.recording) == set(df.recording)
    assert not {"duration", "label", "recording"} & set(encoder.names)


def test_shap_adds_up_to_probabilities(cfg):
    tables, labels, folds = make_tables()
    runner = FoldRunner(cfg, tables, labels, folds.index[folds == 0], do_tune=False)
    for modality in ("speech", "text"):
        model = runner.fit(modality)
        X, _ = model.encoder.transform(runner.test[modality])
        phi, base = training.margin_shap(model, X)
        p = model.clf.predict_proba(X)
        np.testing.assert_allclose(training._softmax(base + phi.sum(2)), p, atol=1e-4)
        np.testing.assert_allclose(training.probability_shap(phi, base).sum(2), p - training._softmax(base), atol=1e-4)
    models = {m: runner.fit(m) for m in ("speech", "text")}
    table = training.fused_importance(models, {m: models[m].encoder.transform(runner.test[m]) for m in models})
    assert table.loc["speech"].mean(axis=1).idxmax() == "f0"


def test_no_test_data_in_training(cfg):
    tables, labels, folds = make_tables()
    test_ids = folds.index[folds == 0]
    tables["text"].loc[tables["text"].participant.isin(test_ids), "base"] += " geheim geheim"
    runner = FoldRunner(cfg, tables, labels, test_ids, do_tune=False)
    assert not runner.labels.index.isin(test_ids).any()
    for modality in ("speech", "text"):
        model = runner.fit(modality)
        assert not set(model.train[1].participant) & set(test_ids)
    assert not any("gehe" in name for name in model.names)


def _cross_validate(cfg, tables, labels, folds, variants, tune=False, chain=False):
    parts = [training.run_fold(f, variants, cfg, tables, labels, folds, tune, 2, chain)
             for f in range(4)]
    out = tuple(pd.concat(p) for p in zip(*parts))
    return out if chain else out[:3]


def test_all_variants_and_report(cfg, tmp_path):
    tables, labels, folds = make_tables()
    pred, importance, params = _cross_validate(cfg, tables, labels, folds, VARIANTS)
    prob = pred[[f"p_{c}" for c in CLASSES]].sum(axis=1)
    np.testing.assert_allclose(prob, 1, atol=1e-5)
    fusion = pred[pred.system == "fusion"].groupby("variant").participant.nunique()
    assert (fusion.drop(["model_aninam", "model_pictre", "model_store"]) == 60).all()
    assert fusion["model_store"] == 59   # one participant has no story recall
    assert not pred.duplicated(["variant", "system", "participant"]).any()
    summary = training.write_report(pred, importance, params, CLASSES, tmp_path, 0)
    assert set(summary.variant) == set(VARIANTS)
    scores = summary.set_index(["variant", "system"])["uar"]
    assert scores["baseline", "fusion"] > 0.8
    assert (tmp_path / "shap_shap_full.png").exists()
    saved = pd.read_csv(tmp_path / "hyperparameters.csv")
    assert not saved.duplicated(["fold", "modality", "task", "text_variant", "classes"]).any()
    assert set(saved.fold) == {0, 1, 2, 3} and saved["max_depth"].notna().all()


def test_task_without_transcripts(cfg):
    tables, labels, folds = make_tables()
    tables["text"] = tables["text"][tables["text"].task == "pictdesc"]
    variants = training.possible_variants(VARIANTS, tables)
    assert {v for v in VARIANTS if v not in variants} == {"model_aninam", "model_pictre", "model_store"}
    pred, _, _ = _cross_validate(cfg, tables, labels, folds, ["model_pictdesc", "models_per_task"])
    assert pred[pred.system == "fusion"].groupby("variant").participant.nunique().eq(60).all()


def test_chance_level_without_signal(cfg):
    tables, labels, folds = make_tables(n=40, signal=0)
    pred, _, _ = _cross_validate(cfg, tables, labels, folds, ["baseline", "shap_full", "incremental_mci"])
    fusion = pred[pred.system == "fusion"]
    accuracy = (fusion.label == fusion.prediction).groupby(fusion.variant).mean()
    assert accuracy.between(0.15, 0.52).all(), accuracy


def test_variants_are_setups(cfg):
    """The fixed variants are the old systems, written as Setups."""
    tables, labels, folds = make_tables()
    runner = FoldRunner(cfg, tables, labels, folds.index[folds == 0], do_tune=False)
    baseline = runner.run("baseline")
    by_hand = [runner.predict(runner.fit(m), m) for m in training.MODALITIES]
    pd.testing.assert_frame_equal(baseline["fusion"][0], training.late_fusion(by_hand))
    cascade = runner.run("incremental_mci")["fusion"][0]
    assert list(cascade.columns) == CLASSES
    np.testing.assert_allclose(cascade.sum(axis=1), 1, atol=1e-5)


def test_shap_selection_in_cascade(cfg):
    """Two-class models (cascade stages) give 2-D SHAP output; it must still add up."""
    tables, labels, folds = make_tables()
    runner = FoldRunner(cfg, tables, labels, folds.index[folds == 0], do_tune=False)
    stage = (("MCI", ("MCI",)), ("rest", ("HC", "AD")))
    for modality in ("speech", "text"):
        model = runner.fit(modality, groups=stage)
        X, _ = model.encoder.transform(runner.test[modality])
        phi, base = training.margin_shap(model, X)
        assert phi.shape[1] == 2
        np.testing.assert_allclose(training._softmax(base + phi.sum(2)),
                                   model.clf.predict_proba(X), atol=1e-4)
    for select in ("granular", "full"):
        for tasks in ("pooled", "per_task"):
            prob = runner.run_setup(training.Setup(select=select, tasks=tasks, classes="mci"))
            np.testing.assert_allclose(prob["fusion"][0].sum(axis=1), 1, atol=1e-5)


def test_chain(cfg, tmp_path):
    """Text signal only in the lemmas: step 1 must find it on the training participants."""
    tables, labels, folds = make_tables()
    text = tables["text"]
    for column in ("base", "stop", "lem_stop"):
        text[column] = text[column].str.replace(r" ?klasse\d", "", regex=True)
    speech = tables["speech"]   # no speech signal, otherwise every option would be perfect
    speech["f0"] = np.random.default_rng(1).permutation(speech["f0"].to_numpy())
    pred, importance, params, chain = _cross_validate(cfg, tables, labels, folds, [], chain=True)
    assert len(chain) == 4 * sum(len(o) for o in training.STEPS.values())
    assert chain.groupby(["fold", "step"]).chosen.sum().eq(1).all()
    assert chain[chain.step == "text"].query("chosen").option.eq("lem").sum() >= 3
    selected = pred[(pred.variant == "selected") & (pred.system == "fusion")]
    assert selected.participant.nunique() == 60 and not selected.participant.duplicated().any()
    tables_ = training.chain_tables(chain, pred, CLASSES)
    assert list(tables_) == list(training.STEPS)
    assert tables_["text"].loc["lem", "chosen in"].endswith("/ 4 folds")
    paths = training.chain_paths(chain, pred, CLASSES)
    assert list(paths.index) == [0, 1, 2, 3] and paths["outer_uar"].notna().all()
    training.write_report(pred, importance, params, CLASSES, tmp_path, 0, chain)
    assert (tmp_path / "chain.csv").exists() and (tmp_path / "chain_paths.csv").exists()


def test_chain_never_sees_test_participants(cfg, monkeypatch):
    tables, labels, folds = make_tables()
    test_ids = set(folds.index[folds == 0])
    seen = []
    original = training.FoldRunner.__init__

    def spy(self, cfg, tables, labels, test_ids, *args, **kw):
        original(self, cfg, tables, labels, test_ids, *args, **kw)
        seen.append(self)

    monkeypatch.setattr(training.FoldRunner, "__init__", spy)
    outer = training.FoldRunner(cfg, tables, labels, list(test_ids), do_tune=False)
    training.run_chain(outer)
    for inner in seen[1:]:
        people = set(inner.labels.index) | {p for t in (*inner.train.values(), *inner.test.values())
                                             for p in t.participant}
        assert not people & test_ids


def test_tuning(cfg):
    tables, labels, folds = make_tables()
    runner = FoldRunner(cfg, tables, labels, folds.index[folds == 0], n_jobs=2)
    params = runner.fit("speech").params
    assert params["max_depth"] in cfg["xgboost"]["grid"]["max_depth"]


def test_several_seeds_have_their_own_folds(cfg, tmp_path):
    """The loop of the Run cell with two seeds: own folds, own reports, one summary."""
    tables, labels, _ = make_tables()
    cfg["results_dir"], cfg["cv"]["folds"], cfg["cv"]["folds_file"] = tmp_path, 4, None
    summaries, chains, everything = {}, [], []
    splits = {}
    for seed in (1, 2):
        cfg["seed"] = seed
        folds = training.load_folds(cfg, labels)
        splits[seed] = folds
        assert (tmp_path / f"folds_seed{seed}.csv").exists()
        assert training.load_folds(cfg, labels).equals(folds)   # reused, not drawn again
        parts = [training.run_fold(f, ["baseline"], cfg, tables, labels, folds, False, 2, True)
                 for f in sorted(folds.unique())]
        pred, imp, params, chain = (pd.concat(p) for p in zip(*parts))
        summaries[seed] = training.write_report(pred, imp, params, CLASSES,
                                                tmp_path / f"seed_{seed}", seed, chain)
        chains.append(chain.assign(fold=f"{seed}/" + chain["fold"].astype(str)))
        everything.append(pred.assign(fold=f"{seed}/" + pred["fold"].astype(str)))
    assert not splits[1].equals(splits[2])   # another seed, another split
    for folds in splits.values():            # still stratified: every class in every fold
        assert (pd.crosstab(folds, labels) > 0).all().all()
    summary = training.summarize_seeds(summaries)
    row = summary.set_index(["variant", "system"]).loc[("baseline", "fusion")]
    assert row["runs"] == 2 and row["uar_min"] <= row["uar_mean"] <= row["uar_max"]
    assert {"uar_std", "recall_MCI_mean"} <= set(summary.columns)
    chain, pred = pd.concat(chains), pd.concat(everything)
    assert training.chain_tables(chain, pred, CLASSES)["text"]["chosen in"].str.endswith("/ 8 folds").all()
    assert len(training.chain_paths(chain, pred, CLASSES)) == 8
