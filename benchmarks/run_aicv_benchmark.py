"""400-Case Deterministic Synthetic Fault-Injection Benchmark for `ai_cv_nlp`.

Generates 400 realistic Pure CS AI / CV / NLP / GNN / Speech ML audit cases
(100 per rule `AICV-001`..`AICV-004`: 50 tricky realistic clean negative controls
+ 50 mild/moderate/severe faults) with fixed `seed=2026`.

Zero heavy dependencies: Python stdlib + NumPy + `sciaudit` ONLY.

Outputs:
  - benchmarks/aicv_benchmark_results.json
  - benchmarks/aicv_benchmark_summary.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sciaudit.domains.ai_cv_nlp import (  # noqa: E402
    audit_aicv_split_tables,
    check_aicv001_code,
    check_aicv002_code,
    check_aicv003_tabular,
    check_aicv004_tabular,
)
from sciaudit.profiles.loader import load_profile_by_name  # noqa: E402
from sciaudit.types import CodeDocument, ProfileSpec, TableData  # noqa: E402

SEED = 2026


# =============================================================================
# RULE 1: AICV-001 (Pre-Split Augmentation, Oversampling & Vectorizer/Tokenizer Leakage)
# =============================================================================
def run_aicv001_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    _ = rng
    records: list[dict[str, Any]] = []

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str) -> None:
        doc = CodeDocument(f"{case_id}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_aicv001_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        matched = [a for a in alerts if a.rule_id == "AICV-001"]
        records.append(
            {
                "module": "AICV-001",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    clean_cases: list[tuple[str, str]] = [
        # 10 Pipeline / ImbPipeline / make_pipeline
        ("pipe_tfidf", "from sklearn.pipeline import Pipeline\nfrom sklearn.feature_extraction.text import TfidfVectorizer\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import cross_val_score\npipe = Pipeline([('tfidf', TfidfVectorizer(max_features=5000)), ('clf', LogisticRegression())])\nscores = cross_val_score(pipe, texts, y, cv=5)\n"),
        ("pipe_countvec", "from sklearn.pipeline import make_pipeline\nfrom sklearn.feature_extraction.text import CountVectorizer\nfrom sklearn.naive_bayes import MultinomialNB\npipe = make_pipeline(CountVectorizer(), MultinomialNB())\nscores = cross_validate(pipe, corpus, labels, cv=5)\n"),
        ("imbpipe_smote", "from imblearn.pipeline import Pipeline as ImbPipeline\nfrom imblearn.over_sampling import SMOTE\npipe = ImbPipeline([('smote', SMOTE()), ('clf', RandomForestClassifier())])\nscores = cross_val_score(pipe, X_emb, y, cv=5)\n"),
        ("imbpipe_adasyn", "from imblearn.pipeline import make_pipeline\nfrom imblearn.over_sampling import ADASYN\npipe = make_pipeline(ADASYN(), LogisticRegression())\nscores = cross_val_score(pipe, X, y, cv=5)\n"),
        ("imbpipe_borderline", "from imblearn.pipeline import ImbPipeline\nfrom imblearn.over_sampling import BorderlineSMOTE\npipe = ImbPipeline([('tfidf', TfidfVectorizer()), ('smote', BorderlineSMOTE()), ('clf', LinearSVC())])\nscores = cross_val_score(pipe, docs, y, cv=5)\n"),
        ("imbpipe_ros", "from imblearn.pipeline import ImbPipeline\nfrom imblearn.over_sampling import RandomOverSampler\npipe = ImbPipeline([('ros', RandomOverSampler()), ('clf', MLPClassifier())])\nscores = cross_val_score(pipe, X, y, cv=5)\n"),
        ("col_transformer_tfidf", "from sklearn.compose import ColumnTransformer\nfrom sklearn.feature_extraction.text import TfidfVectorizer\nct = ColumnTransformer([('txt', TfidfVectorizer(), 'text')])\npipe = Pipeline([('prep', ct), ('clf', LogisticRegression())])\nscores = cross_val_score(pipe, df, y, cv=5)\n"),
        ("pipe_dictvec", "from sklearn.pipeline import make_pipeline\nfrom sklearn.feature_extraction import DictVectorizer\npipe = make_pipeline(DictVectorizer(), LogisticRegression())\nscores = cross_val_score(pipe, records, y, cv=5)\n"),
        ("pipe_hashing", "from sklearn.pipeline import make_pipeline\nfrom sklearn.feature_extraction.text import HashingVectorizer\npipe = make_pipeline(HashingVectorizer(), SGDClassifier())\nscores = cross_val_score(pipe, texts, y, cv=5)\n"),
        ("feature_union_vec", "from sklearn.pipeline import FeatureUnion, Pipeline\nfu = FeatureUnion([('w', TfidfVectorizer()), ('c', CountVectorizer(analyzer='char'))])\npipe = Pipeline([('fu', fu), ('clf', RidgeClassifier())])\nscores = cross_val_score(pipe, docs, y, cv=5)\n"),
        # 12 Post-split train-only fits & inference transforms
        ("postsplit_tfidf", "from sklearn.model_selection import train_test_split\nfrom sklearn.feature_extraction.text import TfidfVectorizer\nX_train, X_test, y_train, y_test = train_test_split(texts, y, test_size=0.2)\nvec = TfidfVectorizer()\nX_train_v = vec.fit_transform(X_train)\nX_test_v = vec.transform(X_test)\n"),
        ("postsplit_countvec", "X_train, X_test, y_train, y_test = train_test_split(docs, y, test_size=0.2)\ncv = CountVectorizer()\ncv.fit(X_train)\nX_tr = cv.transform(X_train)\nX_te = cv.transform(X_test)\n"),
        ("postsplit_dictvec", "X_train, X_test, y_train, y_test = train_test_split(feat_dicts, y, test_size=0.2)\ndv = DictVectorizer()\nX_train = dv.fit_transform(X_train)\nX_test = dv.transform(X_test)\n"),
        ("postsplit_smote", "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nX_train_res, y_train_res = SMOTE(random_state=42).fit_resample(X_train, y_train)\n"),
        ("postsplit_ros", "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nros = RandomOverSampler()\nX_tr_res, y_tr_res = ros.fit_resample(X_train, y_train)\n"),
        ("postsplit_keras_tok", "train_texts, test_texts = train_test_split(texts, test_size=0.2)\ntok = Tokenizer(num_words=10000)\ntok.fit_on_texts(train_texts)\nX_tr = tok.texts_to_sequences(train_texts)\nX_te = tok.texts_to_sequences(test_texts)\n"),
        ("postsplit_w2v", "train_sents, test_sents = train_test_split(sentences, test_size=0.2)\nw2v = Word2Vec(train_sents, vector_size=128, min_count=2)\n"),
        ("postsplit_bpe", "train_files, test_files = train_test_split(files, test_size=0.2)\ntok = ByteLevelBPETokenizer()\ntok.train(train_files, vocab_size=30000)\n"),
        ("postsplit_spm", "train_corpus, test_corpus = train_test_split(corpus, test_size=0.2)\nSentencePieceTrainer.train(input=train_corpus, model_prefix='spm')\n"),
        ("postsplit_torchtext", "train_iter, test_iter = train_test_split(tokens_list, test_size=0.2)\nvocab = build_vocab_from_iterator(train_iter, specials=['<unk>'])\n"),
        ("stateless_hashing_transform", "vec = HashingVectorizer(n_features=4096)\nX_h = vec.transform(texts)\nX_tr, X_te = train_test_split(X_h, test_size=0.2)\n"),
        ("hf_pretrained_tokenizer_eval", "from transformers import AutoTokenizer\ntok = AutoTokenizer.from_pretrained('roberta-base')\nenc = tok(test_texts, padding=True, truncation=True)\n"),
        # 8 Inside-CV fold fits & augmentations
        ("inside_cv_tfidf", "skf = StratifiedKFold(n_splits=5)\nfor tr_idx, te_idx in skf.split(texts, y):\n    vec = TfidfVectorizer()\n    X_tr = vec.fit_transform(texts[tr_idx])\n    X_te = vec.transform(texts[te_idx])\n"),
        ("inside_cv_smote", "kf = KFold(n_splits=5)\nfor tr_idx, te_idx in kf.split(X):\n    X_res, y_res = SMOTE().fit_resample(X[tr_idx], y[tr_idx])\n"),
        ("inside_cv_adasyn", "gkf = GroupKFold(n_splits=5)\nfor tr_idx, te_idx in gkf.split(X, y, groups):\n    X_res, y_res = ADASYN().fit_resample(X[tr_idx], y[tr_idx])\n"),
        ("inside_cv_countvec", "skf = StratifiedKFold(n_splits=5)\nfor fold, (tr_idx, te_idx) in enumerate(skf.split(docs, y)):\n    cv = CountVectorizer()\n    X_tr = cv.fit_transform([docs[i] for i in tr_idx])\n    X_te = cv.transform([docs[i] for i in te_idx])\n"),
        ("inside_cv_aug_loop", "skf = StratifiedKFold(n_splits=5)\naug = A.Compose([A.HorizontalFlip(p=0.5), A.Rotate(limit=15)])\nfor tr_idx, te_idx in skf.split(imgs, y):\n    aug_imgs = []\n    for i in tr_idx:\n        aug_imgs.append(aug(image=imgs[i])['image'])\n"),
        ("inside_cv_keras_tok", "kf = KFold(n_splits=5)\nfor tr_idx, te_idx in kf.split(texts):\n    tok = Tokenizer()\n    tok.fit_on_texts([texts[i] for i in tr_idx])\n"),
        ("postsplit_train_aug_loop", "X_train, X_test, y_train, y_test = train_test_split(imgs, y, test_size=0.2)\naug = A.Compose([A.HorizontalFlip(p=1.0)])\naug_train = []\nfor img in X_train:\n    aug_train.append(aug(image=img)['image'])\n"),
        ("postsplit_train_mixup", "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nX_train_mix, y_train_mix = mixup_data(X_train, y_train)\n"),
        # 10 Online PyTorch Dataset.__getitem__, transforms.Compose, train_loader Mixup/CutMix
        ("pytorch_dataset_getitem", "import albumentations as A\nfrom torch.utils.data import Dataset, random_split\ntrain_transform = A.Compose([A.HorizontalFlip(p=0.5), A.RandomCrop(224, 224)])\nval_transform = A.Compose([A.Resize(224, 224)])\nclass ImgDataset(Dataset):\n    def __init__(self, paths, transform=None):\n        self.paths = paths\n        self.transform = transform\n    def __getitem__(self, idx):\n        img = load_img(self.paths[idx])\n        if self.transform:\n            img = self.transform(image=img)['image']\n        return img\n"),
        ("torchvision_compose_train_test", "from torchvision import transforms, datasets\ntrain_transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4), transforms.ToTensor()])\ntest_transform = transforms.Compose([transforms.ToTensor()])\ntrain_ds = datasets.CIFAR10('data', train=True, transform=train_transform)\ntest_ds = datasets.CIFAR10('data', train=False, transform=test_transform)\n"),
        ("online_mixup_train_loader", "for epoch in range(50):\n    for xb, yb in train_loader:\n        xb, ya, yb, lam = mixup_data(xb, yb, alpha=0.4)\n        out = model(xb)\n"),
        ("online_cutmix_train_epoch", "def train_epoch(model, loader, opt):\n    for xb, yb in loader:\n        xb, ya, yb, lam = cutmix_data(xb, yb)\n        loss = criterion(model(xb), ya)\n"),
        ("lightning_training_step_aug", "class LitCNN(LightningModule):\n    def training_step(self, batch, batch_idx):\n        x, y = batch\n        x, ya, yb, lam = mixup(x, y)\n        return self.loss_fn(self(x), ya)\n"),
        ("eval_transform_inference", "eval_transform = A.Compose([A.Resize(256, 256), A.Normalize()])\npreds = [model(eval_transform(image=im)['image']) for im in test_images]\n"),
        ("audio_dataset_specaug", "class SpeechDataset(Dataset):\n    def __getitem__(self, idx):\n        wav = load_wav(self.files[idx])\n        if self.is_train:\n            wav = spec_augment(wav)\n        return wav\n"),
        ("train_fn_with_train_arg", "def build_tfidf(train_texts, test_texts):\n    vec = TfidfVectorizer()\n    X_tr = vec.fit_transform(train_texts)\n    X_te = vec.transform(test_texts)\n    return X_tr, X_te\n"),
        ("hf_dataset_train_only_aug", "aug_train = [cv2.flip(im, 1) for im in dataset['train']]\n"),
        ("torchvision_functional_in_dataset", "class SegDS(Dataset):\n    def __getitem__(self, i):\n        img = TF.hflip(self.imgs[i])\n        return img\n"),
        # 5 Standalone unsupervised / pretraining / visualization scripts (no split!)
        ("standalone_w2v_pretrain", "from gensim.models import Word2Vec\nw2v = Word2Vec(wiki_sentences, vector_size=300, window=5)\nw2v.save('wiki_w2v.model')\n"),
        ("standalone_bpe_pretrain", "from tokenizers import ByteLevelBPETokenizer\ntok = ByteLevelBPETokenizer()\ntok.train(['wiki_clean.txt'], vocab_size=50000)\ntok.save_model('bpe_dir')\n"),
        ("standalone_spm_pretrain", "import sentencepiece as spm\nspm.SentencePieceTrainer.train(input='corpus.txt', model_prefix='m', vocab_size=32000)\n"),
        ("standalone_aug_preview", "import albumentations as A\naug = A.Compose([A.Rotate(limit=30)])\npreviews = [aug(image=im)['image'] for im in sample_imgs]\nsave_grid(previews, 'preview.png')\n"),
        ("standalone_fasttext", "from gensim.models import FastText\nft = FastText(corpus_sentences, vector_size=100)\nft.save('ft.model')\n"),
        # 5 Dead code & comments
        ("dead_if_false_smote", "if False:\n    X_res, y_res = SMOTE().fit_resample(X, y)\n    X_tr, X_te = train_test_split(X_res, y_res)\n"),
        ("dead_if_false_tfidf", "if False:\n    X_v = TfidfVectorizer().fit_transform(texts)\n    X_tr, X_te = train_test_split(X_v, y)\n"),
        ("dead_if_false_aug", "if 0:\n    aug_imgs = [cv2.flip(im, 1) for im in images]\n    X_tr, X_te = train_test_split(aug_imgs, y)\n"),
        ("commented_smote", "# X, y = SMOTE().fit_resample(X, y)\nX_train, X_test, y_train, y_test = train_test_split(X, y)\n"),
        ("commented_tfidf", "# X = TfidfVectorizer().fit_transform(all_texts)\nX_train, X_test = train_test_split(all_texts)\n"),
    ]
    for i, (st, src) in enumerate(clean_cases):
        _eval(f"AICV001_clean_{i:02d}", False, "clean", st, src)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    fault_cases: list[tuple[str, str, str]] = [
        # 12 Oversampling faults
        ("mild", "smote_before_tts", "X_res, y_res = SMOTE().fit_resample(X, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res, test_size=0.2)\n"),
        ("mild", "ros_before_tts", "ros = RandomOverSampler(random_state=42)\nX_bal, y_bal = ros.fit_resample(X, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_bal, y_bal)\n"),
        ("mild", "adasyn_before_cv", "X_bal, y_bal = ADASYN().fit_resample(X, y)\nscores = cross_val_score(clf, X_bal, y_bal, cv=5)\n"),
        ("mild", "borderline_smote_skf", "sm = BorderlineSMOTE()\nX_s, y_s = sm.fit_resample(X_feats, y)\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X_s, y_s):\n    pass\n"),
        ("moderate", "smotetomek_before_kfold", "X_r, y_r = SMOTETomek().fit_resample(X, y)\nkf = KFold(n_splits=5)\nfor tr, te in kf.split(X_r):\n    pass\n"),
        ("moderate", "svmsmote_before_gkf", "X_r, y_r = SVMSMOTE().fit_resample(X, y)\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X_r, y_r, groups):\n    pass\n"),
        ("moderate", "smoteenn_before_tts", "X_r, y_r = SMOTEENN().fit_resample(X, y)\nX_tr, X_te = train_test_split(X_r, test_size=0.25)\n"),
        ("moderate", "smote_direct_test", "X_train, X_test, y_train, y_test = train_test_split(X, y)\nX_test_res, y_test_res = SMOTE().fit_resample(X_test, y_test)\n"),
        ("severe", "ros_direct_test", "X_train, X_test, y_train, y_test = train_test_split(X, y)\nros = RandomOverSampler()\nX_test, y_test = ros.fit_resample(X_test, y_test)\n"),
        ("severe", "smote_slice_split", "X_res, y_res = SMOTE().fit_resample(X, y)\nX_train = X_res[:800]\nX_test = X_res[800:]\n"),
        ("severe", "adasyn_random_split", "X_res, y_res = ADASYN().fit_resample(X, y)\nds = TensorDataset(X_res, y_res)\ntr_ds, te_ds = random_split(ds, [800, 200])\n"),
        ("severe", "borderline_direct_test", "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\nX_te, y_te = BorderlineSMOTE().fit_resample(X_te, y_te)\n"),
        # 18 Vectorizer / Tokenizer / Vocab / Embedding faults
        ("mild", "tfidf_before_tts", "vec = TfidfVectorizer(max_features=10000)\nX_vec = vec.fit_transform(df['text'])\nX_tr, X_te, y_tr, y_te = train_test_split(X_vec, y, test_size=0.2)\n"),
        ("mild", "countvec_before_tts", "X_cnt = CountVectorizer().fit_transform(corpus)\nX_tr, X_te, y_tr, y_te = train_test_split(X_cnt, y, test_size=0.2)\n"),
        ("mild", "hashingvec_fit_before_tts", "X_h = HashingVectorizer().fit_transform(corpus)\nX_tr, X_te, y_tr, y_te = train_test_split(X_h, y, test_size=0.2)\n"),
        ("mild", "dictvec_before_cv", "X_d = DictVectorizer().fit_transform(feat_dicts)\nscores = cross_val_score(clf, X_d, y, cv=5)\n"),
        ("mild", "tfidf_separate_fit_transform", "vec = TfidfVectorizer()\nvec.fit(all_texts)\nX_train, X_test = train_test_split(all_texts, test_size=0.2)\nX_train_v = vec.transform(X_train)\nX_test_v = vec.transform(X_test)\n"),
        ("mild", "tfidf_before_cv", "X_v = TfidfVectorizer().fit_transform(texts)\nscores = cross_validate(clf, X_v, y, cv=5)\n"),
        ("moderate", "w2v_before_tts", "from gensim.models import Word2Vec\nw2v = Word2Vec(all_sentences, vector_size=128)\nX_tr, X_te, y_tr, y_te = train_test_split(all_sentences, y, test_size=0.2)\n"),
        ("moderate", "fasttext_before_skf", "from gensim.models import FastText\nft = FastText(corpus, vector_size=100)\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X_emb, y):\n    pass\n"),
        ("moderate", "doc2vec_before_tts", "from gensim.models import Doc2Vec\nd2v = Doc2Vec(tagged_docs, vector_size=64)\nX_tr, X_te = train_test_split(doc_vecs, test_size=0.2)\n"),
        ("moderate", "keras_tok_fit_before_tts", "tok = Tokenizer(num_words=20000)\ntok.fit_on_texts(all_texts)\nseqs = tok.texts_to_sequences(all_texts)\nX_tr, X_te, y_tr, y_te = train_test_split(seqs, y, test_size=0.2)\n"),
        ("moderate", "textvec_adapt_before_tts", "tv = TextVectorization(max_tokens=10000)\ntv.adapt(all_texts)\nX_tr, X_te = train_test_split(all_texts, test_size=0.2)\n"),
        ("moderate", "bpe_train_before_tts", "tok = ByteLevelBPETokenizer()\ntok.train(['all_corpus.txt'], vocab_size=30000)\nX_tr, X_te = train_test_split(docs, test_size=0.2)\n"),
        ("moderate", "spm_train_before_hf_tts", "SentencePieceTrainer.train(input='full_corpus.txt', model_prefix='spm')\nsplits = dataset.train_test_split(test_size=0.1)\n"),
        ("moderate", "torchtext_vocab_before_random_split", "vocab = build_vocab_from_iterator(all_tokens)\ntr_ds, te_ds = random_split(full_ds, [8000, 2000])\n"),
        ("severe", "tfidf_direct_test", "X_train, X_test, y_train, y_test = train_test_split(texts, y)\nvec = TfidfVectorizer()\nX_train = vec.fit_transform(X_train)\nX_test = vec.fit_transform(X_test)\n"),
        ("severe", "countvec_direct_test", "X_train, X_test = train_test_split(texts)\nX_test_v = CountVectorizer().fit_transform(X_test)\n"),
        ("severe", "keras_tok_direct_test", "train_texts, test_texts = train_test_split(texts)\ntok = Tokenizer()\ntok.fit_on_texts(train_texts)\ntok.fit_on_texts(test_texts)\n"),
        ("severe", "bpe_direct_test", "tok = ByteLevelBPETokenizer()\ntok.train(test_files, vocab_size=16000)\n"),
        # 20 Pre-split CV / Audio / NLP augmentation faults
        ("mild", "albu_loop_before_tts", "aug = A.Compose([A.HorizontalFlip(p=1.0), A.Rotate(limit=20)])\naug_imgs = []\nfor img in images:\n    aug_imgs.append(aug(image=img)['image'])\nX_all = np.concatenate([images, aug_imgs])\nX_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2)\n"),
        ("mild", "cv2_flip_loop_before_tts", "aug_X, aug_y = [], []\nfor img, lbl in zip(images, labels):\n    aug_X.append(img)\n    aug_X.append(cv2.flip(img, 1))\nX_tr, X_te = train_test_split(aug_X, test_size=0.2)\n"),
        ("mild", "cv2_rotate_comp_before_tts", "rot_imgs = [cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE) for im in images]\nX_all = images + rot_imgs\nX_tr, X_te = train_test_split(X_all, test_size=0.2)\n"),
        ("mild", "pil_mirror_loop_before_skf", "expanded = []\nfor im in pil_images:\n    expanded.append(im)\n    expanded.append(ImageOps.mirror(im))\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(expanded, y_exp):\n    pass\n"),
        ("mild", "tf_hflip_comp_before_tts", "flipped = [TF.hflip(im) for im in imgs]\nX_comb = imgs + flipped\nX_tr, X_te = train_test_split(X_comb, test_size=0.2)\n"),
        ("mild", "albu_comp_before_random_split", "aug = A.Compose([A.RandomBrightnessContrast(p=1.0)])\naug_list = [aug(image=x)['image'] for x in all_imgs]\nfull_ds = MyDS(aug_list)\ntr_ds, te_ds = random_split(full_ds, [800, 200])\n"),
        ("mild", "mixup_before_tts", "X_mix, y_mix = mixup_data(X, y, alpha=0.4)\nX_tr, X_te, y_tr, y_te = train_test_split(X_mix, y_mix, test_size=0.2)\n"),
        ("moderate", "cutmix_before_tts", "X_cm, y_cm = cutmix_data(X_imgs, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_cm, y_cm, test_size=0.2)\n"),
        ("moderate", "mixup_before_cv", "X_m, y_m = mixup(X, y)\nscores = cross_val_score(clf, X_m, y_m, cv=5)\n"),
        ("moderate", "cutmix_before_kfold", "X_c, y_c = cutmix(X, y)\nkf = KFold(n_splits=5)\nfor tr, te in kf.split(X_c):\n    pass\n"),
        ("moderate", "spec_augment_loop_before_tts", "aug_specs = []\nfor sp in spectrograms:\n    aug_specs.append(sp)\n    aug_specs.append(spec_augment(sp))\nX_tr, X_te = train_test_split(aug_specs, test_size=0.2)\n"),
        ("moderate", "audio_pitch_shift_before_tts", "aug_wavs = [pitch_shift(w, sr=16000, n_steps=2) for w in wavs]\nX_all = wavs + aug_wavs\nX_tr, X_te = train_test_split(X_all, test_size=0.2)\n"),
        ("moderate", "audio_time_stretch_before_skf", "stretched = [time_stretch(w, rate=1.1) for w in wavs]\nX_audio = np.concatenate([wavs, stretched])\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X_audio, y_all):\n    pass\n"),
        ("moderate", "nlp_back_translate_before_tts", "aug_texts = []\nfor t in texts:\n    aug_texts.append(t)\n    aug_texts.append(back_translate(t))\nX_tr, X_te = train_test_split(aug_texts, test_size=0.2)\n"),
        ("severe", "nlp_synonym_replace_before_tts", "aug_docs = [synonym_replacement(d) for d in docs]\nfull_docs = docs + aug_docs\nX_tr, X_te = train_test_split(full_docs, test_size=0.2)\n"),
        ("severe", "tf_rotate_loop_before_random_split", "aug_data = []\nfor x in raw_imgs:\n    aug_data.append(TF.rotate(x, 15))\nds = ImgDS(aug_data)\ntr, te = random_split(ds, [800, 200])\n"),
        ("severe", "imgdatagen_fit_before_tts", "datagen = ImageDataGenerator(featurewise_center=True, rotation_range=20)\ndatagen.fit(X_images)\nX_tr, X_te = train_test_split(X_images, test_size=0.2)\n"),
        ("severe", "imgdatagen_fit_direct_test", "datagen = ImageDataGenerator(featurewise_center=True)\ndatagen.fit(X_test)\n"),
        ("severe", "albu_inline_chained_before_tts", "aug_x = [A.HorizontalFlip(p=1.0)(image=im)['image'] for im in images]\nX_all = np.vstack([images, aug_x])\nX_tr, X_te = train_test_split(X_all, test_size=0.2)\n"),
        ("severe", "augment_dataset_before_slice", "X_aug, y_aug = augment_dataset(X, y)\nX_train = X_aug[:1000]\nX_test = X_aug[1000:]\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_cases):
        _eval(f"AICV001_fault_{i:02d}", True, inten, st, src)

    return records


# =============================================================================
# RULE 2: AICV-002 (Test-Set Checkpoint/Model Selection, val=test, Dataset Mixing, Missing eval/no_grad)
# =============================================================================
def run_aicv002_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    _ = rng
    records: list[dict[str, Any]] = []

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str, fname: str | None = None) -> None:
        doc = CodeDocument(fname or f"{case_id}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_aicv002_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        matched = [a for a in alerts if a.rule_id == "AICV-002"]
        records.append(
            {
                "module": "AICV-002",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    clean_cases: list[tuple[str, str, str | None]] = [
        # 10 Clean validation-gated PyTorch loops (even logging test_acc at val-best!)
        ("val_gated_ckpt_basic", "best_val_acc = 0.0\nfor ep in range(30):\n    val_acc = evaluate(model, val_loader)\n    if val_acc > best_val_acc:\n        best_val_acc = val_acc\n        torch.save(model.state_dict(), 'best.pt')\n", None),
        ("val_gated_with_test_log", "best_val_acc = 0.0\nfor ep in range(50):\n    val_acc = evaluate(model, val_loader)\n    test_acc = evaluate(model, test_loader)\n    if val_acc > best_val_acc:\n        best_val_acc = val_acc\n        reported_test_acc = test_acc\n        torch.save(model.state_dict(), 'best.pt')\n", None),
        ("val_loss_scheduler_step", "for ep in range(20):\n    val_loss = eval_loss(model, val_loader)\n    scheduler.step(val_loss)\n", None),
        ("val_early_stopping", "for ep in range(50):\n    val_loss = eval_loss(model, val_loader)\n    early_stopping(val_loss, model)\n", None),
        ("val_deepcopy_best", "best_val_f1 = 0.0\nfor ep in range(40):\n    val_f1 = eval_f1(model, val_loader)\n    if val_f1 > best_val_f1:\n        best_val_f1 = val_f1\n        best_weights = copy.deepcopy(model.state_dict())\n", None),
        ("optuna_val_objective", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return evaluate(train_model(X_train, y_train, lr), val_loader)\n", None),
        ("xgb_val_eval_set", "model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=10)\n", None),
        ("lgb_val_valid_sets", "lgb.train(params, dtrain, valid_sets=[dval])\n", None),
        ("keras_val_data", "keras_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30)\n", None),
        ("ray_tune_val_report", "tune.report(loss=val_loss, accuracy=val_acc)\n", None),
        # 8 Clean test-only / logging-only loops & inference-only eval_loader
        ("test_log_only_loop", "for ep in range(20):\n    train_one_epoch(model, train_loader)\n    test_acc = evaluate(model, test_loader)\n    print(f'epoch {ep}: test_acc={test_acc:.4f}')\n", None),
        ("test_only_return_metrics", "def run_test(model, test_loader):\n    model.eval()\n    with torch.no_grad():\n        preds = [model(x) for x, _ in test_loader]\n    return compute_metrics(preds)\n", None),
        ("pure_infer_eval_loader_alias", "model.load_state_dict(torch.load('ckpt.pt'))\neval_loader = test_loader\nmetrics = evaluate(model, eval_loader)\nprint(metrics)\n", None),
        ("final_test_after_load_best", "model.load_state_dict(torch.load('best_val.pt'))\ntest_acc = evaluate(model, test_loader)\nlogger.info('Final test acc: %.4f', test_acc)\n", None),
        ("test_if_print_no_save", "if test_acc > 0.90:\n    print('High test accuracy achieved:', test_acc)\n", None),
        ("test_per_class_report", "test_preds = model.predict(X_test)\nprint(classification_report(y_test, test_preds))\n", None),
        ("test_writer_tensorboard", "test_loss = evaluate(model, test_loader)\nwriter.add_scalar('test/loss', test_loss, epoch)\n", None),
        ("test_wandb_log_only", "test_f1 = evaluate(model, test_loader)\nwandb.log({'test_f1': test_f1})\n", None),
        # 8 Clean PyTorch Lightning
        ("pl_val_dataloaders", "trainer.fit(lit_model, train_dataloaders=train_loader, val_dataloaders=val_loader)\n", None),
        ("pl_positional_val", "trainer.fit(lit_model, train_loader, val_loader)\n", None),
        ("pl_ckpt_val_loss", "ckpt = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1)\n", None),
        ("pl_es_val_acc", "es = EarlyStopping(monitor='val/acc', mode='max', patience=5)\n", None),
        ("pl_test_step_log_test", "class LitNet(LightningModule):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(16)\n    def test_step(self, batch, batch_idx):\n        x, y = batch\n        loss = F.cross_entropy(self(x), y)\n        self.log('test_loss', loss)\n        return loss\n", None),
        ("pl_trainer_test", "trainer.test(lit_model, dataloaders=test_loader)\n", None),
        ("pl_trainer_predict", "preds = trainer.predict(lit_model, dataloaders=test_loader)\n", None),
        ("pl_test_step_loop_exempt", "class LitNet(pl.LightningModule):\n    def __init__(self):\n        self.drop = nn.Dropout(0.3)\n    def test_step(self, batch, idx):\n        for x, y in test_loader:\n            out = self.model(x)\n", None),
        # 8 Clean HuggingFace Trainer & ConcatDataset
        ("hf_trainer_val_best", "args = TrainingArguments(output_dir='out', load_best_model_at_end=True, metric_for_best_model='f1')\ntrainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds)\ntrainer.train()\npreds = trainer.predict(test_ds)\n", None),
        ("hf_trainer_val_dict_split", "args = TrainingArguments(output_dir='out', load_best_model_at_end=True)\ntrainer = Trainer(model=model, args=args, train_dataset=ds['train'], eval_dataset=ds['validation'])\ntrainer.train()\n", None),
        ("hf_eval_only_trainer", "eval_args = TrainingArguments(output_dir='out', do_train=False, do_eval=True)\ntrainer = Trainer(model=model, args=eval_args, eval_dataset=test_dataset)\nmetrics = trainer.evaluate()\n", None),
        ("hf_trainer_log_test_no_best", "args = TrainingArguments(output_dir='out', load_best_model_at_end=False)\ntrainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds)\ntrainer.evaluate()\n", None),
        ("hf_predict_test", "trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds)\ntrainer.train()\nmetrics = trainer.evaluate(test_ds)\n", None),
        ("concat_train_val_only", "full_train_ds = ConcatDataset([train_dataset, val_dataset])\n", None),
        ("concat_two_test_sets", "all_test_ds = ConcatDataset([test_dataset_a, test_dataset_b])\n", None),
        ("hf_concat_train_val", "train_all = concatenate_datasets([ds['train'], ds['validation']])\n", None),
        # 10 Clean eval() / no_grad() / TTA / MC-Dropout / Adversarial / GradCAM
        ("clean_eval_and_nograd", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\n        self.drop = nn.Dropout(0.5)\ndef evaluate(model, test_loader):\n    model.eval()\n    with torch.no_grad():\n        for x, y in test_loader:\n            out = model(x)\n", None),
        ("clean_only_model_eval", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm1d(64)\ndef evaluate(model, test_loader):\n    model.eval()\n    for x, y in test_loader:\n        out = model(x)\n", None),
        ("clean_only_no_grad", "class Net(nn.Module):\n    def __init__(self):\n        self.drop = nn.Dropout(0.3)\ndef evaluate(model, test_loader):\n    with torch.no_grad():\n        for x, y in test_loader:\n            out = model(x)\n", None),
        ("clean_inference_mode_dec", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(64)\n@torch.inference_mode()\ndef evaluate(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n", None),
        ("clean_eval_helper_called", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\ndef set_eval_mode(m):\n    m.eval()\ndef evaluate(model, test_loader):\n    set_eval_mode(model)\n    for x, y in test_loader:\n        out = model(x)\n", None),
        ("clean_caller_sets_eval", "class Net(nn.Module):\n    def __init__(self):\n        self.drop = nn.Dropout(0.2)\ndef evaluate(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\nmodel.eval()\nevaluate(model, test_loader)\n", None),
        ("clean_tta_tent", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\n# Tent test-time adaptation updates BN affine params on test stream\ndef adapt_tent(model, test_loader):\n    for x, _ in test_loader:\n        out = model(x)\n", "tent_tta.py"),
        ("clean_tta_sar_eata", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\ndef run_eata_adapt(model, test_loader):\n    for x, _ in test_loader:\n        out = model(x)\n", "run_eata.py"),
        ("clean_mc_dropout", "class Net(nn.Module):\n    def __init__(self):\n        self.drop = nn.Dropout(0.5)\ndef mc_dropout_uncertainty(model, test_loader):\n    for x, _ in test_loader:\n        out = model(x)\n", None),
        ("clean_fgsm_adversarial", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\ndef eval_fgsm_attack(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n", None),
        # 6 Dead code & comments
        ("dead_if_false_val_test", "if False:\n    val_loader = test_loader\n", None),
        ("dead_if_false_concat", "if False:\n    ds = ConcatDataset([train_ds, test_ds])\n", None),
        ("dead_if_false_ckpt", "if False:\n    if test_acc > best_acc:\n        torch.save(model.state_dict(), 'b.pt')\n", None),
        ("dead_if_false_hf", "if False:\n    trainer = Trainer(model=m, eval_dataset=test_ds, load_best_model_at_end=True)\n", None),
        ("commented_val_test", "# val_loader = test_loader\nval_loader = DataLoader(val_dataset)\n", None),
        ("no_bn_dropout_clean_linear", "class LinearOnly(nn.Module):\n    def __init__(self):\n        self.fc = nn.Linear(10, 2)\ndef evaluate(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n", None),
    ]
    for i, (st, src, fn) in enumerate(clean_cases):
        _eval(f"AICV002_clean_{i:02d}", False, "clean", st, src, fname=fn)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    fault_cases: list[tuple[str, str, str]] = [
        # 12 Native PyTorch / GBDT / Optuna test-gated selection
        ("mild", "pytorch_test_acc_save", "best_acc = 0.0\nfor ep in range(30):\n    test_acc = evaluate(model, test_loader)\n    if test_acc > best_acc:\n        best_acc = test_acc\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("mild", "pytorch_test_loss_deepcopy", "best_loss = 1e9\nfor ep in range(30):\n    test_loss = evaluate(model, test_loader)\n    if test_loss < best_loss:\n        best_loss = test_loss\n        best_weights = copy.deepcopy(model.state_dict())\n"),
        ("mild", "pytorch_derived_var_from_test_loader", "best_loss = 1e9\nfor ep in range(20):\n    for xb, yb in test_loader:\n        loss = criterion(model(xb), yb)\n    if loss < best_loss:\n        best_loss = loss\n        torch.save(model.state_dict(), 'ckpt.pt')\n"),
        ("mild", "pytorch_test_f1_save_pretrained", "best_f1 = 0.0\nfor ep in range(10):\n    test_f1 = eval_nlp(model, test_loader)\n    if test_f1 > best_f1:\n        best_f1 = test_f1\n        model.save_pretrained('best_model')\n"),
        ("mild", "pytorch_test_early_stop_break", "patience = 0\nfor ep in range(50):\n    test_loss = eval_fn(model, test_loader)\n    if test_loss > prev_loss:\n        patience += 1\n        break\n"),
        ("moderate", "scheduler_step_test_loss", "for ep in range(30):\n    test_loss = evaluate(model, test_loader)\n    scheduler.step(test_loss)\n"),
        ("moderate", "lr_scheduler_step_test_acc", "for ep in range(30):\n    test_acc = evaluate(model, test_loader)\n    lr_scheduler.step(test_acc)\n"),
        ("moderate", "early_stopping_test_loss", "for ep in range(30):\n    test_loss = evaluate(model, test_loader)\n    early_stopping(test_loss, model)\n"),
        ("moderate", "optuna_objective_test_loader", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return evaluate(train_net(lr), test_loader)\n"),
        ("moderate", "ray_tune_report_test_loss", "tune.report(loss=test_loss, acc=test_acc)\n"),
        ("severe", "xgb_eval_set_test", "xgb_clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n"),
        ("severe", "lgb_valid_sets_dtest", "lgb.train(params, dtrain, valid_sets=[dtest])\n"),
        # 10 PyTorch Lightning test leaks
        ("mild", "pl_fit_val_kw_test", "trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=test_loader)\n"),
        ("mild", "pl_fit_val_pos_test", "trainer.fit(model, train_loader, test_loader)\n"),
        ("moderate", "pl_ckpt_monitor_test_loss", "ckpt = ModelCheckpoint(monitor='test_loss', mode='min')\n"),
        ("moderate", "pl_ckpt_monitor_test_slash_acc", "ckpt = ModelCheckpoint(monitor='test/acc', mode='max')\n"),
        ("moderate", "pl_es_monitor_test_f1", "es = EarlyStopping(monitor='test_f1', mode='max', patience=5)\n"),
        ("moderate", "pl_es_monitor_test_slash_loss", "es = EarlyStopping(monitor='test/loss', mode='min')\n"),
        ("severe", "pl_test_step_torch_save", "class LitNet(LightningModule):\n    def test_step(self, batch, idx):\n        loss = self.compute_loss(batch)\n        torch.save(self.state_dict(), 'best_test.pt')\n        return loss\n"),
        ("severe", "pl_test_step_trainer_save_ckpt", "class LitNet(LightningModule):\n    def test_step(self, batch, idx):\n        self.trainer.save_checkpoint('test_ckpt.ckpt')\n"),
        ("severe", "pl_test_step_log_val_loss", "class LitNet(LightningModule):\n    def test_step(self, batch, idx):\n        loss = self.compute_loss(batch)\n        self.log('val_loss', loss)\n"),
        ("severe", "pl_test_step_log_dict_val", "class LitNet(LightningModule):\n    def test_step(self, batch, idx):\n        self.log_dict({'val/acc': acc})\n"),
        # 8 HuggingFace Trainer test leaks
        ("mild", "hf_trainer_inline_load_best", "trainer = Trainer(model=model, train_dataset=train_ds, eval_dataset=test_dataset, load_best_model_at_end=True)\ntrainer.train()\n"),
        ("mild", "hf_trainer_args_load_best", "args = TrainingArguments(output_dir='out', load_best_model_at_end=True)\ntrainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_dataset)\ntrainer.train()\n"),
        ("moderate", "hf_trainer_dict_test_load_best", "args = TrainingArguments(output_dir='out', load_best_model_at_end=True)\ntrainer = Trainer(model=model, args=args, train_dataset=dataset['train'], eval_dataset=dataset['test'])\ntrainer.train()\n"),
        ("moderate", "hf_trainer_metric_for_best", "args = TrainingArguments(output_dir='out', metric_for_best_model='eval_f1')\ntrainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dataset['test'])\ntrainer.train()\n"),
        ("moderate", "hf_seq2seq_trainer_test", "args = Seq2SeqTrainingArguments(output_dir='out', load_best_model_at_end=True)\ntrainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=test_ds)\ntrainer.train()\n"),
        ("moderate", "hf_sft_trainer_test", "cfg = SFTConfig(output_dir='out', load_best_model_at_end=True)\ntrainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=test_ds)\ntrainer.train()\n"),
        ("severe", "hf_trainer_early_stopping_cb", "trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds, callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])\ntrainer.train()\n"),
        ("severe", "hf_trainer_eval_alias_test", "eval_ds = dataset['test']\nargs = TrainingArguments(output_dir='out', load_best_model_at_end=True)\ntrainer = Trainer(model=model, args=args, train_dataset=dataset['train'], eval_dataset=eval_ds)\ntrainer.train()\n"),
        # 8 Dataset mixing & val=test aliases
        ("moderate", "concat_dataset_train_test", "mixed_ds = ConcatDataset([train_dataset, test_dataset])\n"),
        ("severe", "chain_dataset_train_test", "mixed_ds = ChainDataset([train_ds, test_ds])\n"),
        ("severe", "hf_concatenate_datasets_train_test", "full_ds = concatenate_datasets([dataset['train'], dataset['test']])\n"),
        ("severe", "pytorch_dataset_plus_train_test", "train_dataset = train_dataset + test_dataset\n"),
        ("severe", "val_loader_equals_test_loader", "val_loader = test_loader\n"),
        ("severe", "val_dataset_equals_test_dataset", "val_dataset = test_dataset\n"),
        ("severe", "val_equals_test_short", "val = test\n"),
        ("severe", "val_split_equals_dataset_test", "val_data = dataset['test']\n"),
        # 12 Missing BOTH model.eval() AND torch.no_grad() with BN / Dropout present
        ("mild", "missing_eval_nograd_bn2d", "class CNN(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\ndef evaluate(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n    return out\n"),
        ("mild", "missing_eval_nograd_bn1d", "class MLP(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm1d(128)\ndef test_model(model, test_dataloader):\n    for x, y in test_dataloader:\n        logits = model(x)\n"),
        ("mild", "missing_eval_nograd_dropout", "class TextCls(nn.Module):\n    def __init__(self):\n        self.drop = nn.Dropout(0.3)\ndef eval_test(model, test_loader):\n    for batch in test_loader:\n        preds = model(batch)\n"),
        ("mild", "missing_eval_nograd_dropout2d", "class SegNet(nn.Module):\n    def __init__(self):\n        self.d = nn.Dropout2d(0.2)\ndef infer(net, test_loader):\n    for img, mask in test_loader:\n        p = net(img)\n"),
        ("mild", "missing_eval_nograd_syncbn", "class Backbone(nn.Module):\n    def __init__(self):\n        self.bn = nn.SyncBatchNorm(64)\ndef run_eval(backbone, test_loader):\n    for x, _ in test_loader:\n        y = backbone(x)\n"),
        ("mild", "missing_eval_nograd_f_dropout", "def forward_fn(x):\n    return F.dropout(x, p=0.5, training=True)\ndef evaluate(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n"),
        ("mild", "missing_eval_nograd_tqdm", "class ResBlock(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(64)\ndef test_loop(model, test_loader):\n    for x, y in tqdm(test_loader):\n        out = model(x)\n"),
        ("mild", "missing_eval_nograd_enum", "class GNN(nn.Module):\n    def __init__(self):\n        self.drop = nn.Dropout(0.5)\ndef test_gnn(gnn, test_dl):\n    for i, batch in enumerate(test_dl):\n        out = gnn(batch)\n"),
        ("moderate", "missing_eval_nograd_toplevel", "class Net(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(16)\nfor x, y in test_loader:\n    out = model(x)\n"),
        ("moderate", "missing_eval_nograd_bn3d", "class VolNet(nn.Module):\n    def __init__(self):\n        self.bn = nn.BatchNorm3d(16)\ndef eval_vol(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n"),
        ("moderate", "missing_eval_nograd_alphadrop", "class SNN(nn.Module):\n    def __init__(self):\n        self.drop = nn.AlphaDropout(0.1)\ndef score_test(clf, test_loader):\n    for x, y in test_loader:\n        p = clf(x)\n"),
        ("severe", "missing_eval_nograd_method", "class Runner:\n    def __init__(self):\n        self.bn = nn.BatchNorm2d(32)\n    def test(self, test_loader):\n        for x, y in test_loader:\n            out = self.model(x)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_cases):
        _eval(f"AICV002_fault_{i:02d}", True, inten, st, src)

    return records


# =============================================================================
# RULE 3: AICV-003 (Cross-Split Sample/Text/Image-Path Duplicates & Conflicting-Label Clones)
# =============================================================================
def _rand_sentence(rng: np.random.Generator, idx: int, prefix: str = "sample") -> str:
    adjs = ("rapid", "robust", "neural", "visual", "semantic", "sparse", "dense", "global", "local", "causal")
    nouns = ("transformer", "backbone", "encoder", "decoder", "classifier", "detector", "segmentor", "tokenizer", "retriever", "aligner")
    verbs = ("evaluates", "predicts", "segments", "translates", "transcribes", "encodes", "retrieves", "classifies", "tracks", "generates")
    a = adjs[int(rng.integers(0, len(adjs)))]
    n = nouns[int(rng.integers(0, len(nouns)))]
    v = verbs[int(rng.integers(0, len(verbs)))]
    tok = int(rng.integers(10000, 99999))
    return f"The {a} {n} {v} benchmark {prefix} record number {idx} with token {tok}."


def run_aicv003_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        matched = [a for a in alerts if a.rule_id == "AICV-003"]
        records.append(
            {
                "module": "AICV-003",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 12 Disjoint CSV/TSV image_path / audio_path / sample_id / text splits
    for i in range(12):
        mode = i % 4
        if mode == 0:
            hdrs = ["image_path", "label"]
            tr = [[f"images/cls_{r % 3}/coco_tr_{i}_{r:05d}.jpg", f"cat_{r % 3}"] for r in range(40)]
            te = [[f"images/cls_{r % 3}/coco_te_{i}_{r:05d}.jpg", f"cat_{r % 3}"] for r in range(20)]
        elif mode == 1:
            hdrs = ["audio_path", "transcript", "label"]
            tr = [[f"wavs/spkA_{r:04d}.wav", _rand_sentence(rng, r, f"tr_{i}"), r % 4] for r in range(30)]
            te = [[f"wavs/spkB_{r:04d}.wav", _rand_sentence(rng, r + 500, f"te_{i}"), r % 4] for r in range(15)]
        elif mode == 2:
            hdrs = ["sample_id", "text", "label"]
            tr = [[f"EX_TR_{i}_{r:05d}", _rand_sentence(rng, r, f"tr_{i}"), r % 2] for r in range(35)]
            te = [[f"EX_TE_{i}_{r:05d}", _rand_sentence(rng, r + 500, f"te_{i}"), r % 2] for r in range(15)]
        else:
            hdrs = ["sentence", "label"]
            tr = [[_rand_sentence(rng, r, f"tr_sent_{i}"), r % 3] for r in range(35)]
            te = [[_rand_sentence(rng, r + 900, f"te_sent_{i}"), r % 3] for r in range(15)]
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train", hdrs, tr), TableData("test", hdrs, te))
        _rec(f"AICV003_clean_pair_{i:02d}", False, "clean", f"disjoint_pair_mode{mode}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Clean single-table `split` & `fold` tables
    for i in range(10):
        if i < 5:
            rows = [[f"imgs/item_{i}_{r:04d}.png", _rand_sentence(rng, r, f"sp_{i}"), "train" if r < 30 else "test", r % 2] for r in range(45)]
            tbl = TableData("dataset", ["image_path", "text", "split", "label"], rows)
        else:
            rows = [[f"DOC_{i}_{r:04d}", _rand_sentence(rng, r, f"fd_{i}"), r % 5, r % 3] for r in range(50)]
            tbl = TableData("cv_data", ["doc_id", "document", "fold", "label"], rows)
        t0 = time.perf_counter()
        alerts = check_aicv003_tabular([tbl])
        _rec(f"AICV003_clean_singletbl_{i:02d}", False, "clean", "clean_single_table_split_or_fold", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean JSONL / NDJSON (paired & single-file)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(8):
            cdir = root / f"clean_jsonl_{i}"
            cdir.mkdir()
            if i < 5:
                tr_p = cdir / ("train.jsonl" if i % 2 == 0 else "nlp_train.ndjson")
                te_p = cdir / ("test.jsonl" if i % 2 == 0 else "nlp_test.ndjson")
                tr_p.write_text(
                    "\n".join(json.dumps({"example_id": f"tr_{i}_{r}", "text": _rand_sentence(rng, r, f"jtr_{i}"), "label": r % 2}) for r in range(30)) + "\n",
                    encoding="utf-8",
                )
                te_p.write_text(
                    "\n".join(json.dumps({"example_id": f"te_{i}_{r}", "text": _rand_sentence(rng, r + 500, f"jte_{i}"), "label": r % 2}) for r in range(15)) + "\n",
                    encoding="utf-8",
                )
                files_in = [tr_p, te_p]
            else:
                all_p = cdir / "corpus.jsonl"
                lines = [
                    json.dumps({"image_path": f"frames/f_{i}_{r:04d}.jpg", "caption": _rand_sentence(rng, r, f"cap_{i}"), "split": "train" if r < 25 else "test"})
                    for r in range(40)
                ]
                all_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                files_in = [all_p]
            t0 = time.perf_counter()
            alerts = check_aicv003_tabular([], all_files=files_in)
            _rec(f"AICV003_clean_jsonl_{i:02d}", False, "clean", "clean_jsonl_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean COCO multi-box / multi-label within-train repeated image_id (disjoint from test!)
    for i in range(6):
        cats = ("person", "car", "bicycle", "dog", "chair")
        tr_rows = []
        for img_k in range(15):
            for box_k in range(3):
                tr_rows.append([f"COCO_TR_{i}_{img_k:05d}", f"images/coco_tr_{i}_{img_k:05d}.jpg", cats[(img_k + box_k) % len(cats)], box_k * 10])
        te_rows = []
        for img_k in range(10):
            for box_k in range(3):
                te_rows.append([f"COCO_TE_{i}_{img_k:05d}", f"images/coco_te_{i}_{img_k:05d}.jpg", cats[(img_k + box_k) % len(cats)], box_k * 10])
        hdrs = ["image_id", "image_path", "category", "bbox_x"]
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train_coco", hdrs, tr_rows), TableData("test_coco", hdrs, te_rows))
        _rec(f"AICV003_clean_coco_{i:02d}", False, "clean", "clean_within_split_multibox", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean repeated prompt templates + distinct inputs / NLI / QA distinct pairs
    for i in range(6):
        if i < 2:
            tmpl = "Classify the sentiment of the following movie review into positive or negative."
            hdrs = ["prompt", "input", "label"]
            tr = [[tmpl, _rand_sentence(rng, r, f"rev_tr_{i}"), r % 2] for r in range(30)]
            te = [[tmpl, _rand_sentence(rng, r + 500, f"rev_te_{i}"), r % 2] for r in range(15)]
        elif i < 4:
            hdrs = ["premise", "hypothesis", "label"]
            shared_p = "A group of researchers presented new computer vision benchmarks at the annual conference."
            tr = [[shared_p if r < 5 else _rand_sentence(rng, r, f"p_tr_{i}"), _rand_sentence(rng, r, f"h_tr_{i}"), r % 3] for r in range(25)]
            te = [[shared_p if r < 3 else _rand_sentence(rng, r + 400, f"p_te_{i}"), _rand_sentence(rng, r + 800, f"h_te_{i}"), r % 3] for r in range(12)]
        else:
            hdrs = ["context", "question", "answer"]
            shared_ctx = "Deep convolutional neural networks revolutionized visual recognition starting with AlexNet in 2012."
            tr = [[shared_ctx if r < 4 else _rand_sentence(rng, r, f"c_tr_{i}"), f"What training detail occurred in trial {r} of split A?", f"ans_{r}"] for r in range(25)]
            te = [[shared_ctx if r < 3 else _rand_sentence(rng, r + 300, f"c_te_{i}"), f"Which test ablation metric was observed in trial {r + 500}?", f"ans_t_{r}"] for r in range(12)]
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train", hdrs, tr), TableData("test", hdrs, te))
        _rec(f"AICV003_clean_template_{i:02d}", False, "clean", "clean_prompt_template_or_distinct_pair", alerts, (time.perf_counter() - t0) * 1000.0)

    # 4 Clean short generic tokens / low-cardinality class strings
    for i in range(4):
        short_toks = ("yes", "no", "positive", "negative", "neutral", "cat", "dog")
        hdrs = ["text", "label"]
        tr = [[short_toks[r % len(short_toks)], r % 2] for r in range(40)]
        te = [[short_toks[r % len(short_toks)], r % 2] for r in range(20)]
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train", hdrs, tr), TableData("test", hdrs, te))
        _rec(f"AICV003_clean_short_{i:02d}", False, "clean", "short_generic_tokens_zero_fp", alerts, (time.perf_counter() - t0) * 1000.0)

    # 4 Clean sequential split filenames (`train/0001.jpg` vs `test/0001.jpg`) & reset integer sample_id
    for i in range(4):
        if i < 2:
            hdrs = ["image_path", "label"]
            tr = [[f"train/{r:04d}.jpg", r % 5] for r in range(1, 31)]
            te = [[f"test/{r:04d}.jpg", r % 5] for r in range(1, 16)]
        else:
            hdrs = ["sample_id", "text", "label"]
            tr = [[r, _rand_sentence(rng, r, f"reset_tr_{i}"), r % 2] for r in range(30)]
            te = [[r, _rand_sentence(rng, r + 500, f"reset_te_{i}"), r % 2] for r in range(15)]
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train", hdrs, tr), TableData("test", hdrs, te))
        _rec(f"AICV003_clean_seqidx_{i:02d}", False, "clean", "sequential_split_filename_or_reset_id", alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 14 Image/Audio path duplicates (5 mild, 5 moderate, 4 severe)
    path_specs = [("mild", 1)] * 5 + [("moderate", 4)] * 5 + [("severe", 10)] * 4
    for i, (inten, k_dup) in enumerate(path_specs):
        col = ("image_path", "img_path", "audio_path", "filename")[i % 4]
        tr = [[f"dataset/media/item_uuid_{i}_{r:05d}ab.jpg" if col != "audio_path" else f"wavs/utt_uuid_{i}_{r:05d}ab.wav", r % 4] for r in range(40)]
        te = [[f"dataset/media/item_uuid_{i}_{r + 900:05d}cd.jpg" if col != "audio_path" else f"wavs/utt_uuid_{i}_{r + 900:05d}cd.wav", r % 4] for r in range(20)]
        for k in range(k_dup):
            if i % 3 == 0:
                te[k][0] = tr[k][0]  # Exact match
            elif i % 3 == 1:
                te[k][0] = "./" + tr[k][0].replace("/", "\\")  # Path separator & ./ variant
            else:
                base = tr[k][0].rsplit("/", 1)[-1]
                te[k][0] = f"test_copy/{base}"  # High-entropy cross-directory basename clone!
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train", [col, "label"], tr), TableData("test", [col, "label"], te))
        _rec(f"AICV003_fault_path_{i:02d}", True, inten, f"path_dup_{col}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 14 NLP text / sentence / premise+hypothesis / prompt+input / single-table split/fold duplicates (5 mild, 5 moderate, 4 severe)
    text_specs = [("mild", 1)] * 5 + [("moderate", 4)] * 5 + [("severe", 10)] * 4
    for i, (inten, k_dup) in enumerate(text_specs):
        t0 = time.perf_counter()
        if i % 4 == 0:
            tr = [[_rand_sentence(rng, r, f"dup_tr_{i}"), r % 2] for r in range(35)]
            te = [[_rand_sentence(rng, r + 500, f"dup_te_{i}"), r % 2] for r in range(18)]
            for k in range(k_dup):
                te[k][0] = "  " + tr[k][0].upper() + "  "  # Case/whitespace duplicate
            alerts = audit_aicv_split_tables(TableData("train", ["text", "label"], tr), TableData("test", ["text", "label"], te))
        elif i % 4 == 1:
            tr = [[_rand_sentence(rng, r, f"p_{i}"), _rand_sentence(rng, r, f"h_{i}"), r % 3] for r in range(30)]
            te = [[_rand_sentence(rng, r + 400, f"pt_{i}"), _rand_sentence(rng, r + 400, f"ht_{i}"), r % 3] for r in range(15)]
            for k in range(k_dup):
                te[k][0], te[k][1] = tr[k][0], tr[k][1]
            alerts = audit_aicv_split_tables(TableData("train", ["premise", "hypothesis", "label"], tr), TableData("test", ["premise", "hypothesis", "label"], te))
        elif i % 4 == 2:
            rows = [[_rand_sentence(rng, r, f"st_{i}"), "train", r % 2] for r in range(30)]
            for r in range(15):
                txt = rows[r][0] if r < k_dup else _rand_sentence(rng, r + 600, f"ste_{i}")
                rows.append([txt, "test", r % 2])
            alerts = check_aicv003_tabular([TableData("nlp_single", ["sentence", "split", "label"], rows)])
        else:
            rows = [[_rand_sentence(rng, r, f"cv_{i}"), r % 5, r % 2] for r in range(40)]
            for k in range(k_dup):
                rows.append([rows[k][0], (rows[k][1] + 1) % 5, rows[k][2]])
            alerts = check_aicv003_tabular([TableData("nlp_cv", ["transcript", "fold", "label"], rows)])
        _rec(f"AICV003_fault_text_{i:02d}", True, inten, f"text_dup_mode{i % 4}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 JSONL / NDJSON duplicates (4 mild, 4 moderate, 4 severe)
    jsonl_specs = [("mild", 1)] * 4 + [("moderate", 4)] * 4 + [("severe", 9)] * 4
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, (inten, k_dup) in enumerate(jsonl_specs):
            cdir = root / f"fault_jsonl_{i}"
            cdir.mkdir()
            if i % 3 == 0:
                tr_recs = [{"example_id": f"tr_{i}_{r}", "text": _rand_sentence(rng, r, f"jl_tr_{i}"), "label": r % 2} for r in range(30)]
                te_recs = [{"example_id": f"te_{i}_{r}", "text": _rand_sentence(rng, r + 500, f"jl_te_{i}"), "label": r % 2} for r in range(15)]
                for k in range(k_dup):
                    te_recs[k]["text"] = tr_recs[k]["text"]
                tr_p, te_p = cdir / "train.jsonl", cdir / "test.jsonl"
                tr_p.write_text("\n".join(json.dumps(x) for x in tr_recs) + "\n", encoding="utf-8")
                te_p.write_text("\n".join(json.dumps(x) for x in te_recs) + "\n", encoding="utf-8")
                files_in = [tr_p, te_p]
            elif i % 3 == 1:
                tmpl = "Summarize the following technical article in one concise sentence."
                recs = [{"prompt": tmpl, "input": _rand_sentence(rng, r, f"pin_{i}"), "split": "train"} for r in range(25)]
                for r in range(15):
                    inp = recs[r]["input"] if r < k_dup else _rand_sentence(rng, r + 700, f"pin_te_{i}")
                    recs.append({"prompt": tmpl, "input": inp, "split": "test"})
                all_p = cdir / "instruct.ndjson"
                all_p.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
                files_in = [all_p]
            else:
                tr_recs = [{"image_path": f"vqa/img_{i}_{r:05d}xy.png", "question": _rand_sentence(rng, r, f"vq_tr_{i}"), "label": r % 3} for r in range(25)]
                te_recs = [{"image_path": f"vqa/img_{i}_{r + 400:05d}zz.png", "question": _rand_sentence(rng, r + 400, f"vq_te_{i}"), "label": r % 3} for r in range(15)]
                for k in range(k_dup):
                    te_recs[k]["image_path"] = tr_recs[k]["image_path"]
                tr_p, te_p = cdir / "vqa_train.jsonl", cdir / "vqa_test.jsonl"
                tr_p.write_text("\n".join(json.dumps(x) for x in tr_recs) + "\n", encoding="utf-8")
                te_p.write_text("\n".join(json.dumps(x) for x in te_recs) + "\n", encoding="utf-8")
                files_in = [tr_p, te_p]
            t0 = time.perf_counter()
            alerts = check_aicv003_tabular([], all_files=files_in)
            _rec(f"AICV003_fault_jsonl_{i:02d}", True, inten, f"jsonl_dup_mode{i % 3}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Cross-split conflicting-label clones (3 mild, 3 moderate, 4 severe)
    conf_specs = [("mild", 1)] * 3 + [("moderate", 3)] * 3 + [("severe", 7)] * 4
    for i, (inten, k_conf) in enumerate(conf_specs):
        if i % 2 == 0:
            hdrs = ["text", "label"]
            tr = [[_rand_sentence(rng, r, f"cf_tr_{i}"), 0] for r in range(30)]
            te = [[_rand_sentence(rng, r + 500, f"cf_te_{i}"), 1] for r in range(15)]
            for k in range(k_conf):
                te[k][0] = tr[k][0]
                te[k][1] = 1  # Contradicts train label 0!
        else:
            hdrs = ["image_path", "label"]
            tr = [[f"cls_imgs/sample_hash_{i}_{r:05d}.png", "cat"] for r in range(30)]
            te = [[f"cls_imgs/sample_hash_{i}_{r + 500:05d}.png", "dog"] for r in range(15)]
            for k in range(k_conf):
                te[k][0] = tr[k][0]
                te[k][1] = "dog"  # Contradicts train label 'cat'!
        t0 = time.perf_counter()
        alerts = audit_aicv_split_tables(TableData("train", hdrs, tr), TableData("test", hdrs, te))
        _rec(f"AICV003_fault_conflict_{i:02d}", True, inten, "cross_split_conflicting_label_clone", alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 4: AICV-004 (AI Benchmark Metric Identity & Bounded Axiom Violations)
# =============================================================================
def run_aicv004_benchmark(rng: np.random.Generator, profile: ProfileSpec) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, tbl: TableData) -> None:
        t0 = time.perf_counter()
        alerts = check_aicv004_tabular([tbl], profile=profile)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        matched = [a for a in alerts if a.rule_id == "AICV-004"]
        records.append(
            {
                "module": "AICV-004",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 12 Exact binary/micro/per-class P/R/F1 tables on [0,1] & [0,100]% with realistic decimal rounding
    for i in range(12):
        is_pct = i >= 6
        dec = (2, 3, 1)[i % 3] if is_pct else (2, 3, 4)[i % 3]
        rows = []
        raw_rows = []
        for m in range(4):
            p = float(rng.uniform(0.55, 0.96))
            r = float(rng.uniform(0.52, 0.95))
            f1 = 2.0 * p * r / (p + r)
            if is_pct:
                p, r, f1 = p * 100.0, r * 100.0, f1 * 100.0
            pr, rr, fr = round(p, dec), round(r, dec), round(f1, dec)
            rows.append([f"Model_{m}", pr, rr, fr])
            raw_rows.append([f"Model_{m}", f"{pr:.{dec}f}", f"{rr:.{dec}f}", f"{fr:.{dec}f}"])
        hdrs = ["Model", "Precision (%)", "Recall (%)", "F1 (%)"] if is_pct else ["Model", "Precision", "Recall", "F1"]
        tbl = TableData(f"exact_prf_{i}", hdrs, rows, raw_rows)
        _eval(f"AICV004_clean_prf_{i:02d}", False, "clean", f"exact_prf1_{'pct' if is_pct else 'unit'}", tbl)

    # 12 Legitimate Macro-F1 / Weighted-F1 / Mean±SD multi-class tables (F1 genuinely below H(P, R) by Jensen!)
    for i in range(12):
        if i < 4:
            # Explicit Macro-P / Macro-R / Macro-F1 constructed from genuine 4-class confusion matrices
            rows = []
            for m in range(3):
                ps = rng.uniform(0.35, 0.98, size=4)
                rs = rng.uniform(0.25, 0.96, size=4)
                f1s = 2.0 * ps * rs / (ps + rs)
                rows.append([f"Net_{m}", round(float(ps.mean()), 4), round(float(rs.mean()), 4), round(float(f1s.mean()), 4)])
            tbl = TableData(f"macro_bench_{i}", ["Model", "Macro Precision", "Macro Recall", "Macro F1"], rows)
        elif i < 8:
            # Classification report with exact per-class rows + Macro avg & Weighted avg rows
            ps = np.array([0.92, 0.45, 0.85, 0.60])
            rs = np.array([0.88, 0.80, 0.40, 0.90])
            sup = np.array([100, 30, 50, 20], dtype=float)
            f1s = 2.0 * ps * rs / (ps + rs)
            rows = [[f"Class_{c}", round(float(ps[c]), 4), round(float(rs[c]), 4), round(float(f1s[c]), 4)] for c in range(4)]
            rows.append(["macro avg", round(float(ps.mean()), 4), round(float(rs.mean()), 4), round(float(f1s.mean()), 4)])
            w = sup / sup.sum()
            rows.append(["weighted avg", round(float(np.sum(w * ps)), 4), round(float(np.sum(w * rs)), 4), round(float(np.sum(w * f1s)), 4)])
            tbl = TableData(f"cls_report_{i}", ["Class", "Precision", "Recall", "F1-score"], rows)
        else:
            # 5-fold Mean ± SD rows where mean(F1_k) < H(mean(P_k), mean(R_k))
            rows = []
            for m in range(3):
                ps = rng.uniform(0.50, 0.95, size=5)
                rs = rng.uniform(0.45, 0.94, size=5)
                f1s = 2.0 * ps * rs / (ps + rs)
                rows.append([
                    f"Method_{m}",
                    f"{ps.mean():.3f} ± {ps.std():.3f}",
                    f"{rs.mean():.3f} ± {rs.std():.3f}",
                    f"{f1s.mean():.3f} ± {f1s.std():.3f}",
                ])
            tbl = TableData(f"kfold_pm_{i}", ["Model", "Precision", "Recall", "F1"], rows)
        _eval(f"AICV004_clean_macro_{i:02d}", False, "clean", "legitimate_macro_or_mean_jensen_gap", tbl)

    # 10 Clean CV/NLP/Speech bounded benchmark tables ([0,1] & [0,100]% + valid negative SSIM & rescaled BERTScore)
    clean_metric_tables = [
        TableData("cv_det_unit", ["Model", "mAP", "mAP50", "AP", "IoU", "mIoU", "Dice"], [["YOLOv8", 0.528, 0.698, 0.512, 0.742, 0.710, 0.831], ["DETR", 0.449, 0.647, 0.433, 0.695, 0.668, 0.799]]),
        TableData("cv_det_pct", ["Model", "mAP (%)", "mIoU (%)", "Top-1 (%)", "Top-5 (%)"], [["Swin-L", 57.1, 53.5, 87.3, 98.2], ["ConvNeXt", 55.8, 52.1, 86.6, 97.9]]),
        TableData("nlp_gen_unit", ["Model", "BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR", "BERTScore"], [["BART", 0.342, 0.441, 0.212, 0.409, 0.388, 0.892], ["T5", 0.358, 0.452, 0.221, 0.418, 0.401, 0.901]]),
        TableData("nlp_gen_pct", ["Model", "BLEU-4", "ROUGE-L", "Exact Match", "EM", "F1"], [["Llama-3", 38.4, 46.2, 74.5, 74.5, 82.1], ["Mistral", 35.9, 44.0, 71.2, 71.2, 79.6]]),
        TableData("cls_auc_unit", ["Model", "Accuracy", "AUC", "AUROC", "AUPRC"], [["RoBERTa", 0.912, 0.954, 0.954, 0.928], ["DeBERTa", 0.928, 0.963, 0.963, 0.941]]),
        TableData("cls_pct_inline", ["Model", "Accuracy", "Top-1", "Top-5"], [["ViT-B", "81.8%", "81.8%", "95.9%"], ["ResNet50", "76.1%", "76.1%", "92.9%"]]),
        TableData("ir_metrics", ["Retriever", "MRR", "NDCG@10", "Recall@10", "Pass@1"], [["ColBERT", 0.412, 0.528, 0.841, 0.615], ["DPR", 0.365, 0.471, 0.789, 0.540]]),
        TableData("img_ssim_neg", ["Method", "SSIM", "PSNR"], [["NoisyBase", -0.12, 14.2], ["RestoreNet", 0.934, 34.8]]),
        TableData("bertscore_rescaled", ["Model", "BERTScore_rescaled", "ROUGE-1"], [["WeakBase", -0.045, 0.182], ["StrongLLM", 0.612, 0.485]]),
        TableData("zero_edge_valid", ["Model", "Accuracy", "F1", "mAP", "BLEU"], [["Random", 0.0, 0.0, 0.0, 0.0], ["Oracle", 1.0, 1.0, 1.0, 1.0]]),
    ]
    for i, tbl in enumerate(clean_metric_tables):
        _eval(f"AICV004_clean_bounds_{i:02d}", False, "clean", tbl.name, tbl)

    # 10 Legitimately signed / unbounded AI metric columns
    signed_tables = [
        TableData("ablation_delta", ["Ablation", "Delta_F1", "Acc_Gain", "Improvement", "BLEU_diff"], [["-Attn", -0.042, -3.1, -0.05, -2.4], ["+Pretrain", +0.068, +4.2, +0.07, +3.9]]),
        TableData("asr_wer_high", ["Model", "WER", "CER", "Perplexity"], [["NoisyASR", 118.4, 62.5, 48.2], ["Whisper", 6.2, 2.1, 12.4]]),
        TableData("gen_fid_ppl", ["Model", "FID", "FID_diff", "PPL", "ELBO", "KL_div"], [["GAN-v1", 24.5, -5.2, 31.4, -142.3, 18.4], ["Diff-v2", 4.1, -20.4, 14.2, -98.1, 6.2]]),
        TableData("rlhf_rewards", ["Policy", "reward", "advantage", "log_prob", "logit"], [["SFT", -1.42, -0.35, -4.21, -2.18], ["PPO", 2.85, 1.12, -3.05, 4.12]]),
        TableData("emb_cosine", ["Pair", "cos_sim", "cosine_similarity", "zscore", "embedding"], [["A-B", -0.42, -0.42, -1.85, -0.94], ["A-C", 0.87, 0.87, 2.14, 1.33]]),
        TableData("loss_curves", ["Epoch", "train_loss", "val_loss", "test_loss", "lr"], [[1, 2.45, 2.12, 2.15, 0.001], [10, 0.31, 0.42, 0.45, 0.0001]]),
        TableData("cider_caption", ["Model", "CIDEr", "BLEU-4", "METEOR"], [["BLIP-2", 1.452, 0.437, 0.319], ["GIT", 1.384, 0.421, 0.308]]),
        TableData("signed_drop_margin", ["Model", "Acc_drop", "F1_margin", "Score_change", "Bias"], [["RobNet", -0.15, -0.08, -2.4, -0.03], ["BaseNet", -0.32, -0.19, -8.1, 0.05]]),
        TableData("pm_delta_header", ["Model", "F1 +/-", "ΔAccuracy", "Accuracy_err"], [["M1", -0.03, -1.8, -0.02], ["M2", 0.04, 2.3, 0.01]]),
        TableData("runtime_profile", ["Model", "Latency", "FPS", "FLOPs", "Params", "Accuracy"], [["MobileNet", 4.2, 238.0, 300.0, 3.5, 0.721], ["ResNet50", 12.5, 80.0, 4100.0, 25.6, 0.761]]),
    ]
    for i, tbl in enumerate(signed_tables):
        _eval(f"AICV004_clean_signed_{i:02d}", False, "clean", tbl.name, tbl)

    # 6 Ambiguous header guards & clean transposed metric tables
    ambig_tables = [
        TableData("features_f1_f2", ["sample_id", "f1", "f2", "f3", "y"], [["S1", 2.45, -1.32, 8.91, 0], ["S2", -3.10, 4.22, 1.05, 1]]),
        TableData("bio_em_standalone", ["Specimen", "EM", "Intensity"], [["Cell1", 245.0, 12.4], ["Cell2", 310.2, 15.1]]),
        TableData("chem_ap_standalone", ["Sample", "AP", "Temp"], [["A1", 124.5, 37.0], ["A2", 98.2, 37.0]]),
        TableData("transposed_exact_unit", ["Metric", "ResNet50", "ViT-B"], [["Precision", 0.850, 0.900], ["Recall", 0.800, 0.860], ["F1", 0.8242, 0.8795], ["Accuracy", 0.840, 0.892]]),
        TableData("transposed_exact_pct", ["Metric", "BERT", "RoBERTa"], [["Precision (%)", 84.0, 88.0], ["Recall (%)", 80.0, 86.0], ["F1 (%)", 82.0, 87.0], ["Exact Match (%)", 76.5, 81.2]]),
        TableData("transposed_macro_clean", ["Metric", "Model_A", "Model_B"], [["Macro Precision", 0.820, 0.860], ["Macro Recall", 0.780, 0.840], ["Macro F1", 0.765, 0.815]]),
    ]
    for i, tbl in enumerate(ambig_tables):
        _eval(f"AICV004_clean_ambig_{i:02d}", False, "clean", tbl.name, tbl)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 18 Binary/micro/per-class P/R/F1 identity violations (6 mild, 6 moderate, 6 severe)
    prf_fault_specs = [
        # 6 mild (~0.025..0.04 off on unit, ~2.5..4.0 off on pct)
        ("mild", False, False, 0.840, 0.760, 0.830),
        ("mild", False, False, 0.900, 0.800, 0.820),
        ("mild", False, False, 0.750, 0.750, 0.780),
        ("mild", True, False, 84.0, 76.0, 83.2),
        ("mild", True, False, 91.2, 82.4, 83.0),
        ("mild", False, True, 0.860, 0.780, 0.850),
        # 6 moderate (~0.06..0.12 off on unit, ~6..12 off on pct)
        ("moderate", False, False, 0.800, 0.700, 0.820),
        ("moderate", False, False, 0.880, 0.620, 0.810),
        ("moderate", False, False, 0.720, 0.680, 0.610),
        ("moderate", True, False, 80.0, 70.0, 83.5),
        ("moderate", True, False, 85.0, 65.0, 82.0),
        ("moderate", True, True, 82.0, 72.0, 84.0),
        # 6 severe (>0.15 off or wildly impossible)
        ("severe", False, False, 0.650, 0.600, 0.880),
        ("severe", False, False, 0.900, 0.500, 0.920),
        ("severe", False, False, 0.550, 0.450, 0.790),
        ("severe", True, False, 68.0, 62.0, 89.5),
        ("severe", True, False, 92.0, 48.0, 91.0),
        ("severe", False, True, 0.620, 0.580, 0.860),
    ]
    for i, (inten, is_pct, transposed, p, r, bad_f1) in enumerate(prf_fault_specs):
        if transposed:
            sfx = " (%)" if is_pct else ""
            tbl = TableData(
                f"bad_trans_prf_{i}",
                ["Metric", "Baseline", "Proposed"],
                [
                    [f"Precision{sfx}", 80.0 if is_pct else 0.800, p],
                    [f"Recall{sfx}", 80.0 if is_pct else 0.800, r],
                    [f"F1{sfx}", 80.0 if is_pct else 0.800, bad_f1],
                ],
            )
        else:
            hdrs = ["Model", "Precision (%)", "Recall (%)", "F1 (%)"] if is_pct else ["Model", "Precision", "Recall", "F1"]
            if i % 3 == 2 and not is_pct:
                hdrs = ["Model", "P", "R", "F1"]
            tbl = TableData(
                f"bad_prf_{i}",
                hdrs,
                [
                    ["Baseline", 80.0 if is_pct else 0.800, 80.0 if is_pct else 0.800, 80.0 if is_pct else 0.800],
                    ["Proposed", p, r, bad_f1],
                ],
            )
        _eval(f"AICV004_fault_prf_{i:02d}", True, inten, f"prf1_identity_{'trans' if transposed else 'col'}", tbl)

    # 10 Mathematically IMPOSSIBLE Macro/Weighted F1 violations (4 mild, 3 moderate, 3 severe)
    macro_faults = [
        ("mild", "Macro-F1 > max(P,R) unit", ["Model", "Macro Precision", "Macro Recall", "Macro F1"], [["NetA", 0.780, 0.810, 0.845]]),
        ("mild", "Weighted-F1 > max(P,R) unit", ["Model", "Weighted Precision", "Weighted Recall", "Weighted F1"], [["NetB", 0.820, 0.790, 0.855]]),
        ("mild", "Macro-F1 > max(P,R) pct", ["Model", "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)"], [["NetC", 76.0, 80.0, 83.8]]),
        ("mild", "Macro-F1 > 2*min(P,R) unit", ["Model", "Macro Precision", "Macro Recall", "Macro F1"], [["NetD", 0.250, 0.900, 0.560]]),
        ("moderate", "Macro-F1 > max(P,R) report", ["Class", "Precision", "Recall", "F1-score"], [["Class0", 0.80, 0.80, 0.80], ["macro avg", 0.740, 0.780, 0.860]]),
        ("moderate", "Weighted-F1 > max(P,R) report", ["Class", "Precision", "Recall", "F1-score"], [["Class0", 0.80, 0.80, 0.80], ["weighted avg", 0.750, 0.710, 0.840]]),
        ("moderate", "Macro-F1 > 2*min(P,R) pct", ["Model", "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)"], [["NetE", 20.0, 85.0, 52.0]]),
        ("severe", "Macro-F1 >> max(P,R) unit", ["Model", "Macro Precision", "Macro Recall", "Macro F1"], [["NetF", 0.620, 0.680, 0.910]]),
        ("severe", "Macro-F1 >> max(P,R) pct", ["Model", "Macro Precision (%)", "Macro Recall (%)", "Macro F1 (%)"], [["NetG", 64.0, 66.0, 92.5]]),
        ("severe", "Mean±SD F1 >> max(P,R)", ["Model", "Precision", "Recall", "F1"], [["NetH", "0.700 ± 0.020", "0.720 ± 0.015", "0.910 ± 0.010"]]),
    ]
    for i, (inten, st, hdrs, rows) in enumerate(macro_faults):
        _eval(f"AICV004_fault_macro_{i:02d}", True, inten, st, TableData(f"bad_macro_{i}", hdrs, rows))

    # 22 Out-of-bounds AI benchmark metrics (7 mild, 8 moderate, 7 severe)
    oob_faults: list[tuple[str, str, TableData]] = [
        # 7 mild (just outside [0,1] or [0,100]%)
        ("mild", "acc_gt_1", TableData("b0", ["Model", "Accuracy", "AUC"], [["M1", 0.85, 0.88], ["M2", 1.03, 0.91]])),
        ("mild", "f1_gt_100_pct", TableData("b1", ["Model", "F1 (%)"], [["M1", 88.2], ["M2", 101.4]])),
        ("mild", "map_neg", TableData("b2", ["Model", "mAP", "mAP50"], [["M1", -0.02, 0.65], ["M2", 0.45, 0.70]])),
        ("mild", "miou_gt_1", TableData("b3", ["Model", "mIoU"], [["M1", 0.74], ["M2", 1.04]])),
        ("mild", "bleu_gt_100", TableData("b4", ["Model", "BLEU-4"], [["M1", 34.5], ["M2", 102.1]])),
        ("mild", "top1_gt_100", TableData("b5", ["Model", "Top-1 (%)", "Top-5 (%)"], [["M1", 101.2, 98.5], ["M2", 82.0, 96.0]])),
        ("mild", "auroc_gt_1", TableData("b6", ["Model", "AUROC", "AUPRC"], [["M1", 0.91, 0.84], ["M2", 1.025, 0.88]])),
        # 8 moderate
        ("moderate", "dice_neg", TableData("b7", ["Model", "Dice", "IoU"], [["UNet", -0.14, 0.68], ["SegFormer", 0.86, 0.75]])),
        ("moderate", "rouge_l_gt_1", TableData("b8", ["Model", "ROUGE-1", "ROUGE-L"], [["BART", 0.44, 0.41], ["Broken", 0.51, 1.18]])),
        ("moderate", "bertscore_gt_1", TableData("b9", ["Model", "BERTScore", "METEOR"], [["M1", 0.89, 0.42], ["M2", 1.12, 0.45]])),
        ("moderate", "em_gt_1", TableData("b10", ["Model", "EM", "F1"], [["QA1", 0.78, 0.84], ["QA2", 1.15, 0.89]])),
        ("moderate", "auprc_neg", TableData("b11", ["Model", "AUROC", "AUPRC"], [["M1", 0.88, -0.08], ["M2", 0.85, 0.72]])),
        ("moderate", "meteor_gt_1", TableData("b12", ["Model", "METEOR", "BLEU"], [["M1", 0.38, 0.32], ["M2", 1.16, 0.35]])),
        ("moderate", "top5_neg", TableData("b13", ["Model", "Top-1", "Top-5"], [["M1", 75.2, -3.5], ["M2", 78.4, 94.1]])),
        ("moderate", "ssim_gt_1", TableData("b14", ["Model", "SSIM", "PSNR"], [["M1", 0.92, 32.1], ["M2", 1.14, 35.0]])),
        # 7 severe
        ("severe", "acc_135_pct", TableData("b15", ["Model", "Accuracy (%)"], [["M1", 84.2], ["M2", 135.8]])),
        ("severe", "precision_neg_04", TableData("b16", ["Model", "Precision", "Recall"], [["M1", -0.40, 0.80], ["M2", 0.82, 0.79]])),
        ("severe", "recall_gt_150", TableData("b17", ["Model", "Recall (%)"], [["M1", 79.0], ["M2", 154.0]])),
        ("severe", "exact_match_140", TableData("b18", ["Model", "Exact Match (%)"], [["M1", 72.1], ["M2", 140.0]])),
        ("severe", "ap_neg_ctx", TableData("b19", ["Model", "mAP", "AP", "IoU"], [["Det1", 0.48, -0.35, 0.65], ["Det2", 0.51, 0.49, 0.69]])),
        ("severe", "bleu_neg", TableData("b20", ["Model", "BLEU", "ROUGE-2"], [["MT1", -12.4, 28.5], ["MT2", 34.2, 31.0]])),
        ("severe", "transposed_oob_row", TableData("b21", ["Metric", "ResNet", "Swin"], [["Accuracy", 0.81, 1.24], ["mIoU", 0.71, 0.79]])),
    ]
    for i, (inten, st, tbl) in enumerate(oob_faults):
        _eval(f"AICV004_fault_oob_{i:02d}", True, inten, st, tbl)

    return records


def _summarize(mod_name: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in recs if r["ground_truth_faulty"] and r["predicted_faulty"])
    fp = sum(1 for r in recs if (not r["ground_truth_faulty"]) and r["predicted_faulty"])
    tn = sum(1 for r in recs if (not r["ground_truth_faulty"]) and (not r["predicted_faulty"]))
    fn = sum(1 for r in recs if r["ground_truth_faulty"] and (not r["predicted_faulty"]))

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    rts = [r["runtime_ms"] for r in recs]

    by_intensity: dict[str, dict[str, Any]] = {}
    for inten in ("mild", "moderate", "severe"):
        sub = [r for r in recs if r["intensity"] == inten]
        det = sum(1 for r in sub if r["predicted_faulty"])
        by_intensity[inten] = {
            "n": len(sub),
            "detected": det,
            "sensitivity": round(det / len(sub), 4) if sub else None,
        }

    return {
        "module": mod_name,
        "n_cases": len(recs),
        "n_clean": tn + fp,
        "n_faulty": tp + fn,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "median_runtime_ms": round(float(np.median(rts)), 4),
        "p95_runtime_ms": round(float(np.percentile(rts, 95)), 4),
        "mean_runtime_ms": round(float(np.mean(rts)), 4),
        "by_intensity": by_intensity,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    profile = load_profile_by_name("ai_cv_nlp")
    t_all = time.perf_counter()

    r1 = run_aicv001_benchmark(rng)
    r2 = run_aicv002_benchmark(rng)
    r3 = run_aicv003_benchmark(rng)
    r4 = run_aicv004_benchmark(rng, profile)

    all_recs = r1 + r2 + r3 + r4
    summaries = [
        _summarize("AICV-001", r1),
        _summarize("AICV-002", r2),
        _summarize("AICV-003", r3),
        _summarize("AICV-004", r4),
    ]
    overall = _summarize("OVERALL", all_recs)
    wall_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "aicv_benchmark_results.json"
    csv_path = out_dir / "aicv_benchmark_summary.csv"

    errors = [r for r in all_recs if r["ground_truth_faulty"] != r["predicted_faulty"]]
    payload = {
        "benchmark": "sciaudit_ai_cv_nlp_400_v1",
        "domain": "ai_cv_nlp",
        "seed": SEED,
        "total_cases": len(all_recs),
        "total_wall_ms": wall_ms,
        "overall": overall,
        "modules": {s["module"]: s for s in summaries},
        "errors": errors,
        "cases": all_recs,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "module", "n_cases", "n_clean", "n_faulty", "TP", "FP", "TN", "FN",
        "sensitivity", "specificity", "precision", "f1",
        "median_runtime_ms", "p95_runtime_ms", "mean_runtime_ms",
        "mild_sensitivity", "moderate_sensitivity", "severe_sensitivity",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for s in summaries + [overall]:
            w.writerow(
                {
                    "module": s["module"],
                    "n_cases": s["n_cases"],
                    "n_clean": s["n_clean"],
                    "n_faulty": s["n_faulty"],
                    "TP": s["TP"],
                    "FP": s["FP"],
                    "TN": s["TN"],
                    "FN": s["FN"],
                    "sensitivity": s["sensitivity"],
                    "specificity": s["specificity"],
                    "precision": s["precision"],
                    "f1": s["f1"],
                    "median_runtime_ms": s["median_runtime_ms"],
                    "p95_runtime_ms": s["p95_runtime_ms"],
                    "mean_runtime_ms": s["mean_runtime_ms"],
                    "mild_sensitivity": s["by_intensity"]["mild"]["sensitivity"],
                    "moderate_sensitivity": s["by_intensity"]["moderate"]["sensitivity"],
                    "severe_sensitivity": s["by_intensity"]["severe"]["sensitivity"],
                }
            )

    print(f"SciAudit [ai_cv_nlp] | 400-Case Synthetic Fault Benchmark (seed={SEED}) | wall={wall_ms:.1f} ms")
    print(f"{'Rule':<10} {'N':>4} {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3} {'Prec':>7} {'Rec':>7} {'Spec':>7} {'F1':>7} {'Med(ms)':>8} {'P95(ms)':>8}")
    print("-" * 84)
    for s in summaries + [overall]:
        print(
            f"{s['module']:<10} {s['n_cases']:>4} {s['TP']:>3} {s['FP']:>3} {s['TN']:>3} {s['FN']:>3} "
            f"{s['precision']:>7.4f} {s['sensitivity']:>7.4f} {s['specificity']:>7.4f} {s['f1']:>7.4f} "
            f"{s['median_runtime_ms']:>8.3f} {s['p95_runtime_ms']:>8.3f}"
        )
    if errors:
        print(f"\nMisclassified cases ({len(errors)}):")
        for e in errors:
            print(f"  - {e['case_id']} ({e['subtype']}, gt={e['ground_truth_faulty']}, pred={e['predicted_faulty']}, rules={e['rule_ids']})")
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")

    if overall["FP"] > 0 or overall["f1"] < 0.99:
        sys.exit(1)


if __name__ == "__main__":
    main()
