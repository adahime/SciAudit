"""Comprehensive unit & integration tests for Discipline #6 (`ai_cv_nlp`).

Covers:
  - Declarative `ai_cv_nlp.yaml` axiom card loading & strict zero heavy dependencies
  - Repo DNA Auto-Profiler routing (pure CV, NLP/LLM, GNN, Speech activation AND
    strict non-hijacking on pure clinical, materials_chem, omics_bio, and general_ml repos)
  - AICV-001: Pre-split SMOTE/oversampling, vectorizers/tokenizers/vocab/embeddings,
              offline augmentation expansion loops vs Pipeline/train-only/online Dataset shields
  - AICV-002: Test-gated checkpointing/scheduler/HPO (PyTorch, Lightning, HuggingFace Trainer),
              ConcatDataset/concatenate_datasets mixing, val=test alias, missing eval()+no_grad()
              with BN/Dropout vs clean val-gating, TTA/MC-Dropout/FGSM, eval()/no_grad() shields
  - AICV-003: Cross-split duplicates & conflicting-label clones across CSV/TSV/XLSX & JSONL/NDJSON
              vs clean COCO multi-box, repeated prompt templates, short tokens, sequential split IDs
  - AICV-004: P/R/F1 harmonic-mean identity with Macro-F1 Jensen guard & bounded AI benchmark
              metric axioms + STAT-006 always-on verification
  - End-to-end `audit_directory(..., profiles="auto")` and CLI `python -m sciaudit scan`
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sciaudit import (
    CodeDocument,
    TableData,
    audit_directory,
    audit_table_stats,
    discover_builtin_profiles,
    list_registered_domains,
    profile_directory,
)
from sciaudit.domains.ai_cv_nlp import (
    audit_aicv_split_tables,
    check_aicv001_code,
    check_aicv002_code,
    check_aicv003_tabular,
    check_aicv004_tabular,
)
from sciaudit.io_utils import write_xlsx
from sciaudit.profiles.loader import load_profile_by_name


class TestAiCvNlpProfileAndAutoProfiler(unittest.TestCase):
    def test_profile_yaml_loads_without_pyyaml_and_never_hijacks_generic_torch(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("ai_cv_nlp", profiles)
        p = load_profile_by_name("ai_cv_nlp")
        self.assertEqual(p.name, "ai_cv_nlp")
        self.assertEqual(p.domain_plugin, "ai_cv_nlp")
        self.assertEqual(set(p.enabled_primitives), {"taint_ast", "leakage", "statcheck", "contract"})

        # NEVER put generic torch or sklearn in unconditional detect_imports!
        low_imports = {x.lower() for x in p.detect_imports}
        self.assertNotIn("torch", low_imports)
        self.assertNotIn("sklearn", low_imports)
        self.assertNotIn("scikit_learn", low_imports)

        for req in ("torchvision", "timm", "albumentations", "detectron2", "mmdet", "ultralytics", "transformers", "peft", "diffusers", "torchaudio", "spacy", "nltk", "sentence_transformers", "fairseq", "espnet", "speechbrain", "kornia", "open_clip", "vllm", "trl", "gensim", "tokenizers"):
            self.assertIn(req, p.detect_imports)
        for cond in ("torch_geometric", "dgl", "cv2", "PIL", "librosa", "soundfile", "faiss", "optuna", "wandb", "pytorch_lightning", "lightning", "datasets", "deepspeed"):
            self.assertIn(cond, p.conditional_imports)
        low_spec = set(p.extra.get("low_specificity_columns", []))
        for col in ("label", "text", "sample_id", "filename", "split", "f1", "accuracy", "precision", "recall"):
            self.assertIn(col, low_spec)
        for sc in ("logit", "log_prob", "cos_sim", "cosine_similarity", "delta", "diff", "zscore", "reward", "advantage", "kl_div", "elbo", "fid_diff", "embedding"):
            self.assertIn(sc, p.signed_unbounded_columns)

    def test_zero_heavy_dependencies_in_aicv_files(self) -> None:
        engine_root = Path(__file__).resolve().parent.parent
        files = [
            *sorted((engine_root / "sciaudit" / "domains" / "ai_cv_nlp").glob("*.py")),
            engine_root / "benchmarks" / "run_aicv_benchmark.py",
            engine_root / "tests" / "test_ai_cv_nlp.py",
        ]
        forbidden = {
            "yaml", "pyyaml", "pandas", "scipy", "sklearn", "scikit_learn",
            "openpyxl", "xlrd", "torch", "torchvision", "transformers",
            "datasets", "requests", "cv2", "albumentations",
        }
        offenders: list[tuple[str, str]] = []
        for f in files:
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".")[0].lower()
                        if top in forbidden:
                            offenders.append((f.name, a.name))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0].lower()
                    if top in forbidden:
                        offenders.append((f.name, node.module))
        self.assertEqual(offenders, [], f"Forbidden imports detected: {offenders}")

    def test_auto_profiler_positive_cv_nlp_gnn_speech_and_cross_discipline_non_hijack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Pure CV repo -> ["ai_cv_nlp"]
            cv_dir = root / "pure_cv"
            cv_dir.mkdir()
            (cv_dir / "train_det.py").write_text(
                "import torchvision\nimport timm\nimport albumentations as A\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(cv_dir).active_profiles, ["ai_cv_nlp"])

            # 2. Pure NLP/LLM repo -> ["ai_cv_nlp"]
            nlp_dir = root / "pure_nlp"
            nlp_dir.mkdir()
            (nlp_dir / "finetune.py").write_text(
                "from transformers import AutoModelForCausalLM, AutoTokenizer\nfrom peft import LoraConfig\nfrom datasets import load_dataset\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(nlp_dir).active_profiles, ["ai_cv_nlp"])

            # 3. Pure CS GNN repo (PyG + Cora/Planetoid) -> ["ai_cv_nlp"]
            gnn_dir = root / "pure_gnn"
            gnn_dir.mkdir()
            (gnn_dir / "train_gnn.py").write_text(
                "import torch_geometric\nfrom torch_geometric.datasets import Planetoid\n"
                "dataset = Planetoid(root='/tmp/Cora', name='Cora')\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(gnn_dir).active_profiles, ["ai_cv_nlp"])

            # 4. Pure Speech repo -> ["ai_cv_nlp"]
            sp_dir = root / "pure_speech"
            sp_dir.mkdir()
            (sp_dir / "asr.py").write_text(
                "import torchaudio\nimport librosa\n# LibriSpeech ASR model\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(sp_dir).active_profiles, ["ai_cv_nlp"])

            # 5. Pure clinical repo with accuracy/precision/recall/f1/label/split CSV -> strictly ["clinical"]!
            clin_dir = root / "pure_clinical"
            clin_dir.mkdir()
            (clin_dir / "cox.py").write_text(
                "import torch\nfrom lifelines import CoxPHFitter\nimport optuna\nimport pytorch_lightning as pl\n",
                encoding="utf-8",
            )
            (clin_dir / "results.csv").write_text(
                "patient_id,egfr,creatinine,split,label,accuracy,precision,recall,f1\n"
                "P1,68,1.1,test,1,0.85,0.84,0.86,0.85\n",
                encoding="utf-8",
            )
            det_clin = profile_directory(clin_dir)
            self.assertEqual(det_clin.active_profiles, ["clinical"])
            self.assertNotIn("ai_cv_nlp", det_clin.active_profiles)

            # 6. Pure materials_chem repo with torch_geometric + GINConv + pytorch_lightning + local datasets -> strictly ["materials_chem"]!
            mat_dir = root / "pure_matchem"
            mat_dir.mkdir()
            (mat_dir / "gnn_crystal.py").write_text(
                "from rdkit import Chem\nimport torch_geometric\nfrom torch_geometric.nn import GINConv\n"
                "import pytorch_lightning as pl\nimport datasets\n"
                "def load_cif(band_gap, perplexity=30):\n    return band_gap\n",
                encoding="utf-8",
            )
            (mat_dir / "props.csv").write_text("mp_id,formula,band_gap,formation_energy\nmp-1,TiO2,3.1,-3.2\n", encoding="utf-8")
            det_mat = profile_directory(mat_dir)
            self.assertEqual(det_mat.active_profiles, ["materials_chem"])
            self.assertNotIn("ai_cv_nlp", det_mat.active_profiles)

            # 7. Pure omics_bio repo with scanpy + esm + deepspeed + torch + metrics CSV -> strictly ["omics_bio"]!
            om_dir = root / "pure_omics"
            om_dir.mkdir()
            (om_dir / "sc_train.py").write_text(
                "import scanpy as sc\nimport esm\nimport torch\nimport deepspeed\nimport wandb\n"
                "sc.tl.tsne(adata, perplexity=30)\n",
                encoding="utf-8",
            )
            (om_dir / "metrics.csv").write_text(
                "donor_id,gene_symbol,sample_id,accuracy,precision,recall,f1\nD1,TP53,S1,0.88,0.86,0.90,0.88\n",
                encoding="utf-8",
            )
            det_om = profile_directory(om_dir)
            self.assertEqual(det_om.active_profiles, ["omics_bio"])
            self.assertNotIn("ai_cv_nlp", det_om.active_profiles)

            # 8. Generic PyTorch + sklearn + local datasets repo -> strictly ["general_ml"]!
            gen_dir = root / "generic_torch"
            gen_dir.mkdir()
            (gen_dir / "main.py").write_text(
                "import torch\nimport sklearn\nimport datasets\nimport optuna\nimport pytorch_lightning as pl\n",
                encoding="utf-8",
            )
            (gen_dir / "table.csv").write_text("sample_id,f1,f2,label,split\n1,0.5,1.2,0,train\n", encoding="utf-8")
            det_gen = profile_directory(gen_dir)
            self.assertEqual(det_gen.active_profiles, ["general_ml"])

            # 9. Gate-4 Regression: Pure omics RNA-seq CSV (`transcript` column) -> strictly ["omics_bio"]!
            om_tx = root / "pure_omics_transcript"
            om_tx.mkdir()
            (om_tx / "deg.csv").write_text(
                "gene_id,transcript,log2fc,padj\nENSG00000141510,ENST00000269305,-2.4,1e-12\n",
                encoding="utf-8",
            )
            det_om_tx = profile_directory(om_tx)
            self.assertEqual(det_om_tx.active_profiles, ["omics_bio"])
            self.assertNotIn("ai_cv_nlp", det_om_tx.active_profiles)

            # 10. Gate-4 Regression: Pure clinical CXR (`img_path`/`image_path`/`image_id`) -> strictly ["clinical"]!
            clin_cxr = root / "pure_clinical_cxr"
            clin_cxr.mkdir()
            (clin_cxr / "cxr.csv").write_text(
                "patient_id,img_path,image_path,image_id,mortality_30d,age\n"
                "P001,cxr/001.dcm,cxr/001.dcm,IMG_1,0,67\n",
                encoding="utf-8",
            )
            det_cxr = profile_directory(clin_cxr)
            self.assertEqual(det_cxr.active_profiles, ["clinical"])
            self.assertNotIn("ai_cv_nlp", det_cxr.active_profiles)

            # 11. Gate-4 Regression: Pure clinical trial (`hypothesis` + code keywords) -> strictly ["clinical"]!
            clin_hyp = root / "pure_clinical_hypothesis"
            clin_hyp.mkdir()
            (clin_hyp / "stats.py").write_text(
                "from lifelines import CoxPHFitter\n"
                "hypothesis = 'null'\nexact_match = True\ntranscript = 'note'\nimg_path = 'a.png'\ntext = 'ok'\nfilename = 'f.csv'\n",
                encoding="utf-8",
            )
            (clin_hyp / "trial.csv").write_text(
                "patient_id,hypothesis,hazard_ratio,p_value\nP001,H0,1.42,0.012\n",
                encoding="utf-8",
            )
            det_hyp = profile_directory(clin_hyp)
            self.assertEqual(det_hyp.active_profiles, ["clinical"])
            self.assertNotIn("ai_cv_nlp", det_hyp.active_profiles)


class TestAICV001PreSplitLeakage(unittest.TestCase):
    def test_presplit_smote_vectorizers_tokenizers_and_augmentation_detected(self) -> None:
        leaky_snippets = [
            "X_res, y_res = SMOTE().fit_resample(X, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res)\n",
            "X_vec = TfidfVectorizer().fit_transform(texts)\nX_tr, X_te, y_tr, y_te = train_test_split(X_vec, y)\n",
            "X_tr, X_te = train_test_split(texts)\nvec = CountVectorizer()\nX_tr = vec.fit_transform(X_tr)\nX_te = vec.fit_transform(X_te)\n",
            "tok = Tokenizer()\ntok.fit_on_texts(all_texts)\nX_tr, X_te = train_test_split(all_texts)\n",
            "tok = ByteLevelBPETokenizer()\ntok.train(['corpus.txt'])\nX_tr, X_te = train_test_split(docs)\n",
            "SentencePieceTrainer.train(input='corpus.txt', model_prefix='m')\nsplits = ds.train_test_split(test_size=0.2)\n",
            "vocab = build_vocab_from_iterator(all_tokens)\ntr_ds, te_ds = random_split(full_ds, [800, 200])\n",
            "w2v = Word2Vec(all_sentences, vector_size=128)\nX_tr, X_te = train_test_split(all_sentences)\n",
            "aug = A.Compose([A.HorizontalFlip(p=1.0)])\naug_imgs = [aug(image=x)['image'] for x in images]\nX_all = images + aug_imgs\nX_tr, X_te = train_test_split(X_all)\n",
            "X_mix, y_mix = mixup_data(X, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_mix, y_mix)\n",
        ]
        for idx, src in enumerate(leaky_snippets):
            alerts = check_aicv001_code(CodeDocument(f"leaky_{idx}.py", "python", src))
            self.assertTrue(any(a.rule_id == "AICV-001" for a in alerts), f"Missed AICV-001 on snippet {idx}")

    def test_clean_pipeline_dataset_getitem_and_postsplit_zero_fp(self) -> None:
        clean_snippets = [
            "pipe = ImbPipeline([('tfidf', TfidfVectorizer()), ('smote', SMOTE()), ('clf', LinearSVC())])\nscores = cross_val_score(pipe, texts, y, cv=5)\n",
            "X_train, X_test = train_test_split(texts, test_size=0.2)\nvec = TfidfVectorizer()\nX_train_v = vec.fit_transform(X_train)\nX_test_v = vec.transform(X_test)\n",
            "train_transform = A.Compose([A.HorizontalFlip(p=0.5)])\nclass MyDS(Dataset):\n    def __getitem__(self, idx):\n        return train_transform(image=self.imgs[idx])['image']\n",
            "for xb, yb in train_loader:\n    xb, ya, yb, lam = mixup_data(xb, yb)\n",
            "if False:\n    X_r, y_r = SMOTE().fit_resample(X, y)\n    X_tr, X_te = train_test_split(X_r, y_r)\n",
        ]
        for idx, src in enumerate(clean_snippets):
            alerts = check_aicv001_code(CodeDocument(f"clean_{idx}.py", "python", src))
            self.assertEqual(alerts, [], f"Unexpected FP on clean snippet {idx}: {alerts}")

    def test_stochastic_training_aug_on_test_dataset_and_shields(self) -> None:
        leaky_cases = [
            (
                "train_tf_on_train_false.py",
                "from torchvision import transforms, datasets\n"
                "train_transform = transforms.Compose([\n"
                "    transforms.RandomResizedCrop(224),\n"
                "    transforms.RandomHorizontalFlip(),\n"
                "    transforms.ToTensor(),\n"
                "])\n"
                "test_ds = datasets.CIFAR10('./data', train=False, transform=train_transform)\n",
            ),
            (
                "shared_transform_on_test_dataset.py",
                "from torchvision import transforms, datasets\n"
                "transform = transforms.Compose([\n"
                "    transforms.ColorJitter(brightness=0.2, contrast=0.2),\n"
                "    transforms.RandomRotation(15),\n"
                "    transforms.ToTensor(),\n"
                "])\n"
                "train_dataset = datasets.ImageFolder('data/train', transform=transform)\n"
                "test_dataset = datasets.ImageFolder('data/test', transform=transform)\n",
            ),
            (
                "split_test_randaugment.py",
                "from torchvision import transforms\n"
                "aug_tf = transforms.Compose([\n"
                "    transforms.RandAugment(),\n"
                "    transforms.RandomErasing(p=0.25),\n"
                "    transforms.ToTensor(),\n"
                "])\n"
                "ds = FoodDataset(root='./data', split='test', transform=aug_tf)\n",
            ),
            (
                "split_test_autoaugment_and_affine.py",
                "from torchvision import transforms\n"
                "tf = transforms.Compose([\n"
                "    transforms.AutoAugment(),\n"
                "    transforms.TrivialAugmentWide(),\n"
                "    transforms.RandomAffine(degrees=10),\n"
                "    transforms.RandomVerticalFlip(),\n"
                "])\n"
                "eval_ds = CustomDS(root='./data', split='test', transform=tf)\n",
            ),
            (
                "inline_stochastic_compose_train_false.py",
                "from torchvision import transforms, datasets\n"
                "ds = datasets.CIFAR100('./data', train=False, transform=transforms.Compose([\n"
                "    transforms.RandomHorizontalFlip(),\n"
                "    transforms.ToTensor(),\n"
                "]))\n",
            ),
        ]
        for fname, src in leaky_cases:
            alerts = check_aicv001_code(CodeDocument(fname, "python", src))
            self.assertTrue(
                any(
                    a.rule_id == "AICV-001"
                    and a.evidence.get("leakage_type") == "stochastic_aug_on_test_dataset"
                    for a in alerts
                ),
                f"Missed AICV-001 stochastic_aug_on_test_dataset on {fname}: {alerts}",
            )

        clean_cases = [
            (
                "clean_deterministic_centercrop.py",
                "from torchvision import transforms, datasets\n"
                "test_transform = transforms.Compose([\n"
                "    transforms.Resize(256),\n"
                "    transforms.CenterCrop(224),\n"
                "    transforms.ToTensor(),\n"
                "    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),\n"
                "])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=test_transform)\n",
            ),
            (
                "clean_train_true_only.py",
                "from torchvision import transforms, datasets\n"
                "train_transform = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor()])\n"
                "test_transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])\n"
                "train_dataset = datasets.CIFAR10('./data', train=True, transform=train_transform)\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=test_transform)\n",
            ),
            (
                "clean_reassigned_transform.py",
                "from torchvision import transforms, datasets\n"
                "transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])\n"
                "train_dataset = datasets.CIFAR10('./data', train=True, transform=transform)\n"
                "transform = transforms.Compose([transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=transform)\n",
            ),
            (
                "clean_disabled_p_zero.py",
                "from torchvision import transforms, datasets\n"
                "tf = transforms.Compose([transforms.RandomHorizontalFlip(p=0.0), transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=tf)\n",
            ),
            (
                "clean_tta_eval.py",
                "# Test-time augmentation (TTA) evaluation\n"
                "tta_transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=tta_transform)\n",
            ),
            (
                "clean_mc_dropout.py",
                "# Monte Carlo Dropout uncertainty estimation (mc_dropout)\n"
                "tf = transforms.Compose([transforms.ColorJitter(0.2), transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=tf)\n",
            ),
            (
                "clean_simclr_contrastive.py",
                "# SimCLR contrastive representation evaluation\n"
                "simclr_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.ColorJitter(0.4), transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=simclr_tf)\n",
            ),
            (
                "clean_moco_byol_dino.py",
                "# DINO multi-view dataset setup\n"
                "tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor()])\n"
                "test_dataset = datasets.ImageFolder('data/test', transform=tf)\n",
            ),
            (
                "clean_diffusion_ddpm.py",
                "from diffusers import DDPMScheduler\n"
                "tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=tf)\n",
            ),
            (
                "clean_adversarial_pgd.py",
                "# PGD adversarial robustness benchmark\n"
                "tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])\n"
                "test_dataset = datasets.CIFAR10('./data', train=False, transform=tf)\n",
            ),
            (
                "clean_corrupt_test_c.py",
                "def eval_test_c(model):\n"
                "    tf = transforms.Compose([transforms.RandomRotation(10), transforms.ToTensor()])\n"
                "    test_dataset = datasets.CIFAR10('./data', train=False, transform=tf)\n",
            ),
        ]
        for fname, src in clean_cases:
            alerts = check_aicv001_code(CodeDocument(fname, "python", src))
            self.assertEqual(alerts, [], f"Unexpected AICV-001 FP on {fname}: {alerts}")


class TestAICV002TestSelectionAndEvalMode(unittest.TestCase):
    def test_pytorch_lightning_hf_concat_val_alias_and_missing_eval_detected(self) -> None:
        leaky_p0 = [
            "best_acc = 0.0\nfor ep in range(20):\n    test_acc = evaluate(model, test_loader)\n    if test_acc > best_acc:\n        best_acc = test_acc\n        torch.save(model.state_dict(), 'best.pt')\n",
            "scheduler.step(test_loss)\n",
            "def objective(trial):\n    return eval_acc(train_m(trial.suggest_float('lr', 1e-4, 1e-2)), test_loader)\n",
            "trainer.fit(lit_model, train_dataloaders=train_loader, val_dataloaders=test_loader)\n",
            "ckpt = ModelCheckpoint(monitor='test_loss')\n",
            "class Lit(LightningModule):\n    def test_step(self, batch, idx):\n        self.log('val_loss', loss)\n",
            "args = TrainingArguments(output_dir='o', load_best_model_at_end=True)\ntrainer = Trainer(model=m, args=args, train_dataset=ds['train'], eval_dataset=ds['test'])\ntrainer.train()\n",
            "mixed = ConcatDataset([train_dataset, test_dataset])\n",
            "full = concatenate_datasets([ds['train'], ds['test']])\n",
            "val_loader = test_loader\n",
        ]
        for idx, src in enumerate(leaky_p0):
            alerts = check_aicv002_code(CodeDocument(f"bad2_{idx}.py", "python", src))
            self.assertTrue(any(a.rule_id == "AICV-002" and a.priority == "P0" for a in alerts), f"Missed P0 AICV-002 on {idx}")

        missing_eval = (
            "class ResNet(nn.Module):\n"
            "    def __init__(self):\n"
            "        self.bn = nn.BatchNorm2d(64)\n"
            "        self.drop = nn.Dropout(0.5)\n"
            "def evaluate(model, test_loader):\n"
            "    for x, y in test_loader:\n"
            "        out = model(x)\n"
        )
        alerts_me = check_aicv002_code(CodeDocument("eval_bug.py", "python", missing_eval))
        self.assertTrue(any(a.rule_id == "AICV-002" and a.priority == "P1" for a in alerts_me))

    def test_clean_val_gating_tta_and_eval_nograd_zero_fp(self) -> None:
        clean_cases = [
            ("val_log_test.py", "best_val = 0.0\nfor ep in range(20):\n    val_acc = eval_m(model, val_loader)\n    test_acc = eval_m(model, test_loader)\n    if val_acc > best_val:\n        best_val = val_acc\n        final_test = test_acc\n        torch.save(model.state_dict(), 'best.pt')\n"),
            ("hf_clean.py", "args = TrainingArguments(output_dir='o', load_best_model_at_end=True)\ntrainer = Trainer(model=m, args=args, train_dataset=train_ds, eval_dataset=val_ds)\ntrainer.train()\npreds = trainer.predict(test_ds)\n"),
            ("hf_eval_only.py", "args = TrainingArguments(output_dir='o', do_train=False)\ntrainer = Trainer(model=m, args=args, eval_dataset=test_ds)\ntrainer.evaluate()\n"),
            ("concat_tr_val.py", "ds = ConcatDataset([train_dataset, val_dataset])\n"),
            ("clean_eval_mode.py", "class Net(nn.Module):\n    def __init__(self): self.bn = nn.BatchNorm2d(16)\ndef evaluate(model, test_loader):\n    model.eval()\n    for x, y in test_loader:\n        out = model(x)\n"),
            ("clean_no_grad.py", "class Net(nn.Module):\n    def __init__(self): self.drop = nn.Dropout(0.3)\n@torch.no_grad()\ndef evaluate(model, test_loader):\n    for x, y in test_loader:\n        out = model(x)\n"),
            ("tent_tta.py", "class Net(nn.Module):\n    def __init__(self): self.bn = nn.BatchNorm2d(16)\ndef run_tent_adapt(model, test_loader):\n    for x, _ in test_loader:\n        out = model(x)\n"),
            # Live-sweep surgical FP regression shields (Guards 1-7)
            ("guard1_path_exists_break.py", "for ep in range(10):\n    if test_path.exists():\n        break\n"),
            ("guard1_enum_idx_break.py", "for idx, inputs in enumerate(tqdm(test_loader)):\n    if idx >= max_batches:\n        break\n"),
            ("guard1_str_eq_break.py", "for step in range(50):\n    if test_result == 'reset':\n        break\n"),
            ("guard2_pl_test_step_npsave.py", "class Lit(LightningModule):\n    def test_step(self, batch, idx):\n        pred = self(batch[0])\n        np.save('preds.npz', pred)\n"),
            ("guard3_slice_bounds.py", "x_val = data[(N - num_test_samples - 900):(N - num_test_samples)]\nval_ds = MyDS(X[val_split:test_split])\n"),
            ("guard4_fstring_validation.py", "for metric in test_mean:\n    validation = f'{val_mean[metric]:.4f} ± {val_std[metric]:.4f}'\n"),
            ("guard5_on_test_end_dict_val.py", "class Lit(LightningModule):\n    def on_test_end(self):\n        for key in test_results_idx[0].keys():\n            val = average_key_value(test_results_idx, key)\n"),
            ("guard6_hf_train_carve_val.py", "ds = train_dataset.train_test_split(test_size=0.2)\ntrain_dataset, val_dataset = ds['train'], ds['test']\n"),
            ("guard7_pure_test_fn_batch_var.py", "def single_test(model, test_dataloader):\n    with torch.no_grad():\n        for j in test_dataloader:\n            valid_x = j[0]\n            out = model(valid_x)\n"),
        ]
        for fname, src in clean_cases:
            alerts = check_aicv002_code(CodeDocument(fname, "python", src))
            self.assertEqual(alerts, [], f"Unexpected FP on {fname}: {alerts}")

    def test_keyword_split_taint_and_two_step_is_best_indirection(self) -> None:
        # 1. Exact arXiv:2605.07140 (Mr-TalhaIlyas/REASON, main.py:578-587) pattern -> single crisp P0 CRITICAL!
        reason_src = (
            "class Trainer:\n"
            "    def train(self):\n"
            "        for epoch in range(self.num_epochs):\n"
            "            self.train_epoch(epoch)\n"
            "            action_acc, overall_exact = self.evaluate(epoch, split='test')\n"
            "            is_best = action_acc > self.best_acc\n"
            "            if is_best:\n"
            "                self.best_acc = action_acc\n"
            "            if (epoch + 1) % save_interval == 0 or is_best:\n"
            "                self.save_checkpoint(epoch, is_best=is_best)\n"
        )
        alerts_reason = check_aicv002_code(CodeDocument("reason_main.py", "python", reason_src))
        self.assertTrue(
            any(a.rule_id == "AICV-002" and a.priority == "P0" and a.severity == "CRITICAL" for a in alerts_reason),
            f"Missed P0 AICV-002 on REASON pattern: {alerts_reason}",
        )
        self.assertFalse(
            any(a.evidence.get("pattern") == "best_epoch_test_cherry_pick" for a in alerts_reason),
            f"Should collapse redundant P1 cherry-pick when P0 checkpoint selection fires: {alerts_reason}",
        )

        # 2. Unwrapped save_checkpoint(..., is_best=is_best), positional is_best, mode/phase/subset/positional 'test',
        #    conditional is_best=True, and new checkpoint sink names (`save_best`, `save_ckpt`, `save_state`, `write_checkpoint`)
        leaky_p0_cases = [
            (
                "unwrapped_kw_is_best_mode_test.py",
                "for epoch in range(50):\n"
                "    train_epoch(model, train_loader)\n"
                "    score = evaluate_model(model, mode='test')\n"
                "    is_best = score > best_score\n"
                "    save_checkpoint({'state_dict': model.state_dict()}, is_best=is_best)\n",
            ),
            (
                "unwrapped_pos_is_best_phase_test.py",
                "for epoch in range(50):\n"
                "    train_epoch(model, train_loader)\n"
                "    psnr, ssim = validate(model, phase='test')\n"
                "    is_best = psnr > best_psnr\n"
                "    save_checkpoint({'state_dict': model.state_dict()}, 'ckpt.pth', is_best)\n",
            ),
            (
                "subset_test_save_ckpt.py",
                "for epoch in range(20):\n"
                "    acc = inference(model, subset='test')\n"
                "    if acc > best_acc:\n"
                "        save_ckpt(model, 'best.ckpt')\n",
            ),
            (
                "positional_test_literal_save_best.py",
                "for epoch in range(20):\n"
                "    f1 = eval_epoch(model, 'test')\n"
                "    is_best = f1 > best_f1\n"
                "    if is_best:\n"
                "        save_best(model, 'best.pt')\n",
            ),
            (
                "cond_is_best_true_write_checkpoint.py",
                "for epoch in range(20):\n"
                "    is_best = False\n"
                "    acc = test_epoch(model, test_loader)\n"
                "    if acc > best_acc:\n"
                "        best_acc = acc\n"
                "        is_best = True\n"
                "    write_checkpoint(model, is_best=is_best)\n",
            ),
            (
                "save_state_sink.py",
                "for epoch in range(20):\n"
                "    acc = self.evaluate(epoch, split='test')\n"
                "    if acc > self.best_acc:\n"
                "        self.save_state('best.pth')\n",
            ),
        ]
        for fname, src in leaky_p0_cases:
            alerts = check_aicv002_code(CodeDocument(fname, "python", src))
            self.assertTrue(
                any(a.rule_id == "AICV-002" and a.priority == "P0" and a.severity == "CRITICAL" for a in alerts),
                f"Missed P0 AICV-002 on {fname}: {alerts}",
            )

        # 3. Strict 0-FP guards: val comparisons NEVER taint is_best; pixmix unconditional torch.save NEVER fires!
        clean_cases = [
            (
                "clean_val_split_is_best.py",
                "for epoch in range(50):\n"
                "    self.train_epoch(epoch)\n"
                "    val_acc, _ = self.evaluate(epoch, split='val')\n"
                "    is_best = val_acc > self.best_val_acc\n"
                "    if is_best:\n"
                "        self.best_val_acc = val_acc\n"
                "    self.save_checkpoint(epoch, is_best=is_best)\n",
            ),
            (
                "clean_mixed_val_in_is_best.py",
                "for epoch in range(50):\n"
                "    val_acc = evaluate(model, val_loader)\n"
                "    test_acc = evaluate(model, test_loader)\n"
                "    is_best = val_acc > best_val_acc and test_acc > 0.0\n"
                "    if is_best:\n"
                "        save_checkpoint(model, is_best=is_best)\n",
            ),
            (
                "clean_val_loader_with_mode_test.py",
                "for epoch in range(50):\n"
                "    val_acc = evaluate(model, val_loader, mode='test')\n"
                "    is_best = val_acc > best_val_acc\n"
                "    save_checkpoint(model.state_dict(), is_best=is_best)\n",
            ),
            (
                "clean_pixmix_unconditional_save.py",
                "for epoch in range(100):\n"
                "    train_loss = train(net, train_loader, optimizer)\n"
                "    test_loss, test_acc = test(net, test_loader)\n"
                "    ckpt = {'epoch': epoch, 'state_dict': net.state_dict(), 'test_acc': test_acc}\n"
                "    torch.save(ckpt, 'checkpoint.pth.tar')\n",
            ),
            (
                "clean_pixmix_imagenet_val_top1.py",
                "for epoch in range(100):\n"
                "    train(train_loader, model, optimizer)\n"
                "    val_losses_avg, val_top1_avg, val_top5_avg = validate(val_loader, model)\n"
                "    is_best = val_top1_avg > best_acc1\n"
                "    best_acc1 = max(val_top1_avg, best_acc1)\n"
                "    save_checkpoint({'state_dict': model.state_dict(), 'best_acc1': best_acc1}, is_best)\n",
            ),
        ]
        for fname, src in clean_cases:
            alerts = check_aicv002_code(CodeDocument(fname, "python", src))
            self.assertEqual(alerts, [], f"Unexpected AICV-002 FP on {fname}: {alerts}")

    def test_pure_best_epoch_cherry_picking_and_val_gating_shields(self) -> None:
        # 1. Pure best-epoch test-metric cherry-picking inside training loops (NO torch.save) -> P1 HIGH!
        cherry_cases = [
            (
                "cherry_if_test_acc.py",
                "best_test_acc = 0.0\n"
                "for epoch in range(100):\n"
                "    train_one_epoch(model, train_loader, optimizer)\n"
                "    test_acc = evaluate(model, test_loader)\n"
                "    if test_acc > best_test_acc:\n"
                "        best_test_acc = test_acc\n",
            ),
            (
                "cherry_max_test_acc.py",
                "best_test_acc = 0.0\n"
                "for epoch in range(100):\n"
                "    for x, y in train_loader:\n"
                "        loss = criterion(model(x), y)\n"
                "        loss.backward()\n"
                "        optimizer.step()\n"
                "    test_acc = evaluate(model, test_loader)\n"
                "    best_test_acc = max(best_test_acc, test_acc)\n",
            ),
            (
                "cherry_min_test_loss.py",
                "best_test_loss = 1e9\n"
                "for epoch in range(50):\n"
                "    model.train()\n"
                "    test_loss = evaluate(model, test_loader)\n"
                "    best_test_loss = min(best_test_loss, test_loss)\n",
            ),
            (
                "cherry_split_test_no_save.py",
                "for epoch in range(50):\n"
                "    self.train_epoch(epoch)\n"
                "    action_acc, _ = self.evaluate(epoch, split='test')\n"
                "    is_best = action_acc > self.best_acc\n"
                "    if is_best:\n"
                "        self.best_acc = action_acc\n",
            ),
        ]
        for fname, src in cherry_cases:
            alerts = check_aicv002_code(CodeDocument(fname, "python", src))
            self.assertTrue(
                any(
                    a.rule_id == "AICV-002"
                    and a.severity == "HIGH"
                    and a.priority == "P1"
                    and a.evidence.get("pattern") == "best_epoch_test_cherry_pick"
                    for a in alerts
                ),
                f"Missed P1 best_epoch_test_cherry_pick on {fname}: {alerts}",
            )

        # 2. Strict 0-FP shields: GrokFormer, ATEX_CF, NAVIS, nested val-gated max, generic unsplit acc, train_acc, non-training loop!
        clean_cases = [
            (
                "clean_atex_cf_val_gated.py",
                "best_val_acc = 0.0\nbest_test_acc = 0.0\n"
                "for epoch in range(200):\n"
                "    loss = train()\n"
                "    train_acc, val_acc, test_acc = test()\n"
                "    if val_acc > best_val_acc:\n"
                "        best_val_acc = val_acc\n"
                "        best_test_acc = test_acc\n",
            ),
            (
                "clean_grokformer_val_loss_gated.py",
                "min_loss = 100.0\nbest_val_acc = 0.0\nbest_test_acc = 0.0\n"
                "for idx in range(2000):\n"
                "    net.train()\n"
                "    optimizer.zero_grad()\n"
                "    loss = F.cross_entropy(net(x)[train], y[train])\n"
                "    loss.backward()\n"
                "    optimizer.step()\n"
                "    val_loss = F.cross_entropy(logits[valid], y[valid]).item()\n"
                "    val_acc = evaluation(logits[valid], y[valid]).item()\n"
                "    test_acc = evaluation(logits[test], y[test]).item()\n"
                "    if val_loss < min_loss:\n"
                "        min_loss = val_loss\n"
                "        best_val_acc = val_acc\n"
                "        best_test_acc = test_acc\n",
            ),
            (
                "clean_navis_val_dict_gated.py",
                "max_val_score = 0.0\nbest_test_idx = 0\n"
                "for epoch in range(1, 50):\n"
                "    train_dict = train()\n"
                "    val_dict = test(val_loader)\n"
                "    if val_dict[eval_metric] > max_val_score:\n"
                "        max_val_score = val_dict[eval_metric]\n"
                "        best_test_idx = epoch - 1\n"
                "    test_dict = test(test_loader)\n",
            ),
            (
                "clean_nested_val_gated_max.py",
                "for epoch in range(50):\n"
                "    train_one_epoch(model, train_loader)\n"
                "    val_acc = evaluate(model, val_loader)\n"
                "    test_acc = evaluate(model, test_loader)\n"
                "    if val_acc > best_val_acc:\n"
                "        best_val_acc = val_acc\n"
                "        best_test_acc = max(best_test_acc, test_acc)\n",
            ),
            (
                "clean_generic_unsplit_acc.py",
                "best_acc = 0.0\nbest_test_acc = 0.0\n"
                "for epoch in range(50):\n"
                "    train_one_epoch(model, train_loader)\n"
                "    acc = evaluate(model, loader)\n"
                "    if acc > best_acc:\n"
                "        best_acc = acc\n"
                "    best_test_acc = max(best_test_acc, acc)\n",
            ),
            (
                "clean_train_acc_best.py",
                "best_acc = 0.0\n"
                "for epoch in range(50):\n"
                "    train_acc = train_one_epoch(model, train_loader)\n"
                "    if train_acc > best_acc:\n"
                "        best_acc = train_acc\n"
                "    best_acc = max(best_acc, train_acc)\n",
            ),
            (
                "clean_outside_training_loop.py",
                "best_test_acc = 0.0\n"
                "for seed in range(5):\n"
                "    test_acc = evaluate(models[seed], test_loader)\n"
                "    best_test_acc = max(best_test_acc, test_acc)\n",
            ),
        ]
        for fname, src in clean_cases:
            alerts = check_aicv002_code(CodeDocument(fname, "python", src))
            self.assertEqual(alerts, [], f"Unexpected AICV-002 FP on {fname}: {alerts}")


class TestAICV003CrossSplitDuplicatesAndClones(unittest.TestCase):
    def test_csv_xlsx_jsonl_duplicates_and_conflicting_labels_detected(self) -> None:
        # Cross-split conflicting-label text clones -> P0
        tr = TableData("train", ["text", "label"], [["The transformer model classifies benchmark reviews accurately.", 0], ["Another clean training example sentence for sentiment.", 1]])
        te = TableData("test", ["text", "label"], [["The transformer model classifies benchmark reviews accurately.", 1], ["Disjoint test sentence evaluating model generalization.", 0]])
        alerts_cf = audit_aicv_split_tables(tr, te)
        self.assertTrue(any(a.rule_id == "AICV-003" and a.priority == "P0" and a.evidence.get("leakage_type") == "cross_split_conflicting_label_clones" for a in alerts_cf))

        # JSONL paired files duplicate
        with tempfile.TemporaryDirectory() as tmp:
            p_tr = Path(tmp) / "train.jsonl"
            p_te = Path(tmp) / "test.jsonl"
            p_tr.write_text(
                json.dumps({"image_path": "coco/img_a9f3e21b.jpg", "caption": "A red bus driving down a snowy street in winter.", "label": 1}) + "\n",
                encoding="utf-8",
            )
            p_te.write_text(
                json.dumps({"image_path": "./coco\\img_a9f3e21b.jpg", "caption": "A red bus driving down a snowy street in winter.", "label": 1}) + "\n",
                encoding="utf-8",
            )
            alerts_jl = check_aicv003_tabular([], all_files=[p_tr, p_te])
            self.assertTrue(any(a.rule_id == "AICV-003" for a in alerts_jl))

    def test_clean_coco_multibox_prompt_template_and_sequential_filenames_zero_fp(self) -> None:
        # COCO multi-box within train only
        tr_coco = TableData("train", ["image_id", "category"], [["COCO_001", "person"], ["COCO_001", "car"], ["COCO_002", "dog"]])
        te_coco = TableData("test", ["image_id", "category"], [["COCO_901", "person"], ["COCO_901", "bike"]])
        self.assertEqual(audit_aicv_split_tables(tr_coco, te_coco), [])

        # Repeated prompt template paired with distinct inputs
        tmpl = "Classify the following product review as positive or negative."
        tr_p = TableData("train", ["prompt", "input", "label"], [[tmpl, "Great battery life and crisp display quality.", 1], [tmpl, "Arrived broken and customer service never replied.", 0]])
        te_p = TableData("test", ["prompt", "input", "label"], [[tmpl, "Super lightweight design ideal for daily commuting.", 1], [tmpl, "Stopped charging completely after two weeks of use.", 0]])
        self.assertEqual(audit_aicv_split_tables(tr_p, te_p), [])

        # Sequential per-split filenames (train/0001.jpg vs test/0001.jpg)
        tr_s = TableData("train", ["image_path", "label"], [[f"train/{i:04d}.jpg", i % 2] for i in range(1, 15)])
        te_s = TableData("test", ["image_path", "label"], [[f"test/{i:04d}.jpg", i % 2] for i in range(1, 8)])
        self.assertEqual(audit_aicv_split_tables(tr_s, te_s), [])


class TestAICV004BenchmarkMetricsAndAxioms(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile_by_name("ai_cv_nlp")

    def test_prf1_identity_macro_guard_and_bounded_metrics(self) -> None:
        # 1. Binary P/R/F1 violation -> P0
        bad_prf = TableData("bench", ["Model", "Precision", "Recall", "F1"], [["Broken", 0.800, 0.700, 0.820]])
        alerts = check_aicv004_tabular([bad_prf], profile=self.profile)
        self.assertTrue(any(a.rule_id == "AICV-004" and a.priority == "P0" for a in alerts))

        # 2. Legitimate Macro-F1 below harmonic mean (Jensen's inequality) -> 0 FP!
        # Class 0: P=0.95, R=0.30 -> F1=0.456; Class 1: P=0.35, R=0.95 -> F1=0.512
        # Macro-P = 0.65, Macro-R = 0.625 -> H = 0.6373, Macro-F1 = 0.484 (< H!)
        clean_macro = TableData("macro_ok", ["Model", "Macro Precision", "Macro Recall", "Macro F1"], [["MultiClassNet", 0.650, 0.625, 0.484]])
        self.assertEqual(check_aicv004_tabular([clean_macro], profile=self.profile), [])

        # 3. Impossible Macro-F1 > max(Macro-P, Macro-R) -> P0!
        bad_macro = TableData("macro_bad", ["Model", "Macro Precision", "Macro Recall", "Macro F1"], [["FabricatedNet", 0.720, 0.760, 0.840]])
        alerts_m = check_aicv004_tabular([bad_macro], profile=self.profile)
        self.assertTrue(any(a.rule_id == "AICV-004" and a.priority == "P0" for a in alerts_m))

        # 4. Out-of-bounds CV/NLP metrics -> P0!
        bad_bounds = TableData("oob", ["Model", "mAP", "BLEU-4", "Top-1 (%)"], [["M1", 0.55, 108.4, 88.2], ["M2", -0.05, 34.2, 103.5]])
        alerts_b = check_aicv004_tabular([bad_bounds], profile=self.profile)
        self.assertGreaterEqual(len(alerts_b), 3)
        self.assertTrue(all(a.rule_id == "AICV-004" and a.priority == "P0" for a in alerts_b))

        # 5. Signed/unbounded columns & f1/f2 feature cols -> 0 FP!
        clean_signed = TableData(
            "signed_ok",
            ["Model", "delta_f1", "acc_gain", "WER", "perplexity", "FID", "logit", "cos_sim", "reward", "kl_div"],
            [["M1", -0.04, -2.5, 112.0, 24.5, 15.2, -3.1, -0.45, -1.8, 0.9]],
        )
        self.assertEqual(check_aicv004_tabular([clean_signed], profile=self.profile), [])

        # 6. STAT-006 ALWAYS-ON even under ai_cv_nlp profile!
        bad_stat = TableData("pvals", ["Model", "Accuracy", "p_value"], [["M1", 0.88, -0.05], ["M2", 0.82, "#DIV/0!"]])
        st_alerts, _ = audit_table_stats(
            bad_stat,
            suppress_rules=self.profile.suppress_rules,
            signed_unbounded_columns=self.profile.signed_unbounded_columns,
        )
        self.assertTrue(any(a.rule_id == "STAT-006" and a.priority == "P0" for a in st_alerts))


class TestEndToEndAiCvNlpAuditAndCLI(unittest.TestCase):
    def test_end_to_end_clean_and_faulty_aicv_repos_via_engine_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Clean CV/NLP repo -> active_profiles == ["ai_cv_nlp"], ZERO alerts!
            clean_repo = root / "clean_aicv"
            clean_repo.mkdir()
            (clean_repo / "train.py").write_text(
                "import torchvision\nfrom sklearn.pipeline import Pipeline\n"
                "from sklearn.feature_extraction.text import TfidfVectorizer\n"
                "from sklearn.linear_model import LogisticRegression\n"
                "from sklearn.model_selection import cross_val_score\n"
                "pipe = Pipeline([('vec', TfidfVectorizer()), ('clf', LogisticRegression())])\n"
                "scores = cross_val_score(pipe, texts, y, cv=5)\n"
                "best_val = 0.0\n"
                "for ep in range(5):\n"
                "    val_acc = evaluate(model, val_loader)\n"
                "    if val_acc > best_val:\n"
                "        best_val = val_acc\n"
                "        torch.save(model.state_dict(), 'best.pt')\n",
                encoding="utf-8",
            )
            (clean_repo / "results.csv").write_text(
                "Model,Precision,Recall,F1,Accuracy,mAP\n"
                "ResNet50,0.850,0.800,0.8242,0.840,0.525\n",
                encoding="utf-8",
            )
            rep_clean = audit_directory(clean_repo, profiles="auto")
            self.assertEqual(rep_clean.active_profiles, ["ai_cv_nlp"])
            self.assertEqual(rep_clean.alerts, [], f"Unexpected alerts on clean repo: {[a.to_dict() for a in rep_clean.alerts]}")

            # 2. Faulty CV/NLP repo triggering all 4 rules via CLI `python -m sciaudit scan --profiles auto`
            bad_repo = root / "faulty_aicv"
            bad_repo.mkdir()
            (bad_repo / "pipeline.py").write_text(
                "import transformers\nimport torchvision\n"
                "from sklearn.feature_extraction.text import TfidfVectorizer\n"
                "from sklearn.model_selection import train_test_split\n"
                "X_vec = TfidfVectorizer().fit_transform(all_texts)\n"
                "X_tr, X_te, y_tr, y_te = train_test_split(X_vec, y, test_size=0.2)\n"
                "val_loader = test_loader\n"
                "mixed = ConcatDataset([train_ds, test_ds])\n",
                encoding="utf-8",
            )
            (bad_repo / "train.jsonl").write_text(
                json.dumps({"image_path": "coco/img_009912ab.jpg", "text": "A neural vision transformer segmenting street objects.", "label": 0}) + "\n",
                encoding="utf-8",
            )
            (bad_repo / "test.jsonl").write_text(
                json.dumps({"image_path": "coco/img_009912ab.jpg", "text": "A neural vision transformer segmenting street objects.", "label": 1}) + "\n",
                encoding="utf-8",
            )
            write_xlsx(
                bad_repo / "benchmark.xlsx",
                {
                    "MainResults": [
                        ["Model", "Precision", "Recall", "F1", "mAP"],
                        ["Proposed", 0.800, 0.700, 0.860, 1.12],
                    ]
                },
            )
            out_json = root / "aicv_report.json"
            proc = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(bad_repo), "--profiles", "auto", "--out", str(out_json)],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("ai_cv_nlp", payload["active_profiles"])
            rids = {a["rule_id"] for a in payload["alerts"]}
            self.assertTrue({"AICV-001", "AICV-002", "AICV-003", "AICV-004"}.issubset(rids), f"Missing rules: {rids}")
            self.assertIn("ai_cv_nlp", list_registered_domains())


if __name__ == "__main__":
    unittest.main()
