"""Phase 2 feature extractors: wordfreq lexical sophistication, distilgpt2 perplexity, task-specific cues, and multi-encoder helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from wordfreq import zipf_frequency

from model import SENT_SPLIT_RE, STOPWORDS_MIN, WORD_RE, chunk_text_by_words

LOCAL_DISTILGPT2_DIR = Path(__file__).parent / "local_distilgpt2"
LOCAL_BGE_DIR = Path(__file__).parent / "local_bge_base"
LOCAL_GTE_DIR = Path(__file__).parent / "local_gte_base"

# Representative Academic Word List (Coxhead AWL headwords & high-frequency stems)
AWL_WORDS = {
    "abstract", "academic", "access", "accommodate", "accompany", "accumulate", "accurate",
    "achieve", "acknowledge", "acquire", "adapt", "adequate", "adjacent", "adjust",
    "administrate", "administration", "adult", "advocate", "affect", "aggregate", "aid",
    "allocate", "alter", "alternative", "ambiguous", "amend", "analogy", "analyse", "analyze",
    "analysis", "annual", "anticipate", "apparent", "append", "appreciate", "approach",
    "appropriate", "approximate", "arbitrary", "area", "aspect", "assemble", "assess",
    "assessment", "assign", "assist", "assume", "assumption", "assure", "attach", "attain",
    "attitude", "attribute", "author", "authority", "automate", "available", "aware",
    "behalf", "benefit", "beneficial", "bias", "bond", "brief", "bulk", "capable",
    "capacity", "category", "cease", "challenge", "channel", "chapter", "chart", "chemical",
    "circumstance", "cite", "civil", "clarify", "classic", "clause", "code", "coherent",
    "coincide", "collapse", "colleague", "commence", "comment", "commission", "commit",
    "commodity", "communicate", "community", "compatible", "compensate", "compile",
    "complement", "complex", "complexity", "component", "compound", "comprehensive",
    "comprise", "compute", "conceive", "concentrate", "concept", "conclude", "conclusion",
    "concurrent", "conduct", "confer", "confine", "confirm", "conflict", "conform",
    "consent", "consequent", "consequently", "considerable", "consist", "consistent",
    "constant", "constitute", "constrain", "construct", "consult", "consume", "consumption",
    "contact", "contemporary", "context", "contract", "contradict", "contrary", "contrast",
    "contribute", "contribution", "controversy", "convene", "converse", "conversely",
    "convert", "convince", "cooperate", "coordinate", "core", "corporate", "correspond",
    "couple", "create", "credit", "criteria", "criterion", "crucial", "culture", "currency",
    "cycle", "data", "debate", "decade", "decline", "deduce", "define", "definite",
    "demonstrate", "denote", "deny", "depress", "derive", "design", "despite", "detect",
    "deviate", "device", "devote", "differentiate", "dimension", "diminish", "discrete",
    "discriminate", "displace", "display", "dispose", "distinct", "distort", "distribute",
    "diverse", "diversity", "document", "domain", "domestic", "dominate", "dominant",
    "draft", "drama", "duration", "dynamic", "economy", "economic", "edit", "element",
    "eliminate", "emerge", "emphasis", "emphasise", "emphasize", "empirical", "enable",
    "encounter", "energy", "enforce", "enhance", "enormous", "ensure", "entity",
    "environment", "environmental", "equate", "equip", "equivalent", "erode", "error",
    "establish", "estate", "estimate", "ethic", "ethical", "ethnic", "evaluate", "eventual",
    "eventually", "evident", "evolve", "exceed", "exclude", "exhibit", "expand", "expert",
    "explicit", "exploit", "export", "expose", "external", "extract", "facilitate",
    "factor", "feature", "federal", "fee", "file", "final", "finally", "finance",
    "financial", "finite", "flexible", "fluctuate", "focus", "format", "formula",
    "forthcoming", "foundation", "founded", "framework", "function", "fund", "fundamental",
    "furthermore", "gender", "generate", "generation", "globe", "global", "goal", "grade",
    "grant", "guarantee", "guideline", "hence", "hierarchy", "highlight", "hypothesis",
    "identical", "identify", "ideology", "ignorance", "illustrate", "image", "immigrate",
    "impact", "implement", "implicate", "implication", "implicit", "imply", "impose",
    "incentive", "incidence", "incline", "income", "incorporate", "index", "indicate",
    "individual", "induce", "inevitable", "infer", "infrastructure", "inherent", "inhibit",
    "initial", "initiate", "injure", "innovate", "innovation", "input", "insert", "insight",
    "inspect", "instance", "institute", "instruct", "integral", "integrate", "integrity",
    "intelligence", "intense", "interact", "intermediate", "internal", "interpret",
    "interval", "intervene", "intrinsic", "invest", "investigate", "invoke", "involve",
    "isolate", "issue", "item", "job", "journal", "justify", "label", "labour", "labor",
    "layer", "lecture", "legal", "legislate", "levy", "liberal", "licence", "license",
    "likewise", "link", "locate", "logic", "maintain", "major", "majority", "manipulate",
    "manual", "margin", "mature", "maximise", "maximize", "mechanism", "media", "mediate",
    "medical", "medium", "mental", "method", "migrate", "military", "minimal", "minimise",
    "minimize", "minimum", "ministry", "minor", "mode", "modify", "monitor", "motive",
    "mutual", "negate", "network", "neutral", "nevertheless", "nonetheless", "norm",
    "normal", "notion", "notwithstanding", "nuclear", "objective", "obtain", "obvious",
    "occupy", "occur", "odd", "offset", "ongoing", "option", "orient", "outcome", "output",
    "overall", "overlap", "overseas", "panel", "paradigm", "paragraph", "parallel",
    "parameter", "participate", "partner", "passive", "perceive", "percent", "percentage",
    "period", "persist", "perspective", "phase", "phenomenon", "philosophy", "physical",
    "plus", "policy", "portion", "pose", "positive", "potential", "practitioner",
    "precede", "precise", "predict", "predominant", "preliminary", "presume", "previous",
    "primary", "prime", "principal", "principle", "prior", "priority", "proceed", "process",
    "professional", "prohibit", "project", "promote", "proportion", "prospect", "protocol",
    "psychology", "publication", "publish", "purchase", "pursue", "qualitative", "quote",
    "radical", "random", "range", "ratio", "rational", "react", "recover", "refine",
    "regime", "region", "register", "regulate", "reinforce", "reject", "relax", "release",
    "relevant", "reluctance", "rely", "remove", "require", "research", "reside", "resolve",
    "resource", "respond", "response", "restore", "restrain", "restrict", "retain",
    "reveal", "revenue", "reverse", "revise", "revolution", "rigid", "role", "route",
    "scenario", "schedule", "scheme", "scope", "section", "sector", "secure", "seek",
    "select", "sequence", "series", "sex", "shift", "significant", "similar", "simulate",
    "site", "so-called", "sole", "somewhat", "source", "specific", "specify", "sphere",
    "stable", "statistic", "status", "straightforward", "strategy", "stress", "structure",
    "style", "submit", "subordinate", "subsequent", "subsidy", "substitute", "successor",
    "sufficient", "sum", "summary", "supplement", "survey", "survive", "suspend",
    "sustain", "sustainable", "symbol", "tape", "target", "task", "team", "technical",
    "technique", "technology", "temporary", "tense", "terminate", "text", "theme",
    "theory", "thereby", "thesis", "topic", "trace", "tradition", "traditional",
    "transfer", "transform", "transit", "transmit", "transport", "trend", "trigger",
    "ultimate", "undergo", "underlie", "undertake", "uniform", "unify", "unique",
    "utilise", "utilize", "valid", "vary", "vehicle", "version", "via", "violate",
    "virtual", "visible", "vision", "visual", "volume", "voluntary", "welfare", "whereas",
    "whereby", "widespread",
}

T1_TREND_RE = re.compile(
    r"\b(rise|roses?|risen|rising|increase|increases|increased|increasing|grow|grows|grew|grown|growing|"
    r"climb|climbs|climbed|climbing|surge|surged|surging|soar|soared|soaring|peak|peaked|peaking|"
    r"fall|falls|fell|fallen|falling|decline|declines|declined|declining|drop|drops|dropped|dropping|"
    r"decrease|decreases|decreased|decreasing|plummet|plummeted|dip|dipped|fluctuate|fluctuates|fluctuated|"
    r"fluctuating|vary|varied|varies|remain|remained|stabilise|stabilize|stabilised|stabilized|plateau|plateaued)\b"
)
T1_COMP_RE = re.compile(
    r"\b(more than|less than|higher|lower|larger|smaller|greater|fewer|twice|double|triple|"
    r"respectively|compared to|compared with|whereas|while|highest|lowest|largest|smallest|most|least)\b"
)
T1_OVERVIEW_RE = re.compile(
    r"\b(overall|in general|generally|to summarise|to summarize|in summary|it is clear that)\b"
)
T2_POS_RE = re.compile(
    r"\b(i believe|in my opinion|i agree|i disagree|from my perspective|i strongly|i firmly|"
    r"in my view|personally|to my mind)\b"
)
T2_EX_RE = re.compile(
    r"\b(for example|for instance|such as|to illustrate|namely|a case in point)\b"
)
T2_CONCL_RE = re.compile(
    r"\b(in conclusion|to conclude|to sum up|in summary|all in all|ultimately)\b"
)
T2_BOTH_PROMPT_RE = re.compile(
    r"\b(discuss both|both views|advantages and disadvantages|benefits and drawbacks|to what extent|agree or disagree)\b"
)

COH_ADDITIVE = ("moreover", "furthermore", "in addition", "additionally", "besides", "similarly", "likewise", "also")
COH_CONTRASTIVE = ("however", "nevertheless", "nonetheless", "although", "though", "whereas", "on the other hand", "conversely", "despite", "in contrast", "yet")
COH_CAUSAL = ("therefore", "thus", "hence", "consequently", "as a result", "because", "since", "due to")
COH_SEQUENTIAL = ("firstly", "secondly", "thirdly", "finally", "first of all", "to begin with", "subsequently")

LEXICAL_FEATURE_NAMES = [
    "mean_zipf_all",
    "mean_zipf_content",
    "share_below_zipf4",
    "awl_share",
    "bigram_ttr",
    "hapax_ratio",
    "ly_adverb_ratio",
    "long_8plus_ratio",
]

LM_FEATURE_NAMES = [
    "lm_mean_surprisal",
    "lm_p90_surprisal",
    "lm_max_surprisal",
]

TASK_FEATURE_NAMES = [
    "t1_num_pct_count",
    "t1_num_pct_rate",
    "t1_trend_verb_rate",
    "t1_comparative_rate",
    "t1_has_overview",
    "t1_prompt_keyterm_cov",
    "t2_position_count",
    "t2_example_count",
    "t2_both_sides_covered",
    "t2_has_conclusion",
    "coh_additive_rate",
    "coh_contrastive_rate",
    "coh_causal_rate",
    "coh_sequential_rate",
]

_LM_CACHE: dict[str, Any] = {}
_ENC_CACHE: dict[str, Any] = {}


def extract_lexical_wordfreq_features(essays: list[str]) -> np.ndarray:
    """Extract 8 wordfreq / AWL / collocation-sophistication features."""
    rows: list[list[float]] = []
    for essay in essays:
        tokens = [w.lower() for w in WORD_RE.findall(str(essay or ""))]
        alpha = [w for w in tokens if w.isalpha()]
        wc = max(len(alpha), 1)

        zipfs_all = [zipf_frequency(w, "en") for w in alpha] if alpha else [0.0]
        content = [w for w in alpha if w not in STOPWORDS_MIN and len(w) > 2]
        zipfs_content = [zipf_frequency(w, "en") for w in content] if content else [0.0]

        mean_zipf_all = float(np.mean(zipfs_all))
        mean_zipf_content = float(np.mean(zipfs_content))
        share_below_4 = float(sum(1 for z in zipfs_all if 0.0 < z < 4.0) / wc)
        awl_share = float(sum(1 for w in alpha if w in AWL_WORDS) / wc)

        bigrams = list(zip(tokens, tokens[1:]))
        bigram_ttr = float(len(set(bigrams)) / max(len(bigrams), 1)) if bigrams else 0.0

        if content:
            _, counts = np.unique(content, return_counts=True)
            hapax_ratio = float(np.sum(counts == 1) / len(content))
        else:
            hapax_ratio = 0.0

        ly_ratio = float(sum(1 for w in alpha if len(w) > 4 and w.endswith("ly")) / wc)
        long8_ratio = float(sum(1 for w in alpha if len(w) >= 8) / wc)

        rows.append(
            [
                mean_zipf_all,
                mean_zipf_content,
                share_below_4,
                awl_share,
                bigram_ttr,
                hapax_ratio,
                ly_ratio,
                long8_ratio,
            ]
        )
    return np.array(rows, dtype=np.float64)


def _get_lm():
    if "lm" not in _LM_CACHE:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target = str(LOCAL_DISTILGPT2_DIR) if LOCAL_DISTILGPT2_DIR.exists() else "distilgpt2"
        tok = AutoTokenizer.from_pretrained(target)
        model = AutoModelForCausalLM.from_pretrained(target)
        model.eval()
        _LM_CACHE["tok"] = tok
        _LM_CACHE["lm"] = model
    return _LM_CACHE["tok"], _LM_CACHE["lm"]


def compute_lm_surprisal_batch(essays: list[str], max_length: int = 512) -> np.ndarray:
    """Compute [mean_surprisal, p90_surprisal, max_surprisal] via frozen distilgpt2 on CPU."""
    tok, lm = _get_lm()
    rows: list[list[float]] = []
    with torch.no_grad():
        for i, essay in enumerate(essays):
            if i > 0 and i % 250 == 0:
                print(f"  distilgpt2 surprisal: {i}/{len(essays)}...", flush=True)
            text = str(essay or "").strip()
            enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = enc["input_ids"]
            if input_ids.shape[1] < 2:
                rows.append([0.0, 0.0, 0.0])
                continue
            outputs = lm(input_ids=input_ids)
            shift_logits = outputs.logits[0, :-1, :]
            shift_labels = input_ids[0, 1:]
            losses = F.cross_entropy(shift_logits, shift_labels, reduction="none").cpu().numpy()
            rows.append(
                [
                    float(np.mean(losses)),
                    float(np.percentile(losses, 90)),
                    float(np.max(losses)),
                ]
            )
    return np.array(rows, dtype=np.float64)


def _count_phrases(lower_text: str, phrases: tuple[str, ...]) -> int:
    return sum(len(re.findall(r"\b" + re.escape(p) + r"\b", lower_text)) for p in phrases)


def extract_task_specific_features(
    essays: list[str],
    prompts: list[str],
    tasks: list[int] | np.ndarray,
) -> np.ndarray:
    """Extract 14 Task 1, Task 2, and by-type cohesive device features."""
    rows: list[list[float]] = []
    for essay, prompt, task in zip(essays, prompts, tasks):
        e = str(essay or "").strip()
        p = str(prompt or "").strip()
        el = e.lower()
        pl = p.lower()
        words = WORD_RE.findall(e)
        wc = max(len(words), 1)
        sents = [s.strip() for s in SENT_SPLIT_RE.split(e) if s.strip()]
        sc = max(len(sents), 1)

        # T1 features
        num_pct_count = float(len(re.findall(r"\b\d+(?:\.\d+)?%?", e)))
        num_pct_rate = num_pct_count / wc
        trend_rate = len(T1_TREND_RE.findall(el)) / sc
        comp_rate = len(T1_COMP_RE.findall(el)) / sc
        has_overview = 1.0 if T1_OVERVIEW_RE.search(el) else 0.0

        p_terms = {w.lower() for w in WORD_RE.findall(pl) if w.lower() not in STOPWORDS_MIN and len(w) > 2}
        e_terms = {w.lower() for w in words if w.lower() not in STOPWORDS_MIN and len(w) > 2}
        prompt_keyterm_cov = len(p_terms & e_terms) / max(len(p_terms), 1)

        # T2 features
        pos_count = float(len(T2_POS_RE.findall(el)))
        ex_count = float(len(T2_EX_RE.findall(el)))
        contr_hits = _count_phrases(el, COH_CONTRASTIVE)
        is_both_prompt = bool(T2_BOTH_PROMPT_RE.search(pl))
        both_sides = 1.0 if (is_both_prompt and contr_hits >= 2) or ("on the one hand" in el and "on the other hand" in el) else 0.0
        has_conclusion = 1.0 if T2_CONCL_RE.search(el) else 0.0

        # Cohesive devices BY TYPE (per sentence)
        add_rate = _count_phrases(el, COH_ADDITIVE) / sc
        con_rate = contr_hits / sc
        cau_rate = _count_phrases(el, COH_CAUSAL) / sc
        seq_rate = _count_phrases(el, COH_SEQUENTIAL) / sc

        # Keep raw signals (linear/tree models also see task_type in base features)
        rows.append(
            [
                num_pct_count,
                num_pct_rate,
                trend_rate,
                comp_rate,
                has_overview,
                prompt_keyterm_cov,
                pos_count,
                ex_count,
                both_sides,
                has_conclusion,
                add_rate,
                con_rate,
                cau_rate,
                seq_rate,
            ]
        )
    return np.array(rows, dtype=np.float64)


def encode_with_sentence_model(
    model_name_or_local_dir: str | Path,
    essays: list[str],
    tasks: list[int] | np.ndarray,
    query_prefix: str = "",
    batch_size: int = 32,
) -> np.ndarray:
    """Chunked mean-pooled L2-normalized essay embeddings for any SentenceTransformer."""
    key = str(model_name_or_local_dir)
    if key not in _ENC_CACHE:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(key)
        m.float()
        _ENC_CACHE[key] = m
    st_model = _ENC_CACHE[key]

    all_chunks: list[str] = []
    slices: list[tuple[int, int]] = []
    for essay, t in zip(essays, tasks):
        prefix = f"{query_prefix}IELTS Task {int(t)}: "
        chunks = chunk_text_by_words(prefix + str(essay or ""), chunk_words=180, stride=120)
        start = len(all_chunks)
        all_chunks.extend(chunks)
        slices.append((start, len(all_chunks)))

    chunk_embs = st_model.encode(
        all_chunks, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True
    )
    essay_embs = np.zeros((len(essays), chunk_embs.shape[1]), dtype=np.float32)
    for i, (s, e) in enumerate(slices):
        mean_vec = chunk_embs[s:e].mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        essay_embs[i] = mean_vec / norm if norm > 1e-12 else mean_vec
    return essay_embs
