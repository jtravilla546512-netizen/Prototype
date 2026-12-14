from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from html import escape
from math import exp, sqrt, tanh
from statistics import mean, pvariance
from time import sleep

import streamlit as st


@dataclass(frozen=True)
class DemoCue:
    text: str
    features: tuple[float, ...]


@dataclass(frozen=True)
class DemoCase:
    target: str
    article: str
    target_vector: tuple[float, ...]
    context_vector: tuple[float, ...]
    reading: str
    target_cues: tuple[DemoCue, ...]
    context_cues: tuple[DemoCue, ...]


@dataclass(frozen=True)
class ArticleContext:
    sentences: list[str]
    target_index: int | None
    match_detail: str
    before: list[str]
    after: list[str]

    @property
    def neighbor_count(self) -> int:
        return len(self.before) + len(self.after)


@dataclass(frozen=True)
class FusionTrace:
    projected: tuple[float, ...]
    gate: tuple[float, ...]
    residual: tuple[float, ...]
    mean: float
    variance: float
    fused: tuple[float, ...]


@dataclass(frozen=True)
class Attribution:
    text: str
    full_score: float
    masked_score: float

    @property
    def contribution(self) -> float:
        return self.full_score - self.masked_score


EXAMPLES = {
    "Biased example": DemoCase(
        target="The mayor’s reckless decision devastated the community, critics said.",
        article=(
            "Residents gathered outside city hall on Tuesday to discuss the new budget. "
            "The mayor’s reckless decision devastated the community, critics said. "
            "The mayor’s office said the changes were intended to reduce costs. "
            "City council members are expected to review the plan next month."
        ),
        target_vector=(1.15, 0.75, 0.25),
        context_vector=(1.00, 0.50, -0.25),
        reading=(
            "Both demo outputs are Biased. The target contains evaluative wording, "
            "including ‘reckless’ and ‘devastated’."
        ),
        target_cues=(
            DemoCue("reckless", (0.45, 0.00, 0.00)),
            DemoCue("devastated", (0.50, 0.00, 0.00)),
            DemoCue("critics", (-0.15, 0.00, 0.00)),
        ),
        context_cues=(
            DemoCue("reduce costs", (-0.25, 0.10, 0.00)),
            DemoCue("review the plan", (-0.10, 0.00, 0.10)),
        ),
    ),
    "Non-biased example": DemoCase(
        target="The city council approved the revised transportation budget on Tuesday.",
        article=(
            "City council members met on Tuesday to review the proposed budget. "
            "The city council approved the revised transportation budget on Tuesday. "
            "The plan allocates funds for road maintenance and public transit. "
            "Officials said implementation will begin next month."
        ),
        target_vector=(-0.90, -0.35, -1.10),
        context_vector=(-0.25, 0.00, 0.75),
        reading="Both demo outputs are Non-biased. The target reports a vote in factual terms.",
        target_cues=(
            DemoCue("approved", (-0.25, 0.00, 0.00)),
            DemoCue("revised", (-0.10, 0.00, 0.00)),
            DemoCue("budget", (-0.15, 0.00, 0.00)),
        ),
        context_cues=(
            DemoCue("allocates funds", (-0.20, 0.15, 0.00)),
            DemoCue("Officials said", (-0.10, 0.05, 0.00)),
        ),
    ),
    "Attribution in context": DemoCase(
        target="The rollout was a disaster.",
        article=(
            "In a recorded interview, a resident described the first day of the new bus route. "
            "The rollout was a disaster. "
            "That was how the resident, who said she had missed two buses, described the change. "
            "The transport office reported that the rest of the routes ran on schedule."
        ),
        target_vector=(1.05, 0.70, 0.90),
        context_vector=(-0.75, 0.50, -0.50),
        reading=(
            "The target alone reads as an evaluative statement. The following sentence "
            "attributes it to a resident. The two demo outputs illustrate how this "
            "additional evidence could affect a prediction."
        ),
        target_cues=(DemoCue("disaster", (0.75, 0.00, 0.00)),),
        context_cues=(
            DemoCue("recorded interview", (-0.15, 0.12, 0.00)),
            DemoCue("the resident", (-0.45, 0.38, 0.00)),
            DemoCue("on schedule", (-0.10, 0.00, 0.10)),
        ),
    ),
}

DEFAULT_EXAMPLE = "Attribution in context"
STAGES = {
    "Read inputs": ("Read the target sentence", "Split the article into sentences"),
    "Prepare inputs": ("Prepare target tokens and mask", "Locate the target and select nearby sentences"),
    "Encode": ("Encode the target sentence", "Encode the target and context separately"),
    "Fuse context": ("Send the target representation to the classifier", "Combine target and context with GHCF"),
    "Classify": ("Map the target to two class scores", "Map the fused representation to two class scores"),
}
STEP_DURATION = 2.0
LAYER_NORM_EPSILON = 1e-5


def clean(text: str) -> str:
    return " ".join(text.split())


def split_sentences(text: str) -> list[str]:
    boundary = r"""(?:(?<=[.!?])|(?<=[.!?][\"”’')]))\s+(?=[\"“‘(]*[A-Z0-9])"""
    return [
        sentence.strip()
        for sentence in re.split(boundary, clean(text))
        if sentence.strip()
    ]


def normalize(text: str) -> str:
    return clean(re.sub(r"[^\w\s]", " ", text.casefold()))


def locate_target(target: str, sentences: list[str]) -> tuple[int | None, str]:
    wanted = normalize(target)
    if not wanted or not sentences:
        return None, ""

    candidates = [normalize(sentence) for sentence in sentences]
    if wanted in candidates:
        return candidates.index(wanted), "Normalized exact match"

    scores = [SequenceMatcher(None, wanted, candidate).ratio() for candidate in candidates]
    best_index = max(range(len(scores)), key=scores.__getitem__)
    if scores[best_index] >= 0.82:
        return best_index, f"Approximate text match · {scores[best_index]:.2f} similarity"
    return None, ""


def prepare_article(target: str, article: str) -> ArticleContext:
    sentences = split_sentences(article)
    target_index, match_detail = locate_target(target, sentences)
    if target_index is None:
        return ArticleContext(sentences, target_index, match_detail, [], [])
    before = sentences[max(0, target_index - 4):target_index]
    after = sentences[target_index + 1:target_index + 5]
    return ArticleContext(sentences, target_index, match_detail, before, after)


def find_demo(target: str, article: str) -> DemoCase | None:
    for case in EXAMPLES.values():
        if target == case.target and article == case.article:
            return case
    return None


def load_example() -> None:
    case = EXAMPLES.get(st.session_state.example_choice)
    if case is not None:
        st.session_state.target_sentence = case.target
        st.session_state.article_text = case.article
    else:
        st.session_state.target_sentence = ""
        st.session_state.article_text = ""
    st.session_state.pop("analyzed_input", None)


def calculate_fusion(demo: DemoCase) -> FusionTrace:
    # Demo projection uses identity weights. Each gate uses the matching target and context features.
    projected = tuple(tanh(value) for value in demo.context_vector)
    gate = tuple(
        1 / (1 + exp(-(target + ctx))) for target, ctx in zip(demo.target_vector, projected)
    )
    residual = tuple(
        target + weight * ctx for target, weight, ctx in zip(demo.target_vector, gate, projected)
    )
    center = mean(residual)
    variance = pvariance(residual)
    scale = sqrt(variance + LAYER_NORM_EPSILON)
    fused = tuple((value - center) / scale for value in residual)
    return FusionTrace(projected, gate, residual, center, variance, fused)


def format_vector(vector: tuple[float, ...]) -> str:
    return "[" + ", ".join(f"{value:.3f}" for value in vector) + "]"


def bias_probability(biased_logit: float) -> float:
    exponent = exp(biased_logit)
    return exponent / (1 + exponent)


def show_result(biased_logit: float) -> None:
    # This demo head uses the first feature as the biased logit and a zero non-biased logit.
    exponent = exp(biased_logit)
    biased_probability = bias_probability(biased_logit)
    biased = round(biased_probability * 100)
    st.markdown(f"**{'Biased' if biased_probability >= 0.5 else 'Non-biased'}**")
    st.code(
        f"Logits [Non-biased, Biased] = [0, {biased_logit:.3f}]\n"
        f"P(Biased) = exp({biased_logit:.3f}) / (exp(0) + exp({biased_logit:.3f}))\n"
        f"          ≈ {exponent:.3f} / (1 + {exponent:.3f})\n"
        f"          ≈ {biased_probability:.4f} ({biased_probability:.2%})\n"
        f"P(Non-biased) = 1 − P(Biased) ≈ {1 - biased_probability:.4f} ({1 - biased_probability:.2%})",
        language=None,
    )
    st.progress(biased, text=f"Biased · {biased}%")
    st.progress(100 - biased, text=f"Non-biased · {100 - biased}%")


def sentence_items(sentences: list[str]) -> str:
    return "".join(f"<li>{escape(sentence)}</li>" for sentence in sentences)


def mask_preview(text: str) -> str:
    fragments = re.findall(r"\w+|[^\w\s]", text)[:6]
    sequence = ["<s>", *fragments, "</s>", "<pad>", "<pad>"]
    mask = [int(token != "<pad>") for token in sequence]
    tokens = " ".join(f"<code>{escape(token)}</code>" for token in sequence)
    return (
        f"<p><strong>Short padded text example</strong></p><p>{tokens}</p>"
        f"<p><code>Attention mask = {mask}</code></p>"
        "<p><code>mask[i] = 0 for padding, 1 otherwise</code></p>"
        "<p>The text fragments illustrate the mask rule used after RoBERTa subword tokenization.</p>"
    )


def stage_previews(
    target: str, context: ArticleContext, demo: DemoCase | None, fusion: FusionTrace | None,
) -> dict[str, tuple[str, str]]:
    target_preview = f'<p class="analysis-input">{escape(target)}</p>'
    target_mask = mask_preview(target)

    article_preview = "<p>Enter an article to preview its sentences.</p>"
    if context.sentences:
        article_preview = f"<p><strong>Article sentences</strong></p><ol>{sentence_items(context.sentences[:5])}</ol>"
        if len(context.sentences) > 5:
            article_preview += f"<p>Showing the first 5 of {len(context.sentences)} sentences.</p>"

    context_preview = "<p>The target could not be matched in the article.</p>"
    if context.target_index is not None:
        context_preview = (
            f"<p><strong>Target at sentence {context.target_index + 1} of {len(context.sentences)}</strong> "
            f"· {escape(context.match_detail)}</p>"
        )
        if context.neighbor_count:
            context_preview += mask_preview(" ".join(context.before + context.after))
        for label, sentences in (("Before the target", context.before), ("After the target", context.after)):
            items = f"<ul>{sentence_items(sentences)}</ul>" if sentences else "<p>No sentences on this side.</p>"
            context_preview += f"<p><strong>{label}</strong></p>{items}"
        context_preview += "<p>Input limits: 128 target tokens and 384 context tokens.</p>"

    baseline_encoding = "<p>The encoder converts the target IDs and mask into 768 features.</p>"
    enhanced_encoding = "<p>The shared encoder produces 768 features each for the target and context.</p>"
    baseline_forward = "<p>The target representation goes straight to the classification head.</p>"
    fusion_preview = (
        "<p>The sigmoid gate scales each projected context feature before it is added to the target.</p>"
        "<p>Layer normalization follows the addition.</p>"
    )
    if not context.neighbor_count:
        enhanced_encoding = "<p>The context branch has no neighboring sentences to encode.</p>"
        fusion_preview = "<p>Context fusion needs neighboring sentences.</p>"

    baseline_decision = "<p>The classifier computes Biased and Non-biased logits from the target.</p>"
    enhanced_decision = "<p>The classifier computes Biased and Non-biased logits from the fused features.</p>"
    if demo is not None and fusion is not None:
        target_vector = format_vector(demo.target_vector)
        baseline_encoding += f"<p><code>Demo target vector = {target_vector}</code></p>"
        enhanced_encoding += (
            f"<p><code>Demo target vector = {target_vector}</code></p>"
            f"<p><code>Demo context vector = {format_vector(demo.context_vector)}</code></p>"
        )
        baseline_forward += f"<p><code>Classifier input = {target_vector}</code></p>"
        fusion_preview = (
            "<p><strong>Worked 3-feature example</strong></p>"
            f"<p><code>Projected = tanh(context) ≈ {format_vector(fusion.projected)}</code></p>"
            f"<p><code>Gate = σ(target + projected) ≈ {format_vector(fusion.gate)}</code></p>"
            f"<p><code>First gate = σ({demo.target_vector[0]:.3f} + ({fusion.projected[0]:.3f}))"
            f" ≈ {fusion.gate[0]:.3f}</code></p>"
            f"<p><code>Residual = target + gate ⊙ projected ≈ {format_vector(fusion.residual)}</code></p>"
            f"<p><code>First residual = {demo.target_vector[0]:.3f} + {fusion.gate[0]:.3f}"
            f" × ({fusion.projected[0]:.3f}) ≈ {fusion.residual[0]:.3f}</code></p>"
            f"<p><code>Mean ≈ {fusion.mean:.3f}; variance ≈ {fusion.variance:.4f}</code></p>"
            f"<p><code>LayerNorm(residual) = (residual − mean) / √(variance + {LAYER_NORM_EPSILON:.5f})</code></p>"
            f"<p><code>Fused ≈ {format_vector(fusion.fused)}</code></p>"
        )
        baseline_decision += f"<p><code>Demo logits [Non-biased, Biased] = [0, {demo.target_vector[0]:.3f}]</code></p>"
        enhanced_decision += f"<p><code>Demo logits [Non-biased, Biased] = [0, {fusion.fused[0]:.3f}]</code></p>"
        decision_preview = "<p>Softmax converts these logits into the scores shown after this step.</p>"
    else:
        decision_preview = "<p>Choose a seeded example to see the numerical score calculation.</p>"

    return {
        "Read inputs": (target_preview, article_preview),
        "Prepare inputs": (target_mask + "<p>Target input limit: 128 tokens.</p>", context_preview),
        "Encode": (baseline_encoding, enhanced_encoding),
        "Fuse context": (baseline_forward, fusion_preview),
        "Classify": (baseline_decision + decision_preview, enhanced_decision + decision_preview),
    }


def timeline_markup(
    completed: int, context: ArticleContext, previews: dict[str, tuple[str, str]],
) -> str:
    count = len(context.sentences)
    context_count = context.neighbor_count
    paths = []
    for column, title in enumerate(("Baseline DA-RoBERTa", "Enhanced DA-RoBERTa + GHCF")):
        rows = []
        for index, (stage, labels) in enumerate(STAGES.items()):
            label = labels[column]
            skipped = column == 1 and stage == "Fuse context" and context_count == 0
            if index < completed:
                status, icon, state = (
                    ("skipped", "–", "Skipped") if skipped else ("complete", "✓", "Complete")
                )
                if column == 1 and stage == "Read inputs":
                    label = (
                        f"Split the article into {count} {'sentence' if count == 1 else 'sentences'}"
                        if count else "Read inputs · no article text"
                    )
                if column == 1 and stage == "Prepare inputs":
                    label = (
                        f"Selected nearby sentences · {context_count}"
                        if context_count else "No nearby context available"
                    )
                if skipped:
                    label = "Context fusion unavailable"
            elif index == completed and skipped:
                status, icon, state = "skipped", "–", "Skipped"
                label = "Context fusion unavailable"
            elif index == completed:
                status, icon, state = "active", "◉", "In progress"
            else:
                status, icon, state = "pending", "○", "Waiting"
            current, preview = "", ""
            if index == completed:
                current = ' aria-current="step"'
                preview = f'<div class="analysis-preview">{previews[stage][column]}</div>'
            rows.append(
                f'<li class="analysis-step {status}"{current}>'
                f'<span aria-hidden="true">{icon}</span> '
                f'{escape(label)} <small>{state}</small>{preview}</li>'
            )
        paths.append(f'<section class="analysis-path"><h3>{title}</h3><ol>{"".join(rows)}</ol></section>')
    return f'<div class="analysis-timeline" aria-label="Model walkthrough progress">{"".join(paths)}</div>'


def show_results(demo: DemoCase | None, fusion: FusionTrace | None) -> None:
    st.markdown("#### Numerical demo results")
    if demo is None or fusion is None:
        st.info("Choose a seeded example to see the calculated Biased and Non-biased scores for both models.")
        return

    st.caption("The demo classifier uses the first input feature as the Biased logit and 0 as the Non-biased logit.")
    baseline, enhanced = st.columns(2, gap="medium")
    with baseline.container(border=True):
        st.markdown("**Baseline DA-RoBERTa**")
        show_result(demo.target_vector[0])
    with enhanced.container(border=True):
        st.markdown("**Enhanced DA-RoBERTa + GHCF**")
        show_result(fusion.fused[0])
    st.caption(demo.reading)


def remove_cue(vector: tuple[float, ...], cue: DemoCue) -> tuple[float, ...]:
    return tuple(value - contribution for value, contribution in zip(vector, cue.features))


def calculate_attributions(
    demo: DemoCase, fusion: FusionTrace,
) -> tuple[list[Attribution], list[Attribution], list[Attribution]]:
    # Perturb the seeded feature contribution for one cue at a time and reuse the demo classifier.
    baseline_score = 100 * bias_probability(demo.target_vector[0])
    enhanced_score = 100 * bias_probability(fusion.fused[0])
    baseline_target, enhanced_target, enhanced_context = [], [], []

    for cue in demo.target_cues:
        perturbed = replace(demo, target_vector=remove_cue(demo.target_vector, cue))
        baseline_target.append(Attribution(
            cue.text, baseline_score, 100 * bias_probability(perturbed.target_vector[0]),
        ))
        enhanced_target.append(Attribution(
            cue.text, enhanced_score, 100 * bias_probability(calculate_fusion(perturbed).fused[0]),
        ))

    for cue in demo.context_cues:
        perturbed = replace(demo, context_vector=remove_cue(demo.context_vector, cue))
        enhanced_context.append(Attribution(
            cue.text, enhanced_score, 100 * bias_probability(calculate_fusion(perturbed).fused[0]),
        ))

    return baseline_target, enhanced_target, enhanced_context


def highlighted_evidence(text: str, attributions: list[Attribution]) -> str:
    if not attributions:
        return escape(text)

    by_text = {item.text.casefold(): item for item in attributions}
    alternatives = "|".join(re.escape(item) for item in sorted(by_text, key=len, reverse=True))
    pattern = re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.IGNORECASE)
    pieces = []
    position = 0
    for match in pattern.finditer(text):
        pieces.append(escape(text[position:match.start()]))
        score = by_text[match.group().casefold()].contribution
        direction = "increases-bias" if score > 0 else "decreases-bias" if score < 0 else "neutral-effect"
        label = f"{score:+.2f} percentage points"
        pieces.append(
            f'<mark class="attribution-mark {direction}" title="{label}">'
            f'{escape(match.group())}<sup> {score:+.2f} pp</sup></mark>'
        )
        position = match.end()
    pieces.append(escape(text[position:]))
    return "".join(pieces)


def show_evidence(text: str, attributions: list[Attribution]) -> None:
    st.markdown(
        f'<p class="attribution-text">{highlighted_evidence(text, attributions)}</p>',
        unsafe_allow_html=True,
    )
    ranked = sorted(attributions, key=lambda item: abs(item.contribution), reverse=True)
    st.table([
        {
            "Word or phrase": item.text,
            "Biased score after removal": f"{item.masked_score:.2f}%",
            "Contribution": f"{item.contribution:+.2f} pp",
        }
        for item in ranked
    ])
    if ranked:
        strongest = ranked[0]
        st.caption(
            f"Largest absolute effect: {strongest.text} ({strongest.contribution:+.2f} pp). "
            f"Calculation: {strongest.full_score:.4f}% − {strongest.masked_score:.4f}% "
            f"≈ {strongest.contribution:+.2f} percentage points."
        )


def show_attributions(demo: DemoCase | None, fusion: FusionTrace | None, context: ArticleContext) -> None:
    st.markdown("#### Explain the prediction")
    if demo is None or fusion is None:
        st.caption("Choose a seeded example to view its simulated word and context attributions.")
        return

    st.info(
        "Simulated word-level attribution. Each highlighted word or phrase has an assigned demo feature "
        "contribution. Removing that contribution and recomputing the score produces the displayed effect."
    )
    st.caption("Contribution = original Biased score − Biased score after removal, in percentage points (pp).")
    st.markdown(
        '<p class="attribution-legend"><mark class="attribution-mark increases-bias">+ Raises Biased score</mark> '
        '<mark class="attribution-mark decreases-bias">− Lowers Biased score</mark></p>',
        unsafe_allow_html=True,
    )

    baseline_target, enhanced_target, enhanced_context = calculate_attributions(demo, fusion)
    baseline, enhanced = st.columns(2, gap="medium")
    with baseline.container(border=True):
        st.markdown("**Baseline DA-RoBERTa**")
        st.caption(f"Target sentence · original Biased score {100 * bias_probability(demo.target_vector[0]):.2f}%")
        show_evidence(demo.target, baseline_target)
    with enhanced.container(border=True):
        st.markdown("**Enhanced DA-RoBERTa + GHCF**")
        st.caption(f"Target sentence · original Biased score {100 * bias_probability(fusion.fused[0]):.2f}%")
        show_evidence(demo.target, enhanced_target)
        if enhanced_context:
            st.markdown("**Influential surrounding context**")
            show_evidence(" ".join(context.before + context.after), enhanced_context)


def main() -> None:
    st.set_page_config(page_title="DA-RoBERTa | Media Bias Analysis", page_icon="📰", layout="wide")
    st.markdown(
        """
        <style>
          .block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 2rem;}
          .analysis-timeline {display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:1rem;}
          .analysis-path {padding:.85rem; border:1px solid rgba(126, 139, 154, .38); border-radius:12px;}
          .analysis-path h3 {font-size:1rem; margin:0 0 .65rem; padding:0;}
          .analysis-path > ol {margin:0; padding:0; list-style:none;}
          .analysis-step {display:grid; grid-template-columns:1rem 1fr auto; gap:.55rem; align-items:start;
            padding:.48rem .5rem; margin:0 0 .3rem; border-left:3px solid transparent; border-radius:5px;}
          .analysis-step small {font-size:.76rem; white-space:nowrap;}
          .analysis-step.pending {opacity:.58;}
          .analysis-step.active {border-color:#4789e8; background:rgba(71, 137, 232, .15); font-weight:700;}
          .analysis-step.complete {border-color:#29a56c; background:rgba(41, 165, 108, .17);}
          .analysis-step.complete span {color:#158252; font-weight:800;}
          .analysis-step.skipped {border-color:#ae8a48; background:rgba(174, 138, 72, .13);}
          .analysis-preview {grid-column:2 / -1; padding:.55rem .75rem; border-radius:7px;
            border:1px solid rgba(126, 139, 154, .38); background:rgba(126, 139, 154, .10);
            font-size:.9rem; font-weight:400; overflow-wrap:anywhere;}
          .analysis-step .analysis-preview {max-height:14rem; overflow:auto;}
          .analysis-preview p {margin:0 0 .35rem;}
          .analysis-preview p:last-child {margin-bottom:0;}
          .analysis-preview code {white-space:normal;}
          .analysis-preview ol, .analysis-preview ul {margin:.15rem 0 .4rem; padding-left:1.15rem;}
          .analysis-preview li {margin:0 0 .25rem;}
          .analysis-preview .analysis-input {font-weight:600;}
          .attribution-text {line-height:2; padding:.6rem; border:1px solid rgba(126, 139, 154, .38);
            border-radius:7px; overflow-wrap:anywhere;}
          .attribution-mark {color:inherit; font-weight:600; padding:.1rem .25rem;
            border-bottom:2px solid; border-radius:4px; box-decoration-break:clone;}
          .attribution-mark.increases-bias {background:rgba(225, 83, 63, .22); border-color:#d95745;}
          .attribution-mark.decreases-bias {background:rgba(41, 165, 108, .20); border-color:#29a56c;}
          .attribution-mark.neutral-effect {background:rgba(126, 139, 154, .16); border-color:#7e8b9a;}
          .attribution-mark sup {font-size:.73em; white-space:nowrap;}
          .attribution-legend {display:flex; gap:.75rem; flex-wrap:wrap;}
          @media (max-width:700px) {.analysis-timeline {grid-template-columns:1fr;}}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("DA-RoBERTa Media Bias Analysis")
    st.caption("Compare how sentence-only DA-RoBERTa and DA-RoBERTa with GHCF process the same target.")
    if "example_choice" not in st.session_state:
        st.session_state.example_choice = DEFAULT_EXAMPLE
        load_example()
    st.selectbox("Load a seeded example", ["Custom text", *EXAMPLES], key="example_choice", on_change=load_example)

    with st.container(border=True):
        left, right = st.columns([0.9, 1.1], gap="large")
        with left:
            target = clean(st.text_area("Target sentence", height=145, key="target_sentence"))
        with right:
            article = clean(st.text_area("Full news article", height=145, key="article_text"))
            st.caption("Article text supplies the enhanced model’s nearby context.")
        analyze = st.button("Analyze", type="primary", use_container_width=True, disabled=not target)

    st.header("Live analysis")
    st.info(
        "Simulation. Article splitting, target matching, and context selection run on your input. "
        "Seeded examples compute scores from fixed 3-feature vectors and demonstration weights."
    )
    if not analyze and st.session_state.get("analyzed_input") != (target, article):
        st.caption("Select Analyze to run the walkthrough.")
        return

    timeline = st.empty()
    progress = st.empty()
    results = st.empty()
    stages = list(STAGES)
    context = prepare_article(target, article)
    demo = find_demo(target, article)
    fusion = calculate_fusion(demo) if demo is not None else None
    previews = stage_previews(target, context, demo, fusion)

    def update_timeline(completed: int) -> None:
        timeline.markdown(timeline_markup(completed, context, previews), unsafe_allow_html=True)
        message = (
            f"Stage {completed + 1} of {len(stages)} · {stages[completed]}"
            if completed < len(stages) else "Walkthrough complete"
        )
        progress.progress(completed / len(stages), text=message)

    if analyze:
        st.session_state.pop("analyzed_input", None)
        results.empty()
        for completed, stage in enumerate(stages):
            update_timeline(completed)
            sleep(2 * STEP_DURATION if stage == "Fuse context" and fusion is not None else STEP_DURATION)
        st.session_state.analyzed_input = (target, article)
        st.session_state.review_stage = stages[0]

    update_timeline(len(stages))
    with results.container():
        show_results(demo, fusion)
        show_attributions(demo, fusion, context)

        with st.expander("Review a stage"):
            selected = st.radio("Walkthrough stage", stages, horizontal=True, key="review_stage")
            baseline, enhanced = st.columns(2, gap="medium")
            for column, title, preview in zip(
                (baseline, enhanced), ("Baseline DA-RoBERTa", "Enhanced DA-RoBERTa + GHCF"), previews[selected],
            ):
                with column:
                    st.markdown(f"**{title}**")
                    st.markdown(f'<div class="analysis-preview">{preview}</div>', unsafe_allow_html=True)
            if selected == "Fuse context" and context.neighbor_count:
                with enhanced:
                    st.code(
                        "projected = tanh(W_context · h_context + b_context)\n"
                        "gate      = sigmoid(W_gate · [h_target; projected] + b_gate)\n"
                        "fused     = LayerNorm(h_target + gate ⊙ projected)",
                        language=None,
                    )


if __name__ == "__main__":
    main()
