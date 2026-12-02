from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import escape
from time import sleep

import streamlit as st


@dataclass(frozen=True)
class DemoCase:
    target: str
    article: str
    baseline_biased: int
    enhanced_biased: int
    reading: str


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


EXAMPLES = {
    "Biased example": DemoCase(
        target="The mayor’s reckless decision devastated the community, critics said.",
        article=(
            "Residents gathered outside city hall on Tuesday to discuss the new budget. "
            "The mayor’s reckless decision devastated the community, critics said. "
            "The mayor’s office said the changes were intended to reduce costs. "
            "City council members are expected to review the plan next month."
        ),
        baseline_biased=76,
        enhanced_biased=76,
        reading=(
            "Both demo outputs are Biased. The target contains evaluative wording, "
            "including ‘reckless’ and ‘devastated’."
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
        baseline_biased=29,
        enhanced_biased=29,
        reading="Both demo outputs are Non-biased. The target reports a vote in factual terms.",
    ),
    "Attribution in context": DemoCase(
        target="The rollout was a disaster.",
        article=(
            "In a recorded interview, a resident described the first day of the new bus route. "
            "The rollout was a disaster. "
            "That was how the resident, who said she had missed two buses, described the change. "
            "The transport office reported that the rest of the routes ran on schedule."
        ),
        baseline_biased=74,
        enhanced_biased=36,
        reading=(
            "The target alone reads as an evaluative statement. The following sentence "
            "attributes it to a resident. The two scripted outputs illustrate how this "
            "additional evidence could affect a prediction."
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


def show_result(biased: int) -> None:
    st.markdown(f"**{'Biased' if biased >= 50 else 'Non-biased'}**")
    st.progress(biased, text=f"Biased · {biased}%")
    st.progress(100 - biased, text=f"Non-biased · {100 - biased}%")


def sentence_items(sentences: list[str]) -> str:
    return "".join(f"<li>{escape(sentence)}</li>" for sentence in sentences)


def stage_previews(target: str, context: ArticleContext, seeded: bool) -> dict[str, tuple[str, str]]:
    target_preview = f'<p class="analysis-input">{escape(target)}</p>'
    fragments = re.findall(r"\w+|[^\w\s]", target)
    fragment_preview = " ".join(f"<code>{escape(fragment)}</code>" for fragment in fragments[:18])
    if len(fragments) > 18:
        fragment_preview += " …"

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
        for label, sentences in (("Before the target", context.before), ("After the target", context.after)):
            items = f"<ul>{sentence_items(sentences)}</ul>" if sentences else "<p>No sentences on this side.</p>"
            context_preview += f"<p><strong>{label}</strong></p>{items}"
        context_preview += "<p>Input limits: 128 target tokens and 384 context tokens.</p>"

    enhanced_encoding = (
        "<p>The shared encoder runs separately for the target and context.</p>"
        "<p><code>Target IDs + mask → 768 target features</code></p>"
        "<p><code>Context IDs + mask → 768 context features</code></p>"
    )
    fusion_preview = (
        "<p>The sigmoid gate scales each projected context feature before it is added to the target.</p>"
        "<p><strong>Illustrative calculation for one feature</strong></p>"
        "<p><code>0.40 target + 0.60 gate × 0.50 context = 0.70</code></p>"
        "<p>Layer normalization follows the addition.</p>"
    )
    if not context.neighbor_count:
        enhanced_encoding = "<p>The context branch has no neighboring sentences to encode.</p>"
        fusion_preview = "<p>Context fusion needs neighboring sentences.</p>"

    decision_preview = "<p>Seeded class scores will appear when this step finishes.</p>" if seeded else (
        "<p>Choose a seeded example to show predefined scores for both models.</p>"
    )
    return {
        "Read inputs": (target_preview, article_preview),
        "Prepare inputs": (
            "<p><strong>Text fragments</strong></p>"
            f"<p>{fragment_preview}</p>"
            "<p>RoBERTa would convert the target to subword IDs and an attention mask. Limit: 128 tokens.</p>",
            context_preview,
        ),
        "Encode": (
            "<p>The encoder builds a representation of the target sentence.</p>"
            "<p><code>Target IDs + mask → 768 target features</code></p>",
            enhanced_encoding,
        ),
        "Fuse context": (
            "<p>The target representation goes straight to the classification head.</p>"
            "<p><code>768 target features → classification head</code></p>",
            fusion_preview,
        ),
        "Classify": (
            "<p>The classifier compares the Biased and Non-biased scores from the target representation.</p>"
            + decision_preview,
            "<p>The classifier compares the Biased and Non-biased scores from the fused representation.</p>"
            + decision_preview,
        ),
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


def show_results(demo: DemoCase | None) -> None:
    st.markdown("#### Seeded results")
    if demo is None:
        st.info("Choose a seeded example to see the predefined Biased and Non-biased scores for both models.")
        return

    baseline, enhanced = st.columns(2, gap="medium")
    with baseline.container(border=True):
        st.markdown("**Baseline DA-RoBERTa**")
        show_result(demo.baseline_biased)
    with enhanced.container(border=True):
        st.markdown("**Enhanced DA-RoBERTa + GHCF**")
        show_result(demo.enhanced_biased)
    st.caption(demo.reading)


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
          .analysis-step .analysis-preview {max-height:11rem; overflow:auto;}
          .analysis-preview p {margin:0 0 .35rem;}
          .analysis-preview p:last-child {margin-bottom:0;}
          .analysis-preview ol, .analysis-preview ul {margin:.15rem 0 .4rem; padding-left:1.15rem;}
          .analysis-preview li {margin:0 0 .25rem;}
          .analysis-preview .analysis-input {font-weight:600;}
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
        "The model steps are simulated, and seeded examples use predefined class scores."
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
    previews = stage_previews(target, context, demo is not None)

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
        for completed in range(len(stages)):
            update_timeline(completed)
            sleep(STEP_DURATION)
        st.session_state.analyzed_input = (target, article)
        st.session_state.review_stage = stages[0]

    update_timeline(len(stages))
    with results.container():
        show_results(demo)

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
