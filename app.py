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

STAGES = {
    "Read inputs": ("Read the target sentence", "Split the article into sentences"),
    "Prepare inputs": ("Prepare target tokens and mask", "Locate the target and select nearby sentences"),
    "Encode": ("Encode the target sentence", "Encode the target and context separately"),
    "Fuse context": ("Send the target representation to the classifier", "Combine target and context with GHCF"),
    "Classify": ("Map the target to two class scores", "Map the fused representation to two class scores"),
}
STEP_DURATION = 0.85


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


def show_text(text: str) -> None:
    st.markdown(f'<p class="input-preview">{escape(text)}</p>', unsafe_allow_html=True)


def show_result(biased: int) -> None:
    st.markdown(f"**{'Biased' if biased >= 50 else 'Non-biased'}**")
    st.progress(biased, text=f"Biased · {biased}%")
    st.progress(100 - biased, text=f"Non-biased · {100 - biased}%")


def timeline_markup(completed: int, count: int | None, context_count: int | None) -> str:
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
                if column == 1 and stage == "Read inputs" and count is not None:
                    label = (
                        f"Split the article into {count} {'sentence' if count == 1 else 'sentences'}"
                        if count else "Read inputs · no article text"
                    )
                if column == 1 and stage == "Prepare inputs" and context_count is not None:
                    label = (
                        f"Selected nearby sentences · {context_count}"
                        if context_count else "No nearby context available"
                    )
                if skipped:
                    label = "Context fusion unavailable"
            elif index == completed and not skipped:
                status, icon, state = "active", "◉", "In progress"
            else:
                status, icon, state = "pending", "○", "Waiting"
            current = ' aria-current="step"' if status == "active" else ""
            rows.append(
                f'<li class="analysis-step {status}"{current}>'
                f'<span aria-hidden="true">{icon}</span> '
                f'{escape(label)} <small>{state}</small></li>'
            )
        paths.append(f'<section class="analysis-path"><h3>{title}</h3><ol>{"".join(rows)}</ol></section>')
    return f'<div class="analysis-timeline" aria-label="Model walkthrough progress">{"".join(paths)}</div>'


def show_stage(
    stage: str,
    target: str,
    sentences: list[str],
    target_index: int | None,
    match_detail: str,
    before: list[tuple[int, str]],
    after: list[tuple[int, str]],
    demo: DemoCase | None,
) -> None:
    st.markdown(f"#### {stage}")
    baseline, enhanced = st.columns(2, gap="medium")
    with baseline.container(border=True):
        st.markdown("**Baseline DA-RoBERTa**")
        if stage == "Read inputs":
            st.caption("Target sentence only")
            show_text(target)
        elif stage == "Prepare inputs":
            st.write("The tokenizer converts the target to RoBERTa subword IDs and an attention mask.")
            st.caption("Target budget · 128 tokens")
        elif stage == "Encode":
            st.write("DA-RoBERTa creates one 768-dimensional target representation.")
            st.code("target IDs + mask → encoder → h_target", language=None)
        elif stage == "Fuse context":
            st.write("The classifier receives the target representation directly.")
            st.code("h_target → classification head", language=None)
        else:
            st.caption("The classification head maps the target representation to two class scores.")
            if demo is not None:
                show_result(demo.baseline_biased)
            else:
                st.write("Choose a seeded example to see a predefined result.")

    with enhanced.container(border=True):
        st.markdown("**Enhanced DA-RoBERTa + GHCF**")
        if stage == "Read inputs":
            st.caption(f"Same target sentence · article split into {len(sentences)} sentence(s)")
            show_text(target)
            if sentences:
                with st.expander("Inspect article sentences"):
                    for index, sentence in enumerate(sentences, start=1):
                        show_text(f"{index}. {sentence}")
        elif stage == "Prepare inputs":
            if target_index is None:
                st.write(
                    "Paste an article containing the target sentence to preview its context. "
                    "The current input has no matched article sentence."
                )
            else:
                st.write(f"Target at sentence {target_index + 1} of {len(sentences)} · {match_detail}")
                st.caption(
                    "Up to four sentences before and four after. The target stays in its own input."
                )
                for group, nearby in (("Before the target", before), ("After the target", after)):
                    st.markdown(f"**{group} · {len(nearby)}**")
                    for index, sentence in nearby:
                        show_text(f"{index + 1}. {sentence}")
            st.caption("RoBERTa tokenizes the two inputs separately · 128 target tokens · 384 context tokens")
        elif stage == "Encode":
            st.write(
                "The same encoder processes the target and selected context in separate passes. "
                "Each produces a 768-dimensional representation."
            )
            st.code(
                "target IDs + mask  → shared encoder → h_target\n"
                "context IDs + mask → shared encoder → h_context",
                language=None,
            )
        elif stage == "Fuse context":
            st.write(
                "GHCF projects the context vector. A learned sigmoid gate uses both representations "
                "to scale the projected context feature by feature. The model adds this contribution "
                "to the target and normalizes the result."
            )
            st.code(
                "projected = tanh(W_context · h_context + b_context)\n"
                "gate      = sigmoid(W_gate · [h_target; projected] + b_gate)\n"
                "fused     = LayerNorm(h_target + gate ⊙ projected)",
                language=None,
            )
        else:
            st.caption("The classification head maps the fused representation to two class scores for the target.")
            if demo is not None:
                show_result(demo.enhanced_biased)
            else:
                st.write("Choose a seeded example to see a predefined result.")


def main() -> None:
    st.set_page_config(page_title="DA-RoBERTa | Media Bias Analysis", page_icon="📰", layout="wide")
    st.markdown(
        """
        <style>
          .block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 2rem;}
          .input-preview {background: rgba(61, 113, 155, .10); border-left: 3px solid #5485ac;
            padding: .55rem .8rem; border-radius: 0 6px 6px 0; overflow-wrap: anywhere;}
          .analysis-timeline {display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:1rem;}
          .analysis-path {padding:.85rem; border:1px solid rgba(126, 139, 154, .38); border-radius:12px;}
          .analysis-path h3 {font-size:1rem; margin:0 0 .65rem; padding:0;}
          .analysis-path ol {margin:0; padding:0; list-style:none;}
          .analysis-step {display:grid; grid-template-columns:1rem 1fr auto; gap:.55rem; align-items:start;
            padding:.48rem .5rem; margin:0 0 .3rem; border-left:3px solid transparent; border-radius:5px;}
          .analysis-step small {font-size:.76rem; white-space:nowrap;}
          .analysis-step.pending {opacity:.58;}
          .analysis-step.active {border-color:#4789e8; background:rgba(71, 137, 232, .15); font-weight:700;}
          .analysis-step.complete {border-color:#29a56c; background:rgba(41, 165, 108, .17);}
          .analysis-step.complete span {color:#158252; font-weight:800;}
          .analysis-step.skipped {border-color:#ae8a48; background:rgba(174, 138, 72, .13);}
          @media (max-width:700px) {.analysis-timeline {grid-template-columns:1fr;}}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("DA-RoBERTa Media Bias Analysis")
    st.caption("Compare how sentence-only DA-RoBERTa and DA-RoBERTa with GHCF process the same target.")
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
        st.caption("Select a seeded example or enter a target sentence, then select Analyze.")
        return

    timeline = st.empty()
    progress = st.empty()
    stages = list(STAGES)

    def update_timeline(completed: int, count: int | None = None, neighbors: int | None = None) -> None:
        timeline.markdown(timeline_markup(completed, count, neighbors), unsafe_allow_html=True)
        message = (
            f"Stage {completed + 1} of {len(stages)} · {stages[completed]}"
            if completed < len(stages) else "Walkthrough complete"
        )
        progress.progress(completed / len(stages), text=message)

    if analyze:
        st.session_state.pop("analyzed_input", None)
        update_timeline(0)

    sentences = split_sentences(article)
    if analyze:
        sleep(STEP_DURATION)
        update_timeline(1, len(sentences))

    target_index, match_detail = locate_target(target, sentences)
    before, after = [], []
    if target_index is not None:
        before = [(index, sentences[index]) for index in range(max(0, target_index - 4), target_index)]
        after = [(index, sentences[index]) for index in range(target_index + 1, min(len(sentences), target_index + 5))]

    demo = find_demo(target, article)
    context_count = len(before) + len(after)
    if analyze:
        for completed in range(2, len(stages)):
            sleep(STEP_DURATION)
            update_timeline(completed, len(sentences), context_count)
        sleep(STEP_DURATION)
        st.session_state.analyzed_input = (target, article)
        st.session_state.walkthrough_stage = "All stages"

    update_timeline(len(stages), len(sentences), context_count)
    show_stage("Classify", target, sentences, target_index, match_detail, before, after, demo)
    if demo is not None:
        st.caption(demo.reading)

    with st.expander("Inspect inputs and model stages"):
        detail_stages = stages[:-1]
        selected = st.radio(
            "Walkthrough stage", ["All stages", *detail_stages], horizontal=True, key="walkthrough_stage"
        )
        for stage in detail_stages if selected == "All stages" else [selected]:
            show_stage(stage, target, sentences, target_index, match_detail, before, after, demo)


if __name__ == "__main__":
    main()
