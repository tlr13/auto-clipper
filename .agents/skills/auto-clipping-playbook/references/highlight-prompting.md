# Highlight Selection Prompting & Scoring Rubric

Use these guidelines when implementing or refining `src/auto_clipper/analyze.py`
with the Gemini Interactions API (`gemini-4-hydrogen`).

## 1. Multi-Criteria Scoring Rubric

Ask Gemini to evaluate every candidate clip across three independent 1–10 dimensions:

| Metric | Definition |
| :--- | :--- |
| `hook_score` | Strength of the first 3 seconds (curiosity gap, bold claim, conflict, surprising number, emotional peak). |
| `retention_score` | Pacing, clarity, and mid-clip momentum—avoids rambling, filler, or dead setups. |
| `completeness_score` | Standalone narrative arc (clear setup -> insight/climax -> clean landing) without needing outside context from earlier in the video. |

Compute a weighted `overall_score` (or let post-processing combine LLM scores with YouTube `heatmap_score` when available).

## 2. Hard Constraints for the System Instruction

- **Start on a hook, never on filler:** Avoid starting clips with "Um, yeah, so basically..." or "Like I said earlier...".
- **Respect duration window:** Target `min_duration_seconds` to `max_duration_seconds` (typically 20–60s for Shorts/Reels/TikTok).
- **Exact transcript anchoring:** Instruct Gemini to copy exact start/end timestamps from the provided `[MM:SS - MM:SS]` (or second-indexed) transcript lines rather than guessing.
- **No mid-thought endings:** Every clip must end on a completed sentence or punchline.
- **Language matching:** Generate `title`, `hook_line`, and `reason` in the same language as the video transcript unless the user overrides it.

## 3. Multi-Signal Context Injection

When YouTube metadata is present, prepend concise context blocks before the transcript chunk:
1. **Video Title & Chapters:** Helps Gemini understand topic shifts and avoid cutting across unrelated chapters.
2. **Top YouTube Heatmap Peaks ("Most Replayed"):** Give timestamps of the highest replay peaks inside the current window as *high-priority hints*—not mandatory overrides (because intros/sponsors can also spike).

## 4. Sliding-Window Strategy for Long Videos

For transcripts longer than `transcript_chunk_minutes` (default 15 minutes):
- Split into overlapping windows (`overlap = 2 minutes`) along segment boundaries.
- Run Gemini structured output on each window using `ClipSelectionResponse.model_json_schema()`.
- Merge all candidates, run `postprocess.snap_and_pad_clip`, then run `postprocess.deduplicate_candidates` (IoU threshold ~0.35) and return top `max_clips`.
