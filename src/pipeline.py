"""Sequential Story-to-Character-Name Pipeline (Step 3).

Connects `src/story_analyzer.py` with `src/synthesizer.py`:
1. Loads cached story analysis JSON if present (avoiding redundant LLM calls), or runs
   `StoryAnalyzer` and saves the analysis JSON immediately.
2. Seeds `existing_character_names` automatically from all `named_characters` in the story.
3. Sequentially generates names for each `unnamed_character`, appending each character's
   #1 selected name into `existing_character_names` so later characters never clash phonetically
   with earlier main characters or minor named characters.
4. Saves intermediate JSON checkpoints after every character step to protect API quota.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from src.linguistic_filter import _clean_text
from src.llm_client import PRIMARY_LLM_MODEL, GeminiLLMClient
from src.retriever import HybridNameRetriever
from src.story_analyzer import DEFAULT_STORY_PATH, AnalysisMode, StoryAnalyzer
from src.synthesizer import NameSynthesizer

SelectionStrategy = Literal["existing_top1", "synthesized_top1"]


def _select_top1_character_name(
    naming_result: dict[str, Any],
    strategy: SelectionStrategy = "existing_top1",
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Pick the #1 winning name for a character to add into `existing_character_names`.

    Returns:
      (selected_name, selected_source, selected_record)
    """
    if naming_result.get("is_low_confidence"):
        return None, None, None

    existing_recs = naming_result.get("existing_recommendations") or []
    synth_recs = naming_result.get("synthesized_names") or []

    if strategy == "synthesized_top1":
        if synth_recs:
            top = synth_recs[0]
            return _clean_text(top["name"]), "synthesized_top1", top
        if existing_recs:
            top = existing_recs[0]
            return _clean_text(top["name"]), "existing_top1_fallback", top
        return None, None, None

    # Default: existing_top1 (verified corpus name #1, fallback to synthesized #1)
    if existing_recs:
        top = existing_recs[0]
        return _clean_text(top["name"]), "existing_top1", top
    if synth_recs:
        top = synth_recs[0]
        return _clean_text(top["name"]), "synthesized_top1_fallback", top
    return None, None, None


class StoryNamingPipeline:
    """End-to-end Thai story analysis and sequential clash-free character naming pipeline."""

    def __init__(
        self,
        *,
        retriever: HybridNameRetriever | None = None,
        llm_client: GeminiLLMClient | None = None,
        analyzer: StoryAnalyzer | None = None,
        synthesizer: NameSynthesizer | None = None,
        api_key: str | None = None,
        model_name: str = PRIMARY_LLM_MODEL,
    ) -> None:
        self.llm_client = (
            llm_client
            if llm_client is not None
            else GeminiLLMClient(api_key=api_key, default_model=model_name)
        )
        self.retriever = (
            retriever
            if retriever is not None
            else HybridNameRetriever(api_key=api_key)
        )
        if self.llm_client.client is not None:
            self.retriever._client = self.llm_client.client
        self.analyzer = (
            analyzer
            if analyzer is not None
            else StoryAnalyzer(
                llm_client=self.llm_client,
                api_key=api_key,
                model_name=model_name,
            )
        )
        self.synthesizer = (
            synthesizer
            if synthesizer is not None
            else NameSynthesizer(
                retriever=self.retriever,
                api_key=api_key,
                model_name=model_name,
                llm_client=self.llm_client,
            )
        )

    @staticmethod
    def _save_json(path: Path | str | None, payload: dict[str, Any]) -> None:
        if path is None:
            return
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def run(
        self,
        story_path: Path | str = DEFAULT_STORY_PATH,
        *,
        mode: AnalysisMode = "no_role",
        role_hints: dict[str, str] | list[str] | str | None = None,
        analysis_cache_path: Path | str | None = None,
        output_path: Path | str | None = None,
        use_cache: bool = True,
        syllable_range: tuple[int, int] = (2, 4),
        top_existing: int = 5,
        top_synthesized: int = 3,
        enable_synthesis: bool = True,
        selection_strategy: SelectionStrategy = "existing_top1",
        filter_mode: str = "phonetic",
        check_prefix: bool = True,
        check_suffix: bool = True,
    ) -> dict[str, Any]:
        """Analyze story (or load cached JSON) and sequentially name all unnamed characters."""
        analysis = self.analyzer.analyze_file(
            story_path=story_path,
            mode=mode,
            role_hints=role_hints,
            cache_path=analysis_cache_path,
            use_cache=use_cache,
        )

        # Seed existing_character_names from all named_characters in the story
        seed_existing_names: list[str] = []
        for nc in analysis.get("named_characters", []):
            nm = _clean_text(nc.get("name"))
            if nm and nm not in seed_existing_names:
                seed_existing_names.append(nm)

        unnamed_list: list[dict[str, Any]] = analysis.get("unnamed_characters", [])

        # Support loading full or partial checkpoint from output_path
        completed_results: list[dict[str, Any]] = []
        running_existing_names = list(seed_existing_names)

        if use_cache and output_path is not None and Path(output_path).exists():
            with Path(output_path).open("r", encoding="utf-8") as f:
                cached_payload = json.load(f)
            if (
                cached_payload.get("mode") == mode
                and cached_payload.get("is_complete") is True
                and len(cached_payload.get("character_results", [])) == len(unnamed_list)
            ):
                cached_payload["loaded_from_cache"] = True
                return cached_payload

            # Partial checkpoint resume if interrupted mid-run
            if cached_payload.get("mode") == mode:
                prior_items = cached_payload.get("character_results", [])
                if 0 < len(prior_items) < len(unnamed_list):
                    completed_results = list(prior_items)
                    running_existing_names = list(
                        prior_items[-1].get("existing_names_after", seed_existing_names)
                    )

        start_idx = len(completed_results)

        for idx in range(start_idx, len(unnamed_list)):
            char_info = unnamed_list[idx]
            existing_before = list(running_existing_names)
            query = _clean_text(char_info.get("rag_search_query"))
            target_gender = char_info.get("gender")
            print(
                f"  [Pipeline:{mode}] Character {idx + 1}/{len(unnamed_list)} "
                f"'{char_info.get('placeholder_label')}' | query=\"{query}\" | existing={existing_before}",
                flush=True,
            )

            naming_res = self.synthesizer.recommend_and_synthesize(
                query=query,
                target_gender=target_gender,
                syllable_range=syllable_range,
                existing_character_names=existing_before,
                top_existing=top_existing,
                top_synthesized=top_synthesized,
                enable_synthesis=enable_synthesis,
                filter_mode=filter_mode,
                check_prefix=check_prefix,
                check_suffix=check_suffix,
            )

            selected_name, selected_source, selected_record = _select_top1_character_name(
                naming_res,
                strategy=selection_strategy,
            )
            if selected_name and selected_name not in running_existing_names:
                running_existing_names.append(selected_name)

            step_entry = {
                "step_index": idx + 1,
                "placeholder_label": char_info.get("placeholder_label"),
                "character_profile": char_info,
                "existing_names_before": existing_before,
                "selected_top1_name": selected_name,
                "selected_top1_source": selected_source,
                "selected_top1_detail": selected_record,
                "existing_names_after": list(running_existing_names),
                "naming_result": naming_res,
            }
            completed_results.append(step_entry)

            # Save intermediate checkpoint JSON after EVERY character step
            is_done = len(completed_results) == len(unnamed_list)
            checkpoint_payload = self._build_pipeline_payload(
                analysis=analysis,
                mode=mode,
                selection_strategy=selection_strategy,
                seed_existing_names=seed_existing_names,
                final_existing_names=running_existing_names,
                character_results=completed_results,
                is_complete=is_done,
                loaded_from_cache=False,
            )
            self._save_json(output_path, checkpoint_payload)

        return self._build_pipeline_payload(
            analysis=analysis,
            mode=mode,
            selection_strategy=selection_strategy,
            seed_existing_names=seed_existing_names,
            final_existing_names=running_existing_names,
            character_results=completed_results,
            is_complete=True,
            loaded_from_cache=False,
        )

    def run_baseline_queries(
        self,
        baseline_cases: list[dict[str, Any]],
        *,
        seed_existing_names: list[str],
        output_path: Path | str | None = None,
        use_cache: bool = True,
        syllable_range: tuple[int, int] = (2, 4),
        top_existing: int = 5,
        top_synthesized: int = 3,
        enable_synthesis: bool = True,
        selection_strategy: SelectionStrategy = "existing_top1",
        filter_mode: str = "phonetic",
        check_prefix: bool = True,
        check_suffix: bool = True,
    ) -> dict[str, Any]:
        """Run sequential naming for baseline single-keyword queries with incremental JSON saving."""
        running_existing = []
        for nm in seed_existing_names:
            c = _clean_text(nm)
            if c and c not in running_existing:
                running_existing.append(c)
        seed_clean = list(running_existing)
        results: list[dict[str, Any]] = []

        if use_cache and output_path is not None and Path(output_path).exists():
            with Path(output_path).open("r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("is_complete") is True
                and len(cached.get("character_results", [])) == len(baseline_cases)
            ):
                cached["loaded_from_cache"] = True
                return cached
            prior_items = cached.get("character_results", [])
            if 0 < len(prior_items) < len(baseline_cases):
                results = list(prior_items)
                running_existing = list(
                    prior_items[-1].get("existing_names_after", seed_clean)
                )

        start_idx = len(results)
        for offset, case in enumerate(baseline_cases[start_idx:], start=start_idx + 1):
            idx = offset
            existing_before = list(running_existing)
            query = _clean_text(case["query"])
            target_gender = case.get("gender")
            print(
                f"  [Baseline] Case {idx}/{len(baseline_cases)} "
                f"'{case.get('placeholder_label')}' | query=\"{query}\" | existing={existing_before}",
                flush=True,
            )

            naming_res = self.synthesizer.recommend_and_synthesize(
                query=query,
                target_gender=target_gender,
                syllable_range=syllable_range,
                existing_character_names=existing_before,
                top_existing=top_existing,
                top_synthesized=top_synthesized,
                enable_synthesis=enable_synthesis,
                filter_mode=filter_mode,
                check_prefix=check_prefix,
                check_suffix=check_suffix,
            )

            selected_name, selected_source, selected_record = _select_top1_character_name(
                naming_res,
                strategy=selection_strategy,
            )
            if selected_name and selected_name not in running_existing:
                running_existing.append(selected_name)

            results.append(
                {
                    "step_index": idx,
                    "char_id": case.get("char_id"),
                    "placeholder_label": case.get("placeholder_label"),
                    "polysemy_group": case.get("polysemy_group"),
                    "baseline_query": query,
                    "target_gender": target_gender,
                    "existing_names_before": existing_before,
                    "selected_top1_name": selected_name,
                    "selected_top1_source": selected_source,
                    "selected_top1_detail": selected_record,
                    "existing_names_after": list(running_existing),
                    "naming_result": naming_res,
                }
            )

            is_done = len(results) == len(baseline_cases)
            payload = {
                "mode": "baseline_single_keyword",
                "is_complete": is_done,
                "loaded_from_cache": False,
                "selection_strategy": selection_strategy,
                "initial_existing_character_names": seed_clean,
                "final_existing_character_names": list(running_existing),
                "total_naming_llm_calls": sum(
                    r["naming_result"].get("llm_calls_used", 0) for r in results
                ),
                "character_results": results,
            }
            self._save_json(output_path, payload)

        return payload

    @staticmethod
    def _build_pipeline_payload(
        *,
        analysis: dict[str, Any],
        mode: str,
        selection_strategy: str,
        seed_existing_names: list[str],
        final_existing_names: list[str],
        character_results: list[dict[str, Any]],
        is_complete: bool,
        loaded_from_cache: bool,
    ) -> dict[str, Any]:
        naming_llm_calls = sum(
            item["naming_result"].get("llm_calls_used", 0) for item in character_results
        )
        analysis_llm_calls = (
            0
            if analysis.get("loaded_from_cache")
            else int(analysis.get("llm_calls_used", 1))
        )
        return {
            "story_title": analysis.get("story_title"),
            "story_path": analysis.get("story_path"),
            "mode": mode,
            "is_complete": is_complete,
            "loaded_from_cache": loaded_from_cache,
            "selection_strategy": selection_strategy,
            "analysis_model_used": analysis.get("model_used"),
            "analysis_loaded_from_cache": bool(analysis.get("loaded_from_cache")),
            "initial_existing_character_names": seed_existing_names,
            "final_existing_character_names": list(final_existing_names),
            "named_characters": analysis.get("named_characters", []),
            "unnamed_characters_count": len(analysis.get("unnamed_characters", [])),
            "analysis_llm_calls_recorded": int(analysis.get("llm_calls_used", 1)),
            "analysis_llm_calls_this_run": analysis_llm_calls,
            "naming_llm_calls_recorded": naming_llm_calls,
            "character_results": character_results,
        }
