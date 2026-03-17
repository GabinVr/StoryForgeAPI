import json
import os
import base64
from typing import Any, Protocol

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv():
        return False

from story_layout_graph.models import (
    ImageCandidate,
    LayoutZone,
    Slot,
    StoryAnalysis,
    StoryRequest,
    Template,
    TemplateDecision,
    TextOverlayDecision,
)

load_dotenv()


class StoryLayoutLLM(Protocol):
    def analyze_story_request(self, request: StoryRequest) -> StoryAnalysis: ...
    def decide_text_overlay(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template,
        image_candidates: list[ImageCandidate],
        preview_path: str | None = None,
    ) -> TextOverlayDecision: ...
    def choose_template(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        image_candidates: list[ImageCandidate],
        templates: list[Template],
    ) -> TemplateDecision: ...
    def edit_layout(self, template: Template, edit_request: str) -> Template: ...


class HeuristicStoryLayoutLLM:
    def _shorten(self, text: str, max_words: int):
        words = text.replace("\n", " ").split()
        if len(words) <= max_words:
            return " ".join(words).strip()
        return " ".join(words[:max_words]).strip(" ,.;:!?")

    def analyze_story_request(self, request: StoryRequest) -> StoryAnalysis:
        text_importance = request.text_importance.lower().strip() or "medium"
        tone = [value for value in [request.ambiance, request.occasion, request.visual_style] if value]
        tone_keywords = [part.strip().lower() for value in tone for part in value.split()][:8]

        if text_importance in {"high", "forte", "important"}:
            narrative_mode = "text-led"
            preferred = ["editorial", "clean", "text-first"]
            text_density = "high"
        elif text_importance in {"low", "faible"}:
            narrative_mode = "image-led"
            preferred = ["hero", "dynamic", "immersive"]
            text_density = "low"
        else:
            narrative_mode = "balanced"
            preferred = ["editorial", "hero", "balanced"]
            text_density = "medium"

        visual_direction = request.visual_style or request.ambiance or "clean editorial"
        return StoryAnalysis(
            narrative_mode=narrative_mode,
            tone_keywords=tone_keywords,
            visual_direction=visual_direction,
            text_density=text_density,
            preferred_template_tags=preferred,
            rationale=(
                f"Mode={narrative_mode}, direction={visual_direction}, "
                f"occasion={request.occasion or 'generic'}, text_density={text_density}"
            ),
        )

    def _compute_text_overlap_ratio(self, template: Template):
        if not template.slots:
            return 0.0
        main = template.slots[0]
        zone = template.text_zone
        left = max(main.x, zone.x)
        top = max(main.y, zone.y)
        right = min(main.x + main.w, zone.x + zone.w)
        bottom = min(main.y + main.h, zone.y + zone.h)
        if right <= left or bottom <= top:
            return 0.0
        overlap_area = (right - left) * (bottom - top)
        return overlap_area / max(zone.w * zone.h, 1e-8)

    def generate_display_text(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template | None = None,
    ) -> str:
        del template
        line_one = self._shorten(story_request.text, 7).capitalize()
        if not line_one:
            line_one = "Instant choisi"

        mood_source = story_request.ambiance or story_request.visual_style or story_request.occasion
        if mood_source:
            line_two = self._shorten(mood_source.replace("-", " "), 5).capitalize()
        elif story_analysis.tone_keywords:
            line_two = " ".join(story_analysis.tone_keywords[:4]).capitalize()
        else:
            line_two = "Pour aujourd’hui"

        if line_two.lower() == line_one.lower():
            return line_one
        return f"{line_one}\n{line_two}"

    def decide_text_overlay(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template,
        image_candidates: list[ImageCandidate],
        preview_path: str | None = None,
    ) -> TextOverlayDecision:
        del preview_path
        overlap_ratio = self._compute_text_overlap_ratio(template)
        primary_image = image_candidates[0] if image_candidates else None
        should_render = story_request.text_importance.lower() not in {"low", "faible"}
        if primary_image is not None and primary_image.faces_count >= 2 and overlap_ratio >= 0.45:
            should_render = False
        if primary_image is not None and primary_image.crop_flexibility == "low" and overlap_ratio >= 0.35:
            should_render = False
        if "immersive" in template.style_tags and story_request.text_importance.lower() in {"low", "medium", "faible"}:
            should_render = False

        display_text = self.generate_display_text(story_request, story_analysis, template) if should_render else ""
        rationale = (
            "Text overlay disabled to preserve the photo composition."
            if not should_render
            else "Text overlay enabled because the request needs message support and the layout has room for it."
        )
        return TextOverlayDecision(
            should_render_text=should_render,
            display_text=display_text,
            rationale=rationale,
        )

    def choose_template(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        image_candidates: list[ImageCandidate],
        templates: list[Template],
    ) -> TemplateDecision:
        del story_request, image_candidates
        if not templates:
            raise ValueError("No template candidates were provided.")

        preferred = set(story_analysis.preferred_template_tags)
        best_template = None
        best_score = float("-inf")
        for template in templates:
            score = template.score
            score += 1.2 * len(preferred & set(template.style_tags))
            if template.evaluation is not None:
                score += 2.0 * template.evaluation.readability_score
                score += 1.8 * template.evaluation.crop_quality_score
                score += 1.2 * template.evaluation.visual_balance_score
                if template.evaluation.accepted:
                    score += 1.0
            if score > best_score:
                best_score = score
                best_template = template

        return TemplateDecision(
            template_id=best_template.template_id,
            rationale=(
                f"Selected `{best_template.template_id}` with combined heuristic score {best_score:.2f}. "
                f"Preferred tags matched: {sorted(preferred & set(best_template.style_tags)) or ['none']}."
            ),
        )

    def edit_layout(self, template: Template, edit_request: str) -> Template:
        from story_layout_graph.tools import edit_layout

        return edit_layout(template, edit_request)


class OpenAIStoryLayoutLLM:
    def __init__(
        self,
        model: str = "gpt-4.1",
        api_key: str | None = None,
        temperature: float = 0.3,
        fallback_llm: StoryLayoutLLM | None = None,
    ):
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "The `openai` package is required to use OpenAIStoryLayoutLLM. "
                "Install dependencies from requirements.txt first."
            ) from exc

        self.model = model
        self.temperature = temperature
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is missing. Set it in the environment or pass api_key explicitly.")

        client = OpenAI(api_key=self.api_key)
        try:
            from langsmith.wrappers import wrap_openai

            client = wrap_openai(client)
        except ModuleNotFoundError:
            pass

        self.client = client
        self.fallback_llm = fallback_llm or HeuristicStoryLayoutLLM()

    def _strip_code_fences(self, text: str):
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        return stripped

    def _request_json(self, system_prompt: str, payload: dict[str, Any]):
        response = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=json.dumps(payload, ensure_ascii=False, indent=2),
            temperature=self.temperature,
        )
        return json.loads(self._strip_code_fences(response.output_text))

    def _request_json_with_optional_image(self, system_prompt: str, payload: dict[str, Any], preview_path: str | None = None):
        input_content: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": json.dumps(payload, ensure_ascii=False, indent=2),
            }
        ]
        if preview_path and os.path.exists(preview_path):
            with open(preview_path, "rb") as image_file:
                encoded = base64.b64encode(image_file.read()).decode("ascii")
            input_content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{encoded}",
                }
            )

        response = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=[{"role": "user", "content": input_content}],
            temperature=self.temperature,
        )
        return json.loads(self._strip_code_fences(response.output_text))

    def _safe_call(self, method_name: str, *args, **kwargs):
        try:
            impl = getattr(self, f"_impl_{method_name}")
            return impl(*args, **kwargs)
        except Exception as exc:
            print(f"OpenAIStoryLayoutLLM fallback on `{method_name}`: {exc}")
            return getattr(self.fallback_llm, method_name)(*args, **kwargs)

    def _impl_analyze_story_request(self, request: StoryRequest) -> StoryAnalysis:
        data = self._request_json(
            system_prompt=(
                "You analyze a story-layout request for social media. "
                "Return strict JSON with keys: narrative_mode, tone_keywords, visual_direction, "
                "text_density, preferred_template_tags, rationale. "
                "narrative_mode must be text-led, balanced or image-led. "
                "text_density must be low, medium or high."
            ),
            payload={"story_request": request.__dict__},
        )
        return StoryAnalysis(
            narrative_mode=data["narrative_mode"],
            tone_keywords=list(data.get("tone_keywords", [])),
            visual_direction=data["visual_direction"],
            text_density=data["text_density"],
            preferred_template_tags=list(data.get("preferred_template_tags", [])),
            rationale=data["rationale"],
        )

    def analyze_story_request(self, request: StoryRequest) -> StoryAnalysis:
        return self._safe_call("analyze_story_request", request)

    def _impl_generate_display_text(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template | None = None,
    ) -> str:
        payload = {
            "story_request": story_request.__dict__,
            "story_analysis": story_analysis.__dict__,
            "template": {
                "template_id": template.template_id,
                "name": template.name,
                "style_tags": template.style_tags,
                "text_zone": template.text_zone.__dict__,
            }
            if template is not None
            else None,
        }
        data = self._request_json(
            system_prompt=(
                "You write short Instagram-story overlay copy from a user context. "
                "Do not repeat the raw request verbatim. "
                "Return strict JSON with one key `display_text`. "
                "The text must be concise, elegant, and suitable for overlay on an image. "
                "Prefer one or two short lines, no hashtags, no emojis, no quotes."
            ),
            payload=payload,
        )
        return str(data["display_text"]).strip()

    def generate_display_text(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template | None = None,
    ) -> str:
        return self._safe_call("generate_display_text", story_request, story_analysis, template)

    def _impl_decide_text_overlay(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template,
        image_candidates: list[ImageCandidate],
        preview_path: str | None = None,
    ) -> TextOverlayDecision:
        payload = {
            "story_request": story_request.__dict__,
            "story_analysis": story_analysis.__dict__,
            "template": {
                "template_id": template.template_id,
                "name": template.name,
                "style_tags": template.style_tags,
                "text_zone": template.text_zone.__dict__,
                "evaluation": template.evaluation.__dict__ if template.evaluation is not None else None,
            },
            "image_candidates": [
                {
                    "path": image.path,
                    "orientation": image.orientation,
                    "image_type": image.image_type,
                    "faces_count": image.faces_count,
                    "crop_flexibility": image.crop_flexibility,
                    "can_be_primary": image.can_be_primary,
                }
                for image in image_candidates
            ],
        }
        data = self._request_json_with_optional_image(
            system_prompt=(
                "You receive an Instagram-story photo montage preview and its metadata. "
                "Decide whether text should be added on top of the image or not. "
                "Avoid covering critical photo content. "
                "If text is useful, write a short elegant overlay copy adapted from the request, not copied verbatim. "
                "Return strict JSON with keys: should_render_text, display_text, rationale."
            ),
            payload=payload,
            preview_path=preview_path,
        )
        should_render = bool(data["should_render_text"])
        display_text = str(data.get("display_text", "")).strip() if should_render else ""
        return TextOverlayDecision(
            should_render_text=should_render,
            display_text=display_text,
            rationale=str(data.get("rationale", "")).strip(),
        )

    def decide_text_overlay(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        template: Template,
        image_candidates: list[ImageCandidate],
        preview_path: str | None = None,
    ) -> TextOverlayDecision:
        return self._safe_call(
            "decide_text_overlay",
            story_request,
            story_analysis,
            template,
            image_candidates,
            preview_path,
        )

    def _impl_choose_template(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        image_candidates: list[ImageCandidate],
        templates: list[Template],
    ) -> TemplateDecision:
        payload = {
            "story_request": story_request.__dict__,
            "story_analysis": story_analysis.__dict__,
            "image_candidates": [
                {
                    "path": image.path,
                    "orientation": image.orientation,
                    "image_type": image.image_type,
                    "crop_flexibility": image.crop_flexibility,
                    "crop_possible": image.crop_possible,
                    "can_be_primary": image.can_be_primary,
                    "faces_count": image.faces_count,
                    "background_interest_score": image.background_interest_score,
                    "combined_score": image.combined_score,
                }
                for image in image_candidates
            ],
            "templates": [
                {
                    "template_id": template.template_id,
                    "name": template.name,
                    "style_tags": template.style_tags,
                    "score": template.score,
                    "rationale": template.rationale,
                    "text_zone": template.text_zone.__dict__,
                    "evaluation": template.evaluation.__dict__ if template.evaluation is not None else None,
                    "slots": [slot.__dict__ for slot in template.slots],
                }
                for template in templates
            ],
        }
        data = self._request_json(
            system_prompt=(
                "You choose the best story layout candidate. "
                "Prioritize text legibility, image-template fit, crop quality, and context coherence. "
                "Return strict JSON with keys: template_id, rationale."
            ),
            payload=payload,
        )
        return TemplateDecision(
            template_id=data["template_id"],
            rationale=data["rationale"],
        )

    def choose_template(
        self,
        story_request: StoryRequest,
        story_analysis: StoryAnalysis,
        image_candidates: list[ImageCandidate],
        templates: list[Template],
    ) -> TemplateDecision:
        return self._safe_call("choose_template", story_request, story_analysis, image_candidates, templates)

    def _impl_edit_layout(self, template: Template, edit_request: str) -> Template:
        payload = {
            "edit_request": edit_request,
            "template": {
                "template_id": template.template_id,
                "name": template.name,
                "supported_image_counts": template.supported_image_counts,
                "style_tags": template.style_tags,
                "allow_overlap": template.allow_overlap,
                "allow_rotation": template.allow_rotation,
                "text_zone": template.text_zone.__dict__,
                "slots": [slot.__dict__ for slot in template.slots],
            },
        }
        data = self._request_json(
            system_prompt=(
                "You edit a story layout template based on user feedback. "
                "Return strict JSON with one key `template` following the same schema as input. "
                "Keep coordinates normalized between 0 and 1."
            ),
            payload=payload,
        )
        item = data["template"]
        return Template(
            template_id=item["template_id"],
            name=item["name"],
            supported_image_counts=list(item.get("supported_image_counts", template.supported_image_counts)),
            slots=[
                slot if isinstance(slot, Slot) else Slot(**slot)
                for slot in item.get("slots", [slot.__dict__ for slot in template.slots])
            ],
            text_zone=item["text_zone"] if isinstance(item["text_zone"], LayoutZone) else LayoutZone(**item["text_zone"]),
            style_tags=list(item.get("style_tags", template.style_tags)),
            allow_overlap=bool(item.get("allow_overlap", template.allow_overlap)),
            allow_rotation=bool(item.get("allow_rotation", template.allow_rotation)),
            rationale=item.get("rationale", template.rationale),
            score=float(item.get("score", template.score)),
            evaluation=template.evaluation,
        )

    def edit_layout(self, template: Template, edit_request: str) -> Template:
        return self._safe_call("edit_layout", template, edit_request)
