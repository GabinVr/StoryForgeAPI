import argparse
import json
import os
import sys

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv():
        return False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from story_layout_graph import OpenAIStoryLayoutLLM, StoryRequest, run_story_layout_graph


def build_parser():
    parser = argparse.ArgumentParser(description="Run the story layout graph and trace it in LangSmith.")
    parser.add_argument("--image-dir", default="smart_crop/data", help="Directory containing candidate images.")
    parser.add_argument("--text", default="Week-end", help="Main story text.")
    parser.add_argument("--ambiance", default="cinematic calm", help="Requested ambiance.")
    parser.add_argument("--occasion", default="travel", help="Occasion or use case.")
    parser.add_argument("--text-importance", default="medium", help="Text importance: low, medium, high.")
    parser.add_argument("--visual-style", default="editorial outdoor", help="Desired visual style.")
    parser.add_argument("--max-images", type=int, default=4, help="Maximum number of selected images.")
    parser.add_argument("--target-ratio", default="9:16", help="Target story ratio, e.g. 4:5 or 9:16.")
    parser.add_argument("--target-platform", default="instagram", help="Target platform.")
    parser.add_argument("--language", default="fr", help="Prompt language.")
    parser.add_argument("--edit-request", default="", help="Optional post-ranking template edit request.")
    parser.add_argument(
        "--output-dir",
        default="story_layout_graph/previews",
        help="Where generated previews should be written.",
    )
    parser.add_argument("--model", default="gpt-4.1", help="OpenAI model name.")
    return parser


def main():
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()

    request = StoryRequest(
        text=args.text,
        ambiance=args.ambiance,
        occasion=args.occasion,
        text_importance=args.text_importance,
        visual_style=args.visual_style,
        max_images=args.max_images,
        target_ratio=args.target_ratio,
        target_platform=args.target_platform,
        language=args.language,
    )

    result = run_story_layout_graph(
        story_request=request,
        image_directory=args.image_dir,
        llm=OpenAIStoryLayoutLLM(model=args.model),
        output_dir=args.output_dir,
        edit_request=args.edit_request,
    )

    selected_preview = result.selected_preview
    selected_template = result.selected_template
    built_layouts = result.built_layouts

    summary = {
        "selected_template": selected_template.template_id if selected_template else None,
        "selected_preview": selected_preview.preview_path if selected_preview else None,
        "should_render_text": result.should_render_text,
        "display_text": result.display_text,
        "text_decision_reason": result.text_decision_reason,
        "selection_reason": result.selection_reason,
        "layout_evaluation": result.layout_evaluation.__dict__ if result.layout_evaluation else None,
        "built_layouts": [
            {
                "template_id": template.template_id,
                "score": template.score,
                "evaluation": template.evaluation.__dict__ if template.evaluation else None,
            }
            for template in built_layouts
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
