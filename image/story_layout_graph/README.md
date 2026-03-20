# Story Layout Graph

Base LangGraph pour piloter une pipeline de composition de stories:

1. `analyze_story_request`
2. `select_images`
3. `analyze_images_for_layout`
4. `generate_template_candidates`
5. `render_template_preview`
6. `rank_template_candidates`
7. `edit_template`

## Idée d’architecture

Les fonctions déjà existantes dans `curator/` et `smart_crop/` sont utilisées comme outils déterministes:

- sélection/scoring d’images: `curator.loading`, `curator.scoring`
- analyse de layout et zones importantes: `smart_crop.attention`
- crop final: `smart_crop.crop`

Le LLM est réservé aux décisions subjectives:

- compréhension de la demande story
- proposition de templates
- ranking final
- édition guidée par feedback utilisateur

## Utilisation

```python
from story_layout_graph import OpenAIStoryLayoutLLM, StoryRequest, run_story_layout_graph

result = run_story_layout_graph(
    story_request=StoryRequest(
        text="Week-end en montagne",
        ambiance="cinematic calm",
        occasion="travel",
        text_importance="medium",
        visual_style="editorial outdoor",
        max_images=4,
        target_ratio="4:5",
    ),
    image_directory="data_demo",
    llm=OpenAIStoryLayoutLLM(model="gpt-4.1"),
    output_dir="story_layout_graph/previews",
    edit_request="photo principale plus grande",
)

print(result["selected_template"])
print(result["selected_preview"].preview_path)
```

## Notes

- `HeuristicStoryLayoutLLM` sert de fallback local sans provider externe.
- `OpenAIStoryLayoutLLM` utilise l’API OpenAI via `OPENAI_API_KEY` et `gpt-4.1` par defaut.
- Si l’appel OpenAI ou le parsing JSON echoue, le fallback heuristique prend le relai.
- Les previews générées sont des rendus simples Pillow, utiles pour prototyper avant un moteur de rendu plus avancé.

Variables d’environnement minimales:

```bash
OPENAI_API_KEY=sk-...
```
