import asyncio
import io
import os
from dotenv import load_dotenv
from PIL import Image, ImageDraw

from google.genai import types
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import exit_loop

# 1. Wczytanie zmiennych środowiskowych (.env)
load_dotenv()

CANVAS_SIZE = 200
OUTPUT_DIR = "output"
LOG_FILE = "conversation_log.txt"
SUBJECT_PROMPT = (
    "Draw a cozy wooden cabin in the mountains at sunset: include a warm sky gradient "
    "or bands, purple/blue mountain peaks, a glowing sun, pine trees, a brown cabin "
    "with a triangular roof and glowing yellow window, and a winding path in the foreground."
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Globalne płótno 200x200 (białe na starcie)
canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
draw = ImageDraw.Draw(canvas)
painter_tool_batches = 0


def _clamp(val: int) -> int:
    return max(0, min(CANVAS_SIZE - 1, int(val)))


def _get_canvas_png_bytes() -> bytes:
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


# 2. Narzędzia rysujące dla agenta Painter (5 narzędzi)
def fill_background(color: str) -> str:
    """Fills the entire 200x200 canvas with a single solid color (hex like '#87CEEB' or CSS name)."""
    try:
        draw.rectangle([0, 0, CANVAS_SIZE - 1, CANVAS_SIZE - 1], fill=color)
        return f"Filled entire 200x200 background with {color}."
    except ValueError as e:
        return f"Invalid color '{color}': {e}. Use a standard CSS color name or hex code like '#FF5500'."


def draw_rectangle(
    x1: int, y1: int, x2: int, y2: int, fill_color: str, outline_color: str = ""
) -> str:
    """Draws a filled rectangle from top-left (x1, y1) to bottom-right (x2, y2) on the 200x200 canvas."""
    try:
        xa, xb = sorted([_clamp(x1), _clamp(x2)])
        ya, yb = sorted([_clamp(y1), _clamp(y2)])
        outline = outline_color if outline_color else None
        draw.rectangle([xa, ya, xb, yb], fill=fill_color, outline=outline)
        return f"Drew rectangle ({xa},{ya})-({xb},{yb}) with fill={fill_color}, outline={outline}."
    except ValueError as e:
        return f"Error drawing rectangle: {e}"


def draw_ellipse(
    x1: int, y1: int, x2: int, y2: int, fill_color: str, outline_color: str = ""
) -> str:
    """Draws a filled circle or ellipse inside bounding box (x1, y1) to (x2, y2) on the 200x200 canvas."""
    try:
        xa, xb = sorted([_clamp(x1), _clamp(x2)])
        ya, yb = sorted([_clamp(y1), _clamp(y2)])
        outline = outline_color if outline_color else None
        draw.ellipse([xa, ya, xb, yb], fill=fill_color, outline=outline)
        return f"Drew ellipse ({xa},{ya})-({xb},{yb}) with fill={fill_color}, outline={outline}."
    except ValueError as e:
        return f"Error drawing ellipse: {e}"


def draw_polygon(
    points: list[list[int]], fill_color: str, outline_color: str = ""
) -> str:
    """Draws a filled polygon given a list of [x, y] coordinate pairs (e.g. [[10,150], [50,80], [90,150]])."""
    try:
        if len(points) < 3:
            return "Error: Polygon requires at least 3 [x, y] points."
        clamped_pts = [(_clamp(p[0]), _clamp(p[1])) for p in points]
        outline = outline_color if outline_color else None
        draw.polygon(clamped_pts, fill=fill_color, outline=outline)
        return f"Drew polygon with {len(clamped_pts)} vertices, fill={fill_color}, outline={outline}."
    except (ValueError, TypeError, IndexError) as e:
        return f"Error drawing polygon: {e}"


def draw_line(
    x1: int, y1: int, x2: int, y2: int, color: str, width: int = 3
) -> str:
    """Draws a line from (x1, y1) to (x2, y2) with the specified color and pixel width."""
    try:
        xa, ya = _clamp(x1), _clamp(y1)
        xb, yb = _clamp(x2), _clamp(y2)
        w = max(1, min(30, int(width)))
        draw.line([(xa, ya), (xb, yb)], fill=color, width=w)
        return f"Drew line ({xa},{ya})->({xb},{yb}) color={color}, width={w}."
    except ValueError as e:
        return f"Error drawing line: {e}"


# 3. Callbacki ADK: przekazywanie obrazu do modeli oraz zapis rundy
def attach_canvas_image(callback_context, llm_request):
    """Dołącza aktualny obraz PNG na początku tury i zapobiega zapętleniu narzędzi przez Paintera."""
    global painter_tool_batches

    last_parts = llm_request.contents[-1].parts if llm_request.contents else []
    has_func_response = any(
        getattr(p, "function_response", None) is not None for p in last_parts
    )

    if has_func_response:
        # Agent właśnie wykonał narzędzia w tej rundzie — nie wstrzykuj kolejnej wiadomości użytkownika
        if callback_context.agent_name == "Painter":
            painter_tool_batches += 1
            if painter_tool_batches >= 1:
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text="Completed drawing updates for this round. Passing the updated canvas to the Critic for review."
                            )
                        ],
                    )
                )
        return None

    # Początek tury agenta (Painter lub Critic): dołącz aktualny obraz PNG płótna
    png_bytes = _get_canvas_png_bytes()
    image_message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text="Here is the current 200x200 digital canvas image (coordinates: x=0..199 left-to-right, y=0..199 top-to-bottom):"
            ),
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        ],
    )
    llm_request.contents.append(image_message)
    return None


def save_round_snapshot(callback_context):
    """Zapisuje stan płótna po zakończeniu tury agenta Painter jako round_001.png, round_002.png itd."""
    global painter_tool_batches
    painter_tool_batches = 0

    round_num = callback_context.state.get("round", 0) + 1
    callback_context.state["round"] = round_num
    filepath = os.path.join(OUTPUT_DIR, f"round_{round_num:03d}.png")
    canvas.save(filepath, format="PNG")
    print(f"\n[SYSTEM] >>> Zapisano plik rundy: {filepath} (przechodzę do Critic)\n")
    return None


# 4. Konfiguracja modelu Lehmus AI (Gemma 4 31B) przez LiteLLM
lehmus_model = LiteLlm(
    model="openai/jwwqblcgkizlhxjjbkcp",
    api_base="https://api.lehmus-ai.oulu.fi/v1",
    api_key=os.environ["LEHMUS_API_KEY"],
)

# 5. Definicja agentów: Painter i Critic
painter_agent = LlmAgent(
    name="Painter",
    model=lehmus_model,
    description="Digital artist that draws and refines artwork on a 200x200 canvas using drawing tools.",
    instruction=f"""You are an expert digital pixel-art and geometric illustrator working on a 200x200 canvas.
Coordinate system: (0, 0) is top-left, (199, 199) is bottom-right.

Your artistic goal:
{SUBJECT_PROMPT}

Rules for every turn:
1. Inspect the attached current canvas image carefully before drawing.
2. Call a batch of 4 to 12 drawing tools AT ONCE (fill_background, draw_rectangle, draw_ellipse, draw_polygon, draw_line) to make substantial visual progress in this round.
3. Build the scene in layers: background/sky first, then mountains/sun, then ground/trees/cabin, then finer details like window, chimney, smoke, path, and highlights.
4. If the Critic provided feedback in the previous message, directly address every critique and avoid redrawing parts that already look good.""",
    tools=[fill_background, draw_rectangle, draw_ellipse, draw_polygon, draw_line],
    before_model_callback=attach_canvas_image,
    after_agent_callback=save_round_snapshot,
)

critic_agent = LlmAgent(
    name="Critic",
    model=lehmus_model,
    description="Art critic that visually evaluates the 200x200 drawing and decides whether to continue or stop.",
    instruction=f"""You are a constructive, detail-oriented art critic evaluating a 200x200 digital drawing.
The target subject is:
{SUBJECT_PROMPT}

Rules for every turn:
1. Carefully examine the attached 200x200 canvas image visually.
2. Evaluate composition, recognizability of elements, color harmony, layering, and details.
3. Require at least 3-4 rounds of meaningful refinement, but once all requested elements are clearly visible, balanced, and polished (typically around rounds 5-10), call the `exit_loop` tool and explain why the artwork is complete.
4. Otherwise, DO NOT call `exit_loop`. Provide concise, actionable feedback:
   - **What works well:** (specific elements visible in the image)
   - **What needs improvement:** (visual flaws, missing parts, overlapping issues)
   - **Next iteration instructions:** (exact coordinates, shapes, and colors the Painter should draw next)""",
    tools=[exit_loop],
    before_model_callback=attach_canvas_image,
)

# 6. Orkiestracja pętli rund za pomocą wbudowanego LoopAgent (maksymalnie 30 rund)
drawing_loop = LoopAgent(
    name="IterativeDrawingLoop",
    sub_agents=[painter_agent, critic_agent],
    max_iterations=30,
)


async def main():
    if not os.environ.get("LEHMUS_API_KEY"):
        raise RuntimeError("Brak zmiennej LEHMUS_API_KEY w pliku .env!")

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="painter_critic_app",
        user_id="student_user",
    )

    runner = Runner(
        agent=drawing_loop,
        app_name="painter_critic_app",
        session_service=session_service,
    )

    initial_message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=f"Start round 1. Painter, begin creating the artwork on the 200x200 canvas: {SUBJECT_PROMPT}"
            )
        ],
    )

    log_lines = [f"=== SUBJECT PROMPT ===\n{SUBJECT_PROMPT}\n\n=== CONVERSATION LOG ===\n"]

    try:
        async for event in runner.run_async(
            user_id="student_user",
            session_id=session.id,
            new_message=initial_message,
        ):
            author = getattr(event, "author", "system")
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if getattr(part, "text", None):
                        entry = f"[{author}]:\n{part.text}\n{'-' * 60}\n"
                        print(entry)
                        log_lines.append(entry)
                    elif getattr(part, "function_call", None):
                        fc = part.function_call
                        entry = f"[{author} -> TOOL CALL]: {fc.name}({dict(fc.args)})\n"
                        print(entry)
                        log_lines.append(entry)
    finally:
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            f.writelines(log_lines)
        print(f"\nZapisano log rozmowy w '{LOG_FILE}', a obrazy w katalogu '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    asyncio.run(main())