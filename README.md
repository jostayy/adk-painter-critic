# Multi-Agent Drawing System (Google ADK)

This project implements a two-agent system (`Painter` and `Critic`) using Google's Agent Development Kit (ADK). The agents work in turns to draw and improve a 200x200 digital image.

## Subject Prompt

> "Draw a cozy wooden cabin in the mountains at sunset: include a warm sky gradient or bands, purple/blue mountain peaks, a glowing sun, pine trees, a brown cabin with a triangular roof and glowing yellow window, and a winding path in the foreground."

## How to Run

1. Make sure you are connected to the University of Oulu network or VPN (needed for Lehmus AI access).
2. Create and activate a virtual environment (Python 3.11+):

   ```bash
   py -3.12 -m venv .venv
   # Windows PowerShell:
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your API key:

   ```env
   LEHMUS_API_KEY=your_api_key_here
   ```

5. Run the script:

   ```bash
   python main.py
   ```

Each round's image (`round_001.png`, `round_002.png`, etc.) is saved in `output/`, and the full conversation is written to `conversation_log.txt`.

## Design Choices

### Design Pattern
I used ADK's `LoopAgent` (with `max_iterations=30`) running two `LlmAgent` instances: `Painter` and `Critic`.

A loop pattern fits this task because drawing everything accurately in one turn is hard for an LLM. Splitting the work into a generator and an evaluator lets the Painter focus on calling drawing tools, while the Critic looks at the actual image and either gives specific fixes for the next round or calls ADK's built-in `exit_loop` tool when the image is good enough.

To make sure both agents actually see the canvas, I used a `before_model_callback` that converts the current 200x200 Pillow image to PNG bytes and attaches it to the request (`types.Part.from_bytes`). This avoids storing old base64 images in the session history. I also added an `after_agent_callback` on the Painter to save `round_00X.png` after each turn, and a small guard in the callback so the Painter finishes its turn after one batch of tool calls instead of getting stuck in a loop.

### Drawing Tools
The Painter has 5 tools built with Pillow (`PIL.ImageDraw`), all clamping coordinates to `0..199`:

- `fill_background(color)` – fills the whole canvas at once (useful for the base sky).
- `draw_rectangle(x1, y1, x2, y2, fill_color, outline_color)` – used for sky bands, cabin walls, window, and door.
- `draw_ellipse(x1, y1, x2, y2, fill_color, outline_color)` – used for the sun.
- `draw_polygon(points, fill_color, outline_color)` – used for mountains, pine trees, the triangular roof, and the path.
- `draw_line(x1, y1, x2, y2, color, width)` – available for outlines or smaller details.

I chose shape-based tools instead of single-pixel drawing so each round makes visible progress. The Critic only has access to `exit_loop`, so it can stop the run but cannot draw on the canvas itself.

## Output Progression

| Round 1 | Round 2 | Round 3 (Final) |
| :---: | :---: | :---: |
| ![Round 1](output/round_001.png) | ![Round 2](output/round_002.png) | ![Round 3](output/round_003.png) |

## Observations

**What went well:**
- The progression across the 3 rounds is easy to follow. Round 1 sets up the background (sky, sun, mountains, ground), Round 2 adds the cabin, window, trees, and path based on the Critic's feedback, and Round 3 adds the door, widens the bottom of the path, and places two small trees by the cabin.
- The Critic actually used the image input well—it noticed the missing foreground objects in Round 1 and gave concrete coordinates and hex colors that the Painter followed.
- Even with simple shapes on a 200x200 canvas, all parts of the prompt are recognizable.

**What went wrong:**
- In Round 2, the polygon vertices for the path crossed over each other, creating a pinched hourglass shape in the middle. Round 3 widened the bottom part, but a small pinch is still visible above it.
- In Round 3, the Critic asked to tuck two small trees *behind* the cabin. Because Pillow draws directly onto a flat raster image, those triangles ended up covering the bottom corners of the cabin instead.
- The cabin walls and roof use the exact same brown color (`#8B4513`) with no outline, so they blend together, and the door touches the bottom edge of the yellow window.