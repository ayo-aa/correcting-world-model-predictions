"""Export the exterior start frame as a self-contained point picker."""
import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_preview(output, checkpoint_config, task, seed, scene_scheme="legacy", fixture_variant="standard"):
    from PIL import Image
    from praxis.single_arm import ASPECT_TOL, canvas_size
    from nndl_research.collection import PraxisTile
    from nndl_research.environments import TransferEnv
    config = json.loads(Path(checkpoint_config).read_text())
    h, full_width = canvas_size(config)
    video = config["video"]
    tolerance = video.get("aspect_tol", ASPECT_TOL)
    antialias = video.get("antialias", False)
    if type(antialias) is not bool or not 0 <= tolerance < 1:
        raise ValueError("Expected valid checkpoint video.aspect_tol and video.antialias")
    tile = PraxisTile(h, full_width // 2, tolerance, antialias)
    env = TransferEnv(task, seed, render=True, scene_scheme=scene_scheme, fixture_variant=fixture_variant)
    try:
        image = Image.fromarray(tile.image(env.observe()["exterior"]))
        prompt = escape(env.prompt)
    finally:
        env.close()
    buf = BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    markup = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Pre-action target query</title>
<style>body{{font:16px system-ui;margin:2rem;max-width:55rem}}canvas{{width:min(100%,832px);height:auto;cursor:crosshair;display:block}}output{{display:block;margin-top:1rem;font:18px monospace}}</style>
<h1>Pre-action target query</h1><p>{prompt}</p>
<p>Click the designated landmark. Pixel coordinates start at the upper left. X increases to the right and Y increases down the image.</p>
<p>Scene seed {seed}. Scene scheme {escape(scene_scheme)}. Fixture {escape(fixture_variant)}. Exterior tile {image.width} × {image.height} pixels.</p>
<canvas width="{image.width}" height="{image.height}" aria-label="Exterior camera start frame"></canvas>
<output aria-live="polite"></output><script>
const canvas=document.querySelector('canvas'), ctx=canvas.getContext('2d'), frame=new Image();
frame.onload=()=>ctx.drawImage(frame,0,0);
frame.src='data:image/png;base64,{encoded}';
canvas.onclick=event=>{{
 const rect=canvas.getBoundingClientRect();
 const x=Math.min(canvas.width-1,Math.max(0,Math.floor((event.clientX-rect.left)*canvas.width/rect.width)));
 const y=Math.min(canvas.height-1,Math.max(0,Math.floor((event.clientY-rect.top)*canvas.height/rect.height)));
 ctx.drawImage(frame,0,0);ctx.strokeStyle='#ffef00';ctx.beginPath();ctx.arc(x+0.5,y+0.5,4,0,2*Math.PI);ctx.stroke();
 document.querySelector('output').textContent='--query-xy '+x+' '+y;
}};
</script></html>"""
    with Path(output).open("x") as stream:
        stream.write(markup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-config", required=True, type=Path, help="Model checkpoint config.json")
    parser.add_argument("--task", choices=["lift", "push", "drawer"], required=True)
    parser.add_argument("--scene-seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path, help="New HTML file")
    parser.add_argument("--scene-scheme", choices=["legacy","source-v1"], default="legacy")
    parser.add_argument("--fixture-variant", choices=["standard","wide"], default="standard")
    args = parser.parse_args()
    write_preview(args.output, args.checkpoint_config, args.task, args.scene_seed, args.scene_scheme, args.fixture_variant)
    print(f"Saved the pre-action point picker at {args.output}")


if __name__ == "__main__":
    main()
