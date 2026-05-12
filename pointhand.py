import argparse
import base64
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
    ImageDraw = None


SCENE_PROMPTS: Dict[str, str] = {
    "pointing_object": (
        "You analyze pointing-based multimodal interaction on an RK3588 device. "
        "Use both the image and the structured hand context to decide what object "
        "the user is mainly pointing at, what the likely interaction intent is, "
        "and what follow-up suggestions are useful."
    ),
    "gesture_intent": (
        "You analyze hand gesture intent from image evidence plus structured hand context. "
        "Infer the user's likely goal and propose practical interaction suggestions."
    ),
    "lighting_visibility_assessment": (
        "You assess whether scene lighting and visibility are likely to affect visual "
        "interaction quality, and you suggest improvements."
    ),
    "crowd_interaction_safety": (
        "You assess multi-person interaction safety risks in the scene and provide "
        "safe interaction suggestions."
    ),
    "environment_hazard_recognition": (
        "You identify possible environmental hazards visible in the scene and suggest "
        "practical mitigation steps."
    ),
}


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def require_openai_sdk() -> None:
    if OpenAI is None:
        raise RuntimeError("missing Python dependency: openai")


def require_pillow() -> None:
    if Image is None or ImageDraw is None:
        raise RuntimeError("missing Python dependency: pillow")


def build_client(api_key: Optional[str], base_url: str, api_key_env: str) -> Any:
    require_openai_sdk()
    resolved_key = (
        api_key
        or os.getenv(api_key_env)
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if not resolved_key:
        raise ValueError(
            f"missing API key; provide --api-key or set {api_key_env}, "
            "DASHSCOPE_API_KEY, or OPENAI_API_KEY"
        )
    return OpenAI(api_key=resolved_key, base_url=base_url)


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def build_prompt(
    scene: str,
    extra_instruction: str = "",
    hand_context: Optional[Dict[str, Any]] = None,
) -> str:
    if scene not in SCENE_PROMPTS:
        raise ValueError(f"unsupported scene: {scene}")

    output_rule = (
        "Return JSON only. Do not wrap the answer in markdown. "
        "Use this schema exactly: "
        '{"summary": string, "intent": string, "target": {"name": string, "bbox": [x1,y1,x2,y2], "confidence": number} | null, '
        '"suggestions": string[]}. '
        "The bbox must use [0,1000] relative coordinates. "
        "If the pointing target is unclear, set target to null and explain why in summary."
    )

    parts = [SCENE_PROMPTS[scene]]
    if hand_context:
        parts.append("Structured hand context:")
        parts.append(json.dumps(hand_context, ensure_ascii=False, indent=2))
    if extra_instruction.strip():
        parts.append(f"Extra constraint: {extra_instruction.strip()}")
    parts.append(output_rule)
    return "\n\n".join(parts)


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif hasattr(item, "type") and getattr(item, "type", None) == "text":
                parts.append(str(getattr(item, "text", "")))
        return "\n".join(part for part in parts if part)
    return str(content or "")


def call_vl_model(client: Any, image_path: str, model: str, prompt: str) -> str:
    image_suffix = Path(image_path).suffix.lower().replace(".", "") or "jpeg"
    base64_image = encode_image_to_base64(image_path)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/{image_suffix};base64,{base64_image}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    return _message_content_to_text(response.choices[0].message.content)


def extract_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    dict_match = re.search(r"\{[\s\S]*\}", text)
    if dict_match:
        return dict_match.group(0).strip()

    list_match = re.search(r"\[[\s\S]*\]", text)
    if list_match:
        return list_match.group(0).strip()

    raise ValueError("no JSON payload found in model response")


def parse_model_json(raw_text: str) -> Any:
    return json.loads(extract_json_text(raw_text))


def _is_point_sequence(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= 2
        and all(isinstance(v, (int, float)) for v in value[:2])
    )


def _as_point(point_like: Any) -> Optional[Tuple[float, float]]:
    if _is_point_sequence(point_like):
        return float(point_like[0]), float(point_like[1])
    return None


def _clamp_bbox(bbox: Iterable[Any]) -> Optional[List[int]]:
    values = list(bbox)
    if len(values) != 4 or not all(isinstance(v, (int, float)) for v in values):
        return None
    clamped = [max(0, min(1000, int(round(float(v))))) for v in values]
    x1, y1, x2, y2 = clamped
    if x2 <= x1 or y2 <= y1:
        return None
    return clamped


def _is_valid_bbox(bbox: Any) -> bool:
    return _clamp_bbox(bbox) is not None


def collect_detections(data: Any) -> List[Dict[str, Any]]:
    detections: List[Dict[str, Any]] = []

    def maybe_add(item: Any, parent_key: str = "") -> None:
        if not isinstance(item, dict):
            return

        bbox = _clamp_bbox(item.get("bbox", []))
        if bbox:
            detections.append(
                {
                    "name": item.get("name") or item.get("type") or item.get("label") or parent_key or "unknown",
                    "bbox": bbox,
                    "confidence": float(item.get("confidence") or 0.0),
                }
            )

        for key, value in item.items():
            if isinstance(value, dict):
                maybe_add(value, key)
            elif isinstance(value, list):
                for sub_item in value:
                    if isinstance(sub_item, dict):
                        maybe_add(sub_item, key)

    if isinstance(data, dict):
        maybe_add(data)
    elif isinstance(data, list):
        for item in data:
            maybe_add(item)

    return detections


def select_detections_for_scene(scene: str, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if scene != "pointing_object" or not detections:
        return detections
    best = max(detections, key=lambda det: float(det.get("confidence") or 0.0))
    return [best]


def draw_detections(image_path: str, detections: List[Dict[str, Any]], output_image: str) -> None:
    require_pillow()
    if not detections:
        print("No bbox detections were available for visualization.")
        return

    with Image.open(image_path) as img:
        width, height = img.size
        draw = ImageDraw.Draw(img)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            px1 = x1 * width / 1000.0
            py1 = y1 * height / 1000.0
            px2 = x2 * width / 1000.0
            py2 = y2 * height / 1000.0
            draw.rectangle([px1, py1, px2, py2], outline="red", width=4)
            label = det.get("name", "unknown")
            confidence = det.get("confidence")
            if isinstance(confidence, (int, float)):
                label = f"{label} ({confidence:.2f})"
            draw.text((px1 + 4, max(py1 - 18, 4)), label, fill="red")

        img.save(output_image)
    print(f"Visualization saved to: {output_image}")


def _scale_point(
    point: Tuple[float, float],
    width: int,
    height: int,
    frame_width: int,
    frame_height: int,
) -> Tuple[float, float]:
    if frame_width > 0 and frame_height > 0:
        return point[0] * width / frame_width, point[1] * height / frame_height
    return point


def _draw_pointing_ray(
    draw: Any,
    hand_context: Dict[str, Any],
    width: int,
    height: int,
    frame_width: int,
    frame_height: int,
    scaled_points: List[Tuple[float, float]],
) -> None:
    raw_ray = hand_context.get("pointing_ray")
    if isinstance(raw_ray, list) and len(raw_ray) >= 2:
        ray_start = _as_point(raw_ray[0])
        ray_tip = _as_point(raw_ray[1])
        if ray_start and ray_tip:
            start = _scale_point(ray_start, width, height, frame_width, frame_height)
            tip = _scale_point(ray_tip, width, height, frame_width, frame_height)
            raw_vector = hand_context.get("pointing_vector")
            vector = _as_point(raw_vector)
            if vector is None:
                vector = (tip[0] - start[0], tip[1] - start[1])
            else:
                vector = _scale_point(vector, width, height, frame_width, frame_height)
            norm = math.hypot(vector[0], vector[1]) or 1.0
            ray_scale = max(width, height) * 0.35 / norm
            ray_end = (tip[0] + vector[0] * ray_scale, tip[1] + vector[1] * ray_scale)
            draw.line([start, tip], fill="lime", width=5)
            draw.line([tip, ray_end], fill="red", width=4)
            return

    if len(scaled_points) >= 9:
        index_mcp = scaled_points[5]
        index_tip = scaled_points[8]
        dx = index_tip[0] - index_mcp[0]
        dy = index_tip[1] - index_mcp[1]
        norm = math.hypot(dx, dy) or 1.0
        ray_scale = max(width, height) * 0.35 / norm
        ray_end = (index_tip[0] + dx * ray_scale, index_tip[1] + dy * ray_scale)
        draw.line([index_mcp, index_tip], fill="lime", width=5)
        draw.line([index_tip, ray_end], fill="red", width=4)


def annotate_pointing_frame(image_path: str, hand_context: Optional[Dict[str, Any]]) -> str:
    require_pillow()
    if not hand_context:
        return image_path

    roi = hand_context.get("roi")
    landmarks = hand_context.get("landmarks")
    if not _is_valid_bbox(roi) and not isinstance(landmarks, list):
        return image_path

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        width, height = img.size
        frame_width = int(hand_context.get("frame_width", width) or width)
        frame_height = int(hand_context.get("frame_height", height) or height)
        draw = ImageDraw.Draw(img)

        bbox = _clamp_bbox(roi) if roi is not None else None
        if bbox:
            x1, y1, x2, y2 = bbox
            draw.rectangle(
                [
                    x1 * width / frame_width,
                    y1 * height / frame_height,
                    x2 * width / frame_width,
                    y2 * height / frame_height,
                ],
                outline="orange",
                width=4,
            )

        scaled_points: List[Tuple[float, float]] = []
        if isinstance(landmarks, list):
            for raw_point in landmarks:
                point = _as_point(raw_point)
                if point is None:
                    continue
                scaled = _scale_point(point, width, height, frame_width, frame_height)
                scaled_points.append(scaled)
                draw.ellipse((scaled[0] - 2, scaled[1] - 2, scaled[0] + 2, scaled[1] + 2), fill="cyan")

        _draw_pointing_ray(draw, hand_context, width, height, frame_width, frame_height, scaled_points)
        img.save(image_path)
    return image_path


def normalize_model_response(scene: str, data: Any) -> Dict[str, Any]:
    target: Optional[Dict[str, Any]] = None
    status = "no_target"
    summary = ""
    intent = ""
    suggestions: List[str] = []

    if isinstance(data, dict):
        candidate = data.get("target") or data.get("pointing_target")
        if isinstance(candidate, dict):
            bbox = _clamp_bbox(candidate.get("bbox", []))
            if bbox:
                target = {
                    "name": str(candidate.get("name") or candidate.get("label") or "unknown"),
                    "bbox": bbox,
                    "confidence": float(candidate.get("confidence") or 0.0),
                }
        if target is None:
            detections = collect_detections(data)
            if detections:
                best = select_detections_for_scene(scene, detections)[0]
                target = {
                    "name": best.get("name", "unknown"),
                    "bbox": best.get("bbox"),
                    "confidence": float(best.get("confidence") or 0.0),
                }

        summary = str(data.get("summary") or data.get("interaction") or "").strip()
        intent = str(data.get("intent") or "").strip()
        status = str(data.get("status") or "").strip() or status
        if isinstance(data.get("suggestions"), list):
            suggestions = [str(item).strip() for item in data["suggestions"] if str(item).strip()]
        elif isinstance(data.get("optimization_tips"), list):
            suggestions = [str(item).strip() for item in data["optimization_tips"] if str(item).strip()]
        elif isinstance(data.get("safe_interaction_strategy"), list):
            suggestions = [str(item).strip() for item in data["safe_interaction_strategy"] if str(item).strip()]
        elif isinstance(data.get("emergency_actions"), list):
            suggestions = [str(item).strip() for item in data["emergency_actions"] if str(item).strip()]

    if target:
        status = "ok" if status in ("", "no_target") else status
    elif status == "ok":
        status = "no_target"

    if not summary:
        summary = f"Primary pointing target appears to be {target['name']}." if target else "No confident pointing target was identified."
    if not intent and target:
        intent = f"Inspect or reference {target['name']}."

    return {
        "scene": scene,
        "status": status,
        "summary": summary,
        "intent": intent,
        "target": target,
        "suggestions": suggestions,
    }


def run_stdin_mode(args: argparse.Namespace) -> None:
    raw_request = sys.stdin.read()
    if not raw_request.strip():
        raise ValueError("stdin JSON is empty")

    request = json.loads(raw_request)
    scene = str(request.get("scene") or args.scene)
    image_path = str(request.get("image_path") or "")
    prompt_extra = str(request.get("prompt_extra") or "")
    hand_context = request.get("hand_context")
    if not image_path:
        raise ValueError("stdin JSON is missing image_path")
    if not Path(image_path).exists():
        raise ValueError(f"image does not exist: {image_path}")

    client = build_client(args.api_key, args.base_url, args.api_key_env)
    request_image_path = (
        annotate_pointing_frame(image_path, hand_context)
        if scene == "pointing_object" and isinstance(hand_context, dict)
        else image_path
    )
    prompt = build_prompt(scene, prompt_extra, hand_context if isinstance(hand_context, dict) else None)
    raw_text = call_vl_model(client, request_image_path, args.model, prompt)
    data = parse_model_json(raw_text)
    normalized = normalize_model_response(scene, data)
    sys.stdout.write(json.dumps(normalized, ensure_ascii=False))


def run_cli_mode(args: argparse.Namespace) -> None:
    timings: Dict[str, float] = {}

    def timed(name: str, fn, *fn_args, **fn_kwargs):
        start = time.perf_counter()
        result = fn(*fn_args, **fn_kwargs)
        timings[name] = (time.perf_counter() - start) * 1000.0
        return result

    if args.list_prompts:
        print("Available scene prompts:")
        for scene_name, prompt in SCENE_PROMPTS.items():
            print(f"\n[{scene_name}]\n{prompt}")
        return

    if not args.image:
        raise ValueError("provide --image for CLI mode, or use --stdin-json for integration mode")
    if args.scene not in SCENE_PROMPTS:
        raise ValueError(f"unsupported scene: {args.scene}")

    client = timed("build_client", build_client, args.api_key, args.base_url, args.api_key_env)
    prompt = timed("build_prompt", build_prompt, args.scene, args.prompt_extra, None)
    raw_text = timed("call_vl_model", call_vl_model, client, args.image, args.model, prompt)
    print("Raw model response:")
    print(raw_text)

    data = timed("parse_model_json", parse_model_json, raw_text)
    normalized = timed("normalize_model_response", normalize_model_response, args.scene, data)
    print("\nNormalized response:")
    print(json.dumps(normalized, ensure_ascii=False, indent=2))

    if args.output_json:
        save_start = time.perf_counter()
        with open(args.output_json, "w", encoding="utf-8") as file:
            json.dump(normalized, file, ensure_ascii=False, indent=2)
        timings["save_json"] = (time.perf_counter() - save_start) * 1000.0
        print(f"JSON result saved to: {args.output_json}")

    if not args.no_draw:
        detections: List[Dict[str, Any]]
        if normalized.get("target"):
            detections = [normalized["target"]]
        else:
            detections = timed("collect_detections", collect_detections, data)
            detections = timed("select_detections_for_scene", select_detections_for_scene, args.scene, detections)
        timed("draw_detections", draw_detections, args.image, detections, args.output_image)

    if args.profile:
        print("\nStage timing (ms):")
        for name, ms in sorted(timings.items(), key=lambda item: item[1], reverse=True):
            print(f"- {name}: {ms:.2f}")
        print(f"- total: {sum(timings.values()):.2f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pointing-aware multimodal interaction helper for rk_studio."
    )
    parser.add_argument("--image", type=str, default="", help="input image path for CLI mode")
    parser.add_argument("--scene", type=str, default="pointing_object", choices=sorted(SCENE_PROMPTS.keys()))
    parser.add_argument("--prompt-extra", type=str, default="", help="extra prompt constraint")
    parser.add_argument("--model", type=str, default="qwen3-vl-flash", help="vision model name")
    parser.add_argument("--api-key", type=str, default=None, help="explicit API key override")
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="DASHSCOPE_API_KEY",
        help="preferred environment variable for the API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument("--output-image", type=str, default="result_output.jpg", help="output image path")
    parser.add_argument("--output-json", type=str, default="result_output.json", help="output JSON path")
    parser.add_argument("--no-draw", action="store_true", help="skip drawing bbox output")
    parser.add_argument("--list-prompts", action="store_true", help="print built-in scene prompts")
    parser.add_argument("--profile", action="store_true", help="print stage timing in CLI mode")
    parser.add_argument(
        "--stdin-json",
        action="store_true",
        help="read request JSON from stdin and write normalized JSON to stdout only",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    parsed_args = parser.parse_args()
    try:
        if parsed_args.stdin_json:
            run_stdin_mode(parsed_args)
        else:
            run_cli_mode(parsed_args)
    except Exception as exc:  # pylint: disable=broad-except
        if parsed_args.stdin_json:
            eprint(f"pointhand error: {exc}")
            sys.exit(1)
        raise
