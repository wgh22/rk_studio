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
        "用户正在用手指向画面中的一个物体。请只根据原始截图判断被指物体，"
        "不要解释推理过程。"
    ),
    "table_inventory": (
        "你是桌面物品盘点助手。请识别截图中桌面上所有清晰可见、可被手指指向交互的物品，"
        "给出每个物品的简短中文名称和位置框。"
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


def looks_like_api_key(value: str) -> bool:
    return value.startswith("sk-") or value.startswith("sk_")


def build_client(api_key: Optional[str], base_url: str, api_key_env: str) -> Any:
    require_openai_sdk()
    api_key_env = (api_key_env or "").strip()
    direct_key = api_key_env if looks_like_api_key(api_key_env) else None
    resolved_key = (
        api_key
        or direct_key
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

    if scene == "table_inventory":
        output_rule = (
            "只返回 JSON，不要 Markdown。严格使用 schema："
            '{"status": "ok", "summary": string, '
            '"objects": [{"id": string, "name": string, "bbox": [x1,y1,x2,y2], "confidence": number}]}. '
            "name 用简短中文名；bbox 使用 [0,1000] 相对坐标；只框独立物品，不要框整张桌子、手、背景或阴影。"
            "物品不确定时少报，不要编造。"
        )
    else:
        output_rule = (
            "只返回 JSON，不要 Markdown，不要英文长段落。"
            "严格使用 schema："
            '{"summary": string, "intent": string, "target": {"name": string, "bbox": [x1,y1,x2,y2], "confidence": number} | null, '
            '"suggestions": string[]}. '
            "summary 用中文且不超过20字；target.name 用简短中文名；intent 用一句中文短句；"
            "suggestions 最多2条，每条不超过12字。bbox 使用 [0,1000] 相对坐标。"
            "如果看不清被指物体，target 设为 null，summary 写“未识别目标”。"
        )

    parts = [SCENE_PROMPTS[scene]]
    # The C++ side still passes hand_context for future use/logging, but stdin
    # integration intentionally avoids sending landmarks/rays to the VL model.
    if extra_instruction.strip():
        parts.append(f"补充要求：{extra_instruction.strip()}")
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


def call_vl_model(
    client: Any,
    image_path: str,
    model: str,
    prompt: str,
    max_tokens: int = 160,
    temperature: float = 0.0,
) -> str:
    image_suffix = Path(image_path).suffix.lower().replace(".", "") or "jpeg"
    base64_image = encode_image_to_base64(image_path)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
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


def compact_text(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if limit > 0 and len(text) > limit:
        return text[: max(0, limit - 3)].rstrip() + "..."
    return text


def compact_suggestions(values: List[str], max_items: int = 2, limit: int = 12) -> List[str]:
    compacted: List[str] = []
    for value in values:
        item = compact_text(value, limit)
        if item:
            compacted.append(item)
        if len(compacted) >= max_items:
            break
    return compacted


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
                    "name": compact_text(candidate.get("name") or candidate.get("label") or "未知", 12),
                    "bbox": bbox,
                    "confidence": float(candidate.get("confidence") or 0.0),
                }
        if target is None:
            detections = collect_detections(data)
            if detections:
                best = select_detections_for_scene(scene, detections)[0]
                target = {
                    "name": compact_text(best.get("name", "未知"), 12),
                    "bbox": best.get("bbox"),
                    "confidence": float(best.get("confidence") or 0.0),
                }

        summary = compact_text(data.get("summary") or data.get("interaction") or "", 20)
        intent = compact_text(data.get("intent") or "", 28)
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

    suggestions = compact_suggestions(suggestions)

    if not summary:
        summary = f"指向{target['name']}" if target else "未识别目标"
    if not intent and target:
        intent = compact_text(f"查看{target['name']}", 28)

    return {
        "scene": scene,
        "status": status,
        "summary": summary,
        "intent": intent,
        "target": target,
        "suggestions": suggestions,
    }


def normalize_object_map_response(data: Any) -> Dict[str, Any]:
    raw_objects: List[Any] = []
    if isinstance(data, dict):
        for key in ("objects", "items", "detections"):
            if isinstance(data.get(key), list):
                raw_objects = data[key]
                break
    elif isinstance(data, list):
        raw_objects = data

    if not raw_objects:
        raw_objects = collect_detections(data)

    objects: List[Dict[str, Any]] = []
    for index, item in enumerate(raw_objects, start=1):
        if not isinstance(item, dict):
            continue
        bbox = _clamp_bbox(item.get("bbox", []))
        if not bbox:
            continue
        name = compact_text(item.get("name") or item.get("label") or item.get("type") or "物品", 12)
        objects.append(
            {
                "id": compact_text(item.get("id") or f"obj_{index}", 24),
                "name": name or "物品",
                "bbox": bbox,
                "confidence": float(item.get("confidence") or 0.7),
            }
        )

    return {
        "scene": "table_inventory",
        "status": "ok" if objects else "no_objects",
        "summary": f"识别到{len(objects)}个物品" if objects else "未识别物品",
        "objects": objects,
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
    prompt = build_prompt(scene, prompt_extra, None)
    request_max_tokens = max(args.max_tokens, 640) if scene == "table_inventory" else args.max_tokens
    raw_text = call_vl_model(
        client,
        image_path,
        args.model,
        prompt,
        max_tokens=request_max_tokens,
        temperature=args.temperature,
    )
    data = parse_model_json(raw_text)
    normalized = (
        normalize_object_map_response(data)
        if scene == "table_inventory"
        else normalize_model_response(scene, data)
    )
    for field in ("camera_id", "pts_ns", "frame_width", "frame_height"):
        if field in request:
            normalized[field] = request[field]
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
    request_max_tokens = max(args.max_tokens, 640) if args.scene == "table_inventory" else args.max_tokens
    raw_text = timed(
        "call_vl_model",
        call_vl_model,
        client,
        args.image,
        args.model,
        prompt,
        request_max_tokens,
        args.temperature,
    )
    print("Raw model response:")
    print(raw_text)

    data = timed("parse_model_json", parse_model_json, raw_text)
    if args.scene == "table_inventory":
        normalized = timed("normalize_object_map_response", normalize_object_map_response, data)
    else:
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
    parser.add_argument("--model", type=str, default="qwen3.5flash", help="vision model name")
    parser.add_argument("--max-tokens", type=int, default=160, help="maximum generated tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature")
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
