#!/usr/bin/env python3
"""Automated daily commute podcast generator (Chinese psychology + English essay)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import email.utils
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

BASE_DIR = Path(__file__).resolve().parent
EPISODES_DIR = BASE_DIR / "episodes"
METADATA_PATH = EPISODES_DIR / "metadata.json"
FEED_PATH = BASE_DIR / "feed.xml"

try:
    BEIJING_TZ: dt.tzinfo = ZoneInfo("Asia/Shanghai")
except ZoneInfoNotFoundError:
    BEIJING_TZ = dt.timezone(dt.timedelta(hours=8), name="CST")

GITHUB_OWNER = os.getenv("GITHUB_REPOSITORY_OWNER") or "yaun-88"
GITHUB_REPO = os.getenv("GITHUB_REPO_NAME") or "commute-podcast"
SITE_BASE_URL = f"https://{GITHUB_OWNER}.github.io/{GITHUB_REPO}"
FEED_URL = f"{SITE_BASE_URL}/feed.xml"
COVER_URL = f"{SITE_BASE_URL}/cover.png"

PODCAST_TITLE = "每日通勤播客 · 心理与英文"
PODCAST_AUTHOR = "每日通勤播客"
PODCAST_DESCRIPTION = (
    "每天北京时间 08:00 自动生成的 10 分钟通勤播客（适配 12 分钟车程）。"
    "上半段为中文实用心理学（轮换行为激活、人际边界、决策偏差与情绪管理），"
    "下半段为英文短文与核心词汇释义。"
)

ZH_VOICE = os.getenv("ZH_VOICE", "zh-CN-YunxiNeural")
EN_VOICE = os.getenv("EN_VOICE", "en-US-AndrewNeural")

MAX_DURATION_SEC = 595.0  # Keep strictly under 10 minutes (600s)
MAX_ATEMPO = 1.15

THEMES: list[dict[str, str]] = [
    {
        "name": "行为激活与拖延",
        "focus": "微行动、降低启动阻力、任务拆解、行为先于动机、环境设计、开始五分钟法则",
    },
    {
        "name": "人际洞察与社交能量边界",
        "focus": "课题分离、清晰表达边界、倾听与共情分寸、职场高效沟通、社交精力恢复",
    },
    {
        "name": "决策与认知偏差",
        "focus": "沉没成本、框架效应、可得性偏差、幸存者偏差、可逆与不可逆决策、概率思维",
    },
    {
        "name": "情绪管理与价值观行动",
        "focus": "情绪颗粒度、认知重评、ACT 接纳与价值导向行动、注意力重置、稳定内在节奏",
    },
]

DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

GEMINI_TIMEOUT_SEC = 95
TTS_SEGMENT_TIMEOUT_SEC = 45
FFMPEG_TIMEOUT_SEC = 90


def log(message: str, err: bool = False) -> None:
    stamp = dt.datetime.now(tz=BEIJING_TZ).strftime("%H:%M:%S")
    stream = sys.stderr if err else sys.stdout
    print(f"[{stamp}] {message}", file=stream, flush=True)


def get_model_chain() -> list[str]:
    custom = (os.getenv("GEMINI_MODEL") or "").strip()
    chain = [custom] if custom else []
    for model in DEFAULT_GEMINI_MODELS:
        if model not in chain:
            chain.append(model)
    return chain


def get_theme_for_date(target_date: dt.date) -> dict[str, str]:
    return THEMES[target_date.toordinal() % len(THEMES)]


def load_metadata() -> dict[str, dict[str, Any]]:
    if not METADATA_PATH.exists():
        return {}
    try:
        raw = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception as exc:
        log(f"[warn] Failed to read metadata.json: {exc}", err=True)
        return {}


def save_metadata(metadata: dict[str, dict[str, Any]]) -> None:
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sanitize_spoken_text(text: str) -> str:
    """Strip residual Markdown symbols and stage directions for natural TTS."""
    cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"【[^】]*(?:停顿|音乐|转场|片头|片尾|音效|笑声)[^】]*】", " ", cleaned)
    cleaned = re.sub(r"^\s*#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•]+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*(?:主持人|主播|旁白|Host|Narrator)\s*[:：]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = cleaned.replace("*", "").replace("#", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError(f"Gemini output did not contain valid JSON: {text[:300]}")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Gemini JSON output must be an object.")
    return parsed


def build_prompt(target_date: dt.date, theme: dict[str, str], metadata: dict[str, dict[str, Any]]) -> str:
    recent_keys = sorted(metadata.keys(), reverse=True)[:12]
    recent_lines: list[str] = []
    for key in recent_keys:
        entry = metadata.get(key) or {}
        t = entry.get("title", "")
        et = entry.get("en_title", "")
        if t or et:
            recent_lines.append(f"- {key}: {t} | EN: {et}")
    recent_block = "\n".join(recent_lines) if recent_lines else "（暂无历史期数）"

    return f"""你是一位温和、理性、接地气的中文心理学播客主播与英语短文作者。
请为 {target_date.isoformat()} 的《每日通勤播客 · 心理与英文》生成一期完整口播脚本。
本播客适配 12 分钟日常开车通勤，合成后的音频总时长必须控制在 10 分钟以内（目标约 9 到 9.5 分钟）。

【今日轮换主题】
方向：{theme["name"]}
参考切入点：{theme["focus"]}

【近期已播期数（请避开重复角度和案例）】
{recent_block}

【严格内容要求】
1. 上半段：中文心理学播客（目标 6.5–7 分钟）
   - 字数严格控制在 1450 到 1650 个中文字符之间（绝对不要超过 1750 字）。
   - 语气像懂心理学的朋友在副驾温和聊实用洞察：自然开场（带上今日日期问候）、1 个具体日常/职场场景、清晰的心理学机制解释、2 到 3 个立即可落地的微做法。
   - **少讲焦虑与恐惧**：不要制造恐慌或沉重情绪，也不要空泛鸡汤，重点放在清晰感、行动感与掌控感。
   - 纯口播自然段文本：严禁任何 Markdown 符号（如 **、#、-、*）、严禁舞台提示或标签（如 [停顿]、主持人：、音乐：）。

2. 下半段：英文短文 + 核心词汇（目标 2.5–3 分钟）
   - `en_topic_intro_zh`：1 到 2 句简短中文过渡语，引出英文短文话题（自然衔接上半段或日常成长观察）。
   - `en_essay_title`：简短自然的英文标题（3–7 词）。
   - `en_essay_script`：英文短文正文，严格控制在 **240 到 300 个英文单词**，用词地道自然、句式清晰适合开车盲听，主题积极务实、有小故事或洞察。纯口播文本，不含 Markdown。
   - `vocab_items`：精选 **3 到 4 个**短文里的核心词汇或短语，每条含 `term`（英文原词/短语）与 `meaning_zh`（简短中文释义 + 一句极简用法提示，控制在 25 字以内）。
   - `closing_zh`：1 到 2 句简短温和的中文收尾语，祝听众一路顺利、今天一切从容。

3. 输出格式
   只输出一个合法 JSON 对象，字段如下（不要包含额外说明文字）：
{{
  "episode_title": "10到22字吸引人且不浮夸的中文标题（可点出心理主题）",
  "summary": "60到110字本期简介，说明上半段心理话题与下半段英文短文标题",
  "zh_podcast_script": "1450到1650字纯口播中文心理学脚本",
  "en_topic_intro_zh": "1到2句中文过渡语",
  "en_essay_title": "Short English Title",
  "en_essay_script": "240 to 300 words pure spoken English essay",
  "vocab_items": [
    {{"term": "word or phrase", "meaning_zh": "简短中文释义及用法提示"}}
  ],
  "closing_zh": "1到2句中文收尾语"
}}
"""


def _run_with_timeout(fn: Any, timeout_sec: int, label: str) -> Any:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_sec)
    except FuturesTimeoutError as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"{label} timed out after {timeout_sec}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=False)


def discover_fallback_models(client: Any, already_tried: set[str]) -> list[str]:
    """Query the account's available models and pick up to 4 untried Gemini text models."""
    excluded = (
        "embedding",
        "imagen",
        "veo",
        "aqa",
        "tts",
        "audio",
        "robotics",
        "computer-use",
        "live",
        "native-audio",
        "image",
    )
    candidates: list[str] = []
    try:
        models = _run_with_timeout(lambda: list(client.models.list()), 30, "client.models.list()")
        for model in models:
            raw_name = str(getattr(model, "name", "") or "")
            name = raw_name.removeprefix("models/").strip()
            low = name.lower()
            if not name or name in already_tried or "gemini" not in low:
                continue
            if any(tok in low for tok in excluded):
                continue
            actions = (
                getattr(model, "supported_actions", None)
                or getattr(model, "supported_generation_methods", None)
                or []
            )
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue
            candidates.append(name)
    except Exception as exc:
        log(f"[warn] Could not list Gemini models for fallback: {exc}", err=True)
        return []

    def sort_key(model_name: str) -> tuple[int, str]:
        low = model_name.lower()
        if "flash-lite" in low or "lite" in low:
            rank = 0
        elif "flash" in low:
            rank = 1
        elif "hydrogen" in low:
            rank = 2
        else:
            rank = 3
        return (rank, model_name)

    candidates.sort(key=lambda n: (sort_key(n)[0], [-ord(c) for c in n]))
    return candidates[:4]


def _extract_interaction_text(response: Any) -> str:
    direct = getattr(response, "output_text", None)
    if isinstance(direct, str) and direct.strip():
        return direct
    outputs = getattr(response, "outputs", None) or []
    parts: list[str] = []
    for item in outputs:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n".join(parts)


def generate_script(target_date: dt.date, theme: dict[str, str], metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    from google import genai
    from google.genai import types

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=90_000),
        )
    except Exception:
        client = genai.Client(api_key=api_key)
    prompt = build_prompt(target_date, theme, metadata)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.8,
    )

    required = [
        "episode_title",
        "summary",
        "zh_podcast_script",
        "en_topic_intro_zh",
        "en_essay_title",
        "en_essay_script",
        "vocab_items",
        "closing_zh",
    ]

    def try_model(model_name: str) -> dict[str, Any]:
        gc_err: Exception | None = None
        try:
            t0 = time.monotonic()
            log(f"[gemini] Generating script with generate_content: {model_name}")
            response = _run_with_timeout(
                lambda: client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                ),
                GEMINI_TIMEOUT_SEC,
                f"generate_content({model_name})",
            )
            log(f"[gemini] generate_content({model_name}) returned in {time.monotonic() - t0:.1f}s")
            text = getattr(response, "text", None) or ""
            if not text.strip():
                raise ValueError(f"Empty response from model {model_name}")
            candidate = extract_json_object(text)
            missing = [k for k in required if not candidate.get(k)]
            if missing:
                raise ValueError(f"Missing fields from {model_name}: {missing}")
            return candidate
        except Exception as exc:
            gc_err = exc
            log(f"[warn] generate_content failed for {model_name}: {exc}", err=True)

        if hasattr(client, "interactions"):
            t0 = time.monotonic()
            log(f"[gemini] Trying interactions API fallback: {model_name}")
            response = _run_with_timeout(
                lambda: client.interactions.create(
                    model=model_name,
                    input=prompt,
                ),
                GEMINI_TIMEOUT_SEC,
                f"interactions.create({model_name})",
            )
            log(f"[gemini] interactions.create({model_name}) returned in {time.monotonic() - t0:.1f}s")
            text = _extract_interaction_text(response)
            if not text.strip():
                raise ValueError(f"Empty interactions response from model {model_name}")
            candidate = extract_json_object(text)
            missing = [k for k in required if not candidate.get(k)]
            if missing:
                raise ValueError(f"Missing fields from interactions {model_name}: {missing}")
            return candidate
        raise gc_err  # type: ignore[misc]

    last_err: Exception | None = None
    data: dict[str, Any] | None = None
    tried: set[str] = set()

    for model_name in get_model_chain():
        tried.add(model_name)
        try:
            data = try_model(model_name)
            break
        except Exception as exc:
            last_err = exc
            log(f"[warn] Model {model_name} failed: {exc}", err=True)

    if data is None:
        fallback_models = discover_fallback_models(client, tried)
        if fallback_models:
            log(f"[gemini] Trying discovered fallback models: {fallback_models}")
        for model_name in fallback_models:
            tried.add(model_name)
            try:
                data = try_model(model_name)
                break
            except Exception as exc:
                last_err = exc
                log(f"[warn] Fallback model {model_name} failed: {exc}", err=True)

    if data is None:
        raise RuntimeError(f"All Gemini models failed (tried {sorted(tried)}). Last error: {last_err}")

    vocab_clean: list[dict[str, str]] = []
    for item in data.get("vocab_items", [])[:4]:
        if isinstance(item, dict):
            term = sanitize_spoken_text(item.get("term", ""))
            meaning = sanitize_spoken_text(item.get("meaning_zh", ""))
            if term and meaning:
                vocab_clean.append({"term": term, "meaning_zh": meaning})

    if not vocab_clean:
        raise ValueError("Gemini output contained no valid vocab_items.")

    cleaned = {
        "episode_title": sanitize_spoken_text(data["episode_title"]),
        "summary": sanitize_spoken_text(data["summary"]),
        "zh_podcast_script": sanitize_spoken_text(data["zh_podcast_script"]),
        "en_topic_intro_zh": sanitize_spoken_text(data["en_topic_intro_zh"]),
        "en_essay_title": sanitize_spoken_text(data["en_essay_title"]),
        "en_essay_script": sanitize_spoken_text(data["en_essay_script"]),
        "vocab_items": vocab_clean,
        "closing_zh": sanitize_spoken_text(data["closing_zh"]),
    }

    zh_chars = len(re.sub(r"\s+", "", cleaned["zh_podcast_script"]))
    en_words = len(cleaned["en_essay_script"].split())
    log(f"[script] zh_chars={zh_chars}, en_words={en_words}, vocab={len(vocab_clean)}")
    return cleaned


def ensure_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg.")
    return ffmpeg_path


def run_cmd(cmd: list[str], timeout_sec: int = FFMPEG_TIMEOUT_SEC) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_sec)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-800:]}")


async def synthesize_clip(text: str, voice: str, out_path: Path, retries: int = 3, label: str = "") -> None:
    import edge_tts

    tag = f"{label} " if label else ""
    for attempt in range(1, retries + 1):
        t0 = time.monotonic()
        try:
            communicate = edge_tts.Communicate(text=text, voice=voice)
            await asyncio.wait_for(communicate.save(str(out_path)), timeout=TTS_SEGMENT_TIMEOUT_SEC)
            if out_path.exists() and out_path.stat().st_size > 128:
                log(f"[tts] {tag}({voice}, {len(text)} chars) -> {out_path.stat().st_size}B in {time.monotonic() - t0:.1f}s")
                return
            raise RuntimeError(f"Synthesized file too small: {out_path}")
        except Exception as exc:
            if attempt == retries:
                raise
            wait_sec = 2**attempt
            log(
                f"[warn] edge-tts {tag}attempt {attempt}/{retries} failed ({voice}): {exc}; retrying in {wait_sec}s",
                err=True,
            )
            await asyncio.sleep(wait_sec)


def create_silence_mp3(ffmpeg_path: str, duration_sec: float, out_path: Path) -> None:
    run_cmd(
        [
            ffmpeg_path,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=24000:cl=mono",
            "-t",
            f"{duration_sec:.2f}",
            "-c:a",
            "libmp3lame",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-b:a",
            "64k",
            str(out_path),
        ]
    )


def get_mp3_duration(mp3_path: Path) -> float:
    try:
        from mutagen.mp3 import MP3

        return float(MP3(str(mp3_path)).info.length)
    except Exception:
        pass

    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path:
        proc = subprocess.run(
            [
                ffprobe_path,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp3_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip())
    return 0.0


async def build_episode_audio(script: dict[str, Any], output_mp3: Path) -> float:
    ffmpeg_path = ensure_ffmpeg()
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)

    segments: list[tuple[str, str]] = [
        ("speech_zh", script["zh_podcast_script"]),
        ("silence", "1.5"),
        ("speech_zh", script["en_topic_intro_zh"]),
        ("silence", "0.8"),
        ("speech_en", f"{script['en_essay_title']}. {script['en_essay_script']}"),
        ("silence", "1.0"),
        ("speech_zh", "下面快速回顾几个核心词汇。"),
    ]
    for item in script["vocab_items"]:
        segments.append(("speech_en", item["term"]))
        segments.append(("silence", "0.4"))
        segments.append(("speech_zh", item["meaning_zh"]))
        segments.append(("silence", "0.6"))
    segments.append(("speech_zh", script["closing_zh"]))

    with tempfile.TemporaryDirectory(prefix="commute_podcast_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        clip_paths: list[Path] = []

        total_segs = len(segments)
        for idx, (kind, payload) in enumerate(segments, start=1):
            clip_path = tmp_dir / f"seg_{idx:03d}.mp3"
            seg_label = f"seg {idx}/{total_segs}"
            if kind == "silence":
                create_silence_mp3(ffmpeg_path, float(payload), clip_path)
            elif kind == "speech_zh":
                await synthesize_clip(payload, ZH_VOICE, clip_path, label=seg_label)
            elif kind == "speech_en":
                await synthesize_clip(payload, EN_VOICE, clip_path, label=seg_label)
            clip_paths.append(clip_path)

        # Normalize all segments to identical CBR format before concatenating
        norm_paths: list[Path] = []
        for idx, src in enumerate(clip_paths, start=1):
            norm_path = tmp_dir / f"norm_{idx:03d}.mp3"
            run_cmd(
                [
                    ffmpeg_path,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-c:a",
                    "libmp3lame",
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-b:a",
                    "64k",
                    str(norm_path),
                ]
            )
            norm_paths.append(norm_path)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in norm_paths) + "\n",
            encoding="utf-8",
        )

        merged_path = tmp_dir / "merged.mp3"
        run_cmd(
            [
                ffmpeg_path,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:a",
                "libmp3lame",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-b:a",
                "64k",
                str(merged_path),
            ]
        )

        duration = get_mp3_duration(merged_path)
        log(f"[audio] Initial merged duration: {duration:.1f}s ({format_duration(duration)})")

        if duration > MAX_DURATION_SEC:
            ratio = min(duration / 585.0, MAX_ATEMPO)
            ratio = max(ratio, 1.01)
            log(f"[audio] Duration exceeds {MAX_DURATION_SEC:.0f}s; adjusting tempo x{ratio:.3f}")
            sped_path = tmp_dir / "sped.mp3"
            run_cmd(
                [
                    ffmpeg_path,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(merged_path),
                    "-filter:a",
                    f"atempo={ratio:.4f}",
                    "-c:a",
                    "libmp3lame",
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-b:a",
                    "64k",
                    str(sped_path),
                ]
            )
            shutil.move(str(sped_path), str(output_mp3))
            duration = get_mp3_duration(output_mp3)
        else:
            shutil.move(str(merged_path), str(output_mp3))

        log(f"[audio] Final episode saved: {output_mp3} ({output_mp3.stat().st_size} bytes, {duration:.1f}s)")
        return duration


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def parse_episode_date(mp3_path: Path) -> dt.date:
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", mp3_path.stem)
    if match:
        try:
            return dt.date.fromisoformat(match.group(1))
        except ValueError:
            pass
    return dt.datetime.fromtimestamp(mp3_path.stat().st_mtime, tz=BEIJING_TZ).date()


def build_feed(metadata: dict[str, dict[str, Any]] | None = None) -> Path:
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    if metadata is None:
        metadata = load_metadata()

    mp3_files = [p for p in EPISODES_DIR.glob("*.mp3") if p.is_file()]
    mp3_files.sort(key=lambda p: (parse_episode_date(p), p.name), reverse=True)

    itunes_ns = "http://www.itunes.com/dtds/podcast-1.0.dtd"
    atom_ns = "http://www.w3.org/2005/Atom"
    ET.register_namespace("itunes", itunes_ns)
    ET.register_namespace("atom", atom_ns)

    rss = ET.Element("rss", {"version": "2.0"})
    channel = ET.SubElement(rss, "channel")

    ET.SubElement(channel, "title").text = PODCAST_TITLE
    ET.SubElement(channel, "link").text = f"{SITE_BASE_URL}/"
    ET.SubElement(
        channel,
        f"{{{atom_ns}}}link",
        {"href": FEED_URL, "rel": "self", "type": "application/rss+xml"},
    )
    ET.SubElement(channel, "description").text = PODCAST_DESCRIPTION
    ET.SubElement(channel, "language").text = "zh-cn"
    ET.SubElement(channel, "copyright").text = PODCAST_AUTHOR
    ET.SubElement(channel, "generator").text = "commute-podcast/generate_podcast.py"

    now_bj = dt.datetime.now(tz=BEIJING_TZ)
    ET.SubElement(channel, "lastBuildDate").text = email.utils.format_datetime(now_bj)

    ET.SubElement(channel, f"{{{itunes_ns}}}author").text = PODCAST_AUTHOR
    ET.SubElement(channel, f"{{{itunes_ns}}}summary").text = PODCAST_DESCRIPTION
    ET.SubElement(channel, f"{{{itunes_ns}}}explicit").text = "false"
    ET.SubElement(channel, f"{{{itunes_ns}}}type").text = "episodic"
    ET.SubElement(channel, f"{{{itunes_ns}}}image", {"href": COVER_URL})

    cat_primary = ET.SubElement(channel, f"{{{itunes_ns}}}category", {"text": "Health & Fitness"})
    ET.SubElement(cat_primary, f"{{{itunes_ns}}}category", {"text": "Mental Health"})
    ET.SubElement(channel, f"{{{itunes_ns}}}category", {"text": "Education"})

    image_el = ET.SubElement(channel, "image")
    ET.SubElement(image_el, "url").text = COVER_URL
    ET.SubElement(image_el, "title").text = PODCAST_TITLE
    ET.SubElement(image_el, "link").text = f"{SITE_BASE_URL}/"

    for mp3_path in mp3_files:
        ep_date = parse_episode_date(mp3_path)
        stem = mp3_path.stem
        file_size = mp3_path.stat().st_size
        entry = metadata.get(stem) or metadata.get(ep_date.isoformat()) or {}

        title = entry.get("title") or f"{ep_date.isoformat()} 通勤播客 · {get_theme_for_date(ep_date)['name']}"
        summary = entry.get("summary") or f"{ep_date.isoformat()} 每日通勤播客：中文实用心理学与英文短文。"
        duration_sec = float(entry.get("duration_sec") or 0.0)
        if duration_sec <= 0:
            duration_sec = get_mp3_duration(mp3_path)

        pub_dt = dt.datetime(ep_date.year, ep_date.month, ep_date.day, 8, 0, 0, tzinfo=BEIJING_TZ)
        audio_url = f"{SITE_BASE_URL}/episodes/{quote(mp3_path.name)}"

        item = ET.SubElement(channel, "item")
        ET.SubElement(item, "title").text = str(title)
        ET.SubElement(item, "description").text = str(summary)
        ET.SubElement(item, "link").text = f"{SITE_BASE_URL}/"
        ET.SubElement(item, "guid", {"isPermaLink": "false"}).text = f"commute-podcast-{stem}"
        ET.SubElement(item, "pubDate").text = email.utils.format_datetime(pub_dt)
        ET.SubElement(
            item,
            "enclosure",
            {"url": audio_url, "length": str(file_size), "type": "audio/mpeg"},
        )
        ET.SubElement(item, f"{{{itunes_ns}}}author").text = PODCAST_AUTHOR
        ET.SubElement(item, f"{{{itunes_ns}}}summary").text = str(summary)
        ET.SubElement(item, f"{{{itunes_ns}}}explicit").text = "false"
        if duration_sec > 0:
            ET.SubElement(item, f"{{{itunes_ns}}}duration").text = format_duration(duration_sec)

    ET.indent(rss, space="  ")
    xml_bytes = ET.tostring(rss, encoding="utf-8", xml_declaration=True)
    # Self-verify well-formedness before writing
    ET.fromstring(xml_bytes)

    FEED_PATH.write_bytes(xml_bytes + b"\n")
    log(f"[feed] Generated {FEED_PATH} with {len(mp3_files)} episode(s).")
    return FEED_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate daily commute podcast MP3 and Apple Podcasts feed.xml")
    parser.add_argument(
        "--date",
        dest="episode_date",
        default="",
        help="Target episode date in YYYY-MM-DD (default: today in Asia/Shanghai).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate MP3 even if episodes/YYYY-MM-DD.mp3 already exists.",
    )
    parser.add_argument(
        "--feed-only",
        action="store_true",
        help="Only scan episodes/*.mp3 and regenerate feed.xml without calling Gemini or TTS.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata = load_metadata()

    if args.feed_only:
        build_feed(metadata)
        return 0

    if args.episode_date.strip():
        target_date = dt.date.fromisoformat(args.episode_date.strip())
    else:
        target_date = dt.datetime.now(tz=BEIJING_TZ).date()

    force = args.force or os.getenv("FORCE_REGENERATE", "").strip().lower() in {"1", "true", "yes"}
    date_str = target_date.isoformat()
    output_mp3 = EPISODES_DIR / f"{date_str}.mp3"

    if output_mp3.exists() and not force:
        log(f"[skip] Episode {output_mp3} already exists. Rebuilding feed.xml only (use --force to regenerate).")
        build_feed(metadata)
        return 0

    theme = get_theme_for_date(target_date)
    log(f"[start] Generating episode for {date_str} | theme: {theme['name']}")

    script = generate_script(target_date, theme, metadata)
    duration_sec = asyncio.run(build_episode_audio(script, output_mp3))

    metadata[date_str] = {
        "title": f"{date_str} | {script['episode_title']}",
        "summary": script["summary"],
        "theme": theme["name"],
        "en_title": script["en_essay_title"],
        "vocab": script["vocab_items"],
        "duration_sec": round(duration_sec, 1),
        "created_at": dt.datetime.now(tz=BEIJING_TZ).isoformat(timespec="seconds"),
    }
    save_metadata(metadata)
    build_feed(metadata)
    log("[done] Daily podcast generation completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
