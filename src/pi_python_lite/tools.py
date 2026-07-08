"""工具层。

这个模块是 pi 基础工具系统的 Python/LangGraph 版本。
它给 agent 提供三种能力：

- read_file：安全地读取工作区内的文本文件
- write_file：在工作区内创建或覆盖文本文件
- run_bash：执行 shell 命令并返回输出
- list_files：列出目录内容
- find_files：按 glob 查找文件
- grep_text：在文本文件中搜索内容
- get_weather：根据城市名查询当前天气

普通 Python 函数方便直接测试。
`TOOL_DEFINITIONS` 负责声明工具元数据，权限筛选后再转换成 LangChain tools。
"""

from __future__ import annotations

import json
import subprocess
from fnmatch import fnmatch
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from pydantic import BaseModel, Field

from langchain_core.tools import BaseTool

from .tool_registry import ToolDefinition, build_langchain_tools, filter_tool_definitions

MAX_LINES = 2000
MAX_CHARS = 50_000
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "晴朗",
    1: "大部晴朗",
    2: "局部多云",
    3: "阴天",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "中等毛毛雨",
    55: "大毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "小阵雨",
    81: "中等阵雨",
    82: "强阵雨",
    95: "雷暴",
}


def _resolve_workspace_path(path: str, cwd: str | Path | None = None) -> Path:
    """解析用户路径，并确保它没有逃出当前工作区。"""
    root = Path(cwd or Path.cwd()).resolve()
    target = Path(path)
    if not target.is_absolute():
        target = root / target
    target = target.resolve()

    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path must stay inside workspace: {path}") from exc

    return target


def _validate_positive_int(name: str, value: int | None) -> None:
    """校验 offset、limit、timeout 这类参数是否为正整数。"""
    if value is None:
        return
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _truncate_head(text: str, max_lines: int = MAX_LINES, max_chars: int = MAX_CHARS) -> tuple[str, bool]:
    """限制输出大小，避免一次返回太多内容给 agent。"""
    lines = text.splitlines()
    truncated = False

    if len(lines) > max_lines:
        text = "\n".join(lines[:max_lines])
        truncated = True

    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True

    return text, truncated


def read_file(path: str, offset: int = 1, limit: int | None = None, cwd: str | Path | None = None) -> str:
    """读取 UTF-8 文本文件，可按行号范围读取。"""
    _validate_positive_int("offset", offset)
    _validate_positive_int("limit", limit)

    target = _resolve_workspace_path(path, cwd)
    if not target.exists():
        raise FileNotFoundError(f"file not found: {path}")
    if not target.is_file():
        raise IsADirectoryError(f"path is not a file: {path}")

    text = target.read_text(encoding="utf-8")
    lines = text.splitlines()

    start = offset - 1
    if start >= len(lines) and lines:
        raise ValueError(f"offset {offset} is past the end of file")

    selected = lines[start:] if limit is None else lines[start : start + limit]
    output = "\n".join(selected)
    output, truncated = _truncate_head(output)

    if truncated:
        output += "\n\n[Output truncated]"

    return output


def write_file(path: str, content: str, cwd: str | Path | None = None) -> str:
    """在工作区内创建或覆盖 UTF-8 文本文件。"""
    target = _resolve_workspace_path(path, cwd)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {target}"


def edit_file(path: str, old_text: str, new_text: str, cwd: str | Path | None = None) -> str:
    """Replace one unique text block inside a UTF-8 file in the workspace."""
    if not old_text:
        raise ValueError("old_text must not be empty")

    target = _resolve_workspace_path(path, cwd)
    if not target.exists():
        raise FileNotFoundError(f"file not found: {path}")
    if not target.is_file():
        raise IsADirectoryError(f"path is not a file: {path}")

    text = target.read_text(encoding="utf-8")
    match_count = text.count(old_text)
    if match_count == 0:
        raise ValueError("old_text was not found in file")
    if match_count > 1:
        raise ValueError(f"old_text must match exactly once; found {match_count} matches")

    target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    return f"edited {target}"


def run_bash(command: str, timeout: int = 30, cwd: str | Path | None = None) -> str:
    """执行 shell 命令，并返回退出码、标准输出和错误输出。"""
    _validate_positive_int("timeout", timeout)
    root = Path(cwd or Path.cwd()).resolve()

    try:
        completed = subprocess.run(
            command,
            cwd=root,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        output, _ = _truncate_head(output)
        return f"[timeout after {timeout}s]\n{output}".strip()

    output = (completed.stdout or "") + (completed.stderr or "")
    output, truncated = _truncate_head(output)
    status = f"[exit_code={completed.returncode}]"
    if truncated:
        output += "\n\n[Output truncated]"
    return f"{status}\n{output}".strip()


def list_files(path: str = ".", limit: int = 200, cwd: str | Path | None = None) -> str:
    """列出目录内容，目录以 `/` 结尾。"""
    _validate_positive_int("limit", limit)
    target = _resolve_workspace_path(path, cwd)
    if not target.exists():
        raise FileNotFoundError(f"directory not found: {path}")
    if not target.is_dir():
        raise NotADirectoryError(f"path is not a directory: {path}")

    entries = []
    for child in sorted(target.iterdir(), key=lambda item: item.name.lower()):
        suffix = "/" if child.is_dir() else ""
        entries.append(f"{child.name}{suffix}")

    truncated = len(entries) > limit
    output = "\n".join(entries[:limit])
    if truncated:
        output += f"\n\n[Output truncated: showing {limit} of {len(entries)} entries]"
    return output


def find_files(pattern: str, path: str = ".", limit: int = 200, cwd: str | Path | None = None) -> str:
    """在工作区内按 glob pattern 查找文件或目录。"""
    _validate_positive_int("limit", limit)
    root = _resolve_workspace_path(path, cwd)
    if not root.exists():
        raise FileNotFoundError(f"path not found: {path}")

    matches = []
    for candidate in root.rglob("*"):
        relative = candidate.relative_to(root).as_posix()
        if fnmatch(candidate.name, pattern) or fnmatch(relative, pattern):
            suffix = "/" if candidate.is_dir() else ""
            matches.append(f"{relative}{suffix}")

    matches.sort()
    truncated = len(matches) > limit
    output = "\n".join(matches[:limit])
    if truncated:
        output += f"\n\n[Output truncated: showing {limit} of {len(matches)} matches]"
    return output


def grep_text(pattern: str, path: str = ".", limit: int = 100, cwd: str | Path | None = None) -> str:
    """在 UTF-8 文本文件中搜索字符串，返回 `文件:行号:内容`。"""
    _validate_positive_int("limit", limit)
    root = _resolve_workspace_path(path, cwd)
    if not root.exists():
        raise FileNotFoundError(f"path not found: {path}")

    files = [root] if root.is_file() else [candidate for candidate in root.rglob("*") if candidate.is_file()]
    matches = []
    for file_path in files:
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue

        for line_number, line in enumerate(lines, start=1):
            if pattern in line:
                relative = file_path.relative_to(root if root.is_dir() else root.parent).as_posix()
                matches.append(f"{relative}:{line_number}: {line}")
                if len(matches) >= limit:
                    return "\n".join(matches) + "\n\n[Output truncated]"

    return "\n".join(matches)


def _get_json(url: str) -> dict:
    """通过 HTTP GET 获取 JSON 数据，单独拆出来方便测试时替换。"""
    with urlopen(url, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def get_weather(location: str) -> str:
    """根据城市名查询当前天气。

    当前实现使用 Open-Meteo 的免 key 接口：
    先用城市名查询经纬度，再用经纬度查询当前天气。
    """
    if not location.strip():
        raise ValueError("location must not be empty")

    geocoding_query = urlencode({"name": location, "count": 1, "language": "zh", "format": "json"})
    geocoding_data = _get_json(f"{GEOCODING_URL}?{geocoding_query}")
    results = geocoding_data.get("results") or []
    if not results:
        raise ValueError(f"location not found: {location}")

    place = results[0]
    latitude = place["latitude"]
    longitude = place["longitude"]
    display_name = ", ".join(
        part
        for part in [place.get("name"), place.get("admin1"), place.get("country")]
        if part
    )

    forecast_query = urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
            "timezone": "auto",
        }
    )
    forecast_data = _get_json(f"{FORECAST_URL}?{forecast_query}")
    current = forecast_data.get("current") or {}
    units = forecast_data.get("current_units") or {}

    weather_code = current.get("weather_code")
    weather_text = WEATHER_CODES.get(weather_code, f"未知天气代码 {weather_code}")

    return "\n".join(
        [
            f"位置：{display_name}",
            f"时间：{current.get('time')}",
            f"天气：{weather_text}",
            f"温度：{current.get('temperature_2m')}{units.get('temperature_2m', '')}",
            f"体感：{current.get('apparent_temperature')}{units.get('apparent_temperature', '')}",
            f"风速：{current.get('wind_speed_10m')}{units.get('wind_speed_10m', '')}",
        ]
    )


class ReadFileInput(BaseModel):
    path: str = Field(description="要读取的文件路径，相对于当前工作区。")
    offset: int = Field(default=1, description="从第几行开始读取，1 表示第一行。")
    limit: int | None = Field(default=None, description="最多读取多少行。")


class WriteFileInput(BaseModel):
    path: str = Field(description="要写入的文件路径，相对于当前工作区。")
    content: str = Field(description="要写入文件的文本内容。")


class EditFileInput(BaseModel):
    path: str = Field(description="File path to edit, relative to the current workspace.")
    old_text: str = Field(description="Existing text to replace. It must appear exactly once.")
    new_text: str = Field(description="Replacement text.")


class RunBashInput(BaseModel):
    command: str = Field(description="要执行的 shell 命令。")
    timeout: int = Field(default=30, description="命令超时时间，单位秒。")


class ListFilesInput(BaseModel):
    path: str = Field(default=".", description="要列出的目录路径。")
    limit: int = Field(default=200, description="最多返回多少个目录项。")


class FindFilesInput(BaseModel):
    pattern: str = Field(description="glob pattern，例如 '*.py' 或 'src/*.py'。")
    path: str = Field(default=".", description="在哪个目录下查找。")
    limit: int = Field(default=200, description="最多返回多少个匹配结果。")


class GrepTextInput(BaseModel):
    pattern: str = Field(description="要搜索的文本字符串。")
    path: str = Field(default=".", description="在哪个文件或目录下搜索。")
    limit: int = Field(default=100, description="最多返回多少条命中结果。")


class GetWeatherInput(BaseModel):
    location: str = Field(description="城市或地点名称，例如 Beijing、上海、New York。")


TOOL_DEFINITIONS = [
    ToolDefinition(
        name="read_file_tool",
        description="从当前工作区读取 UTF-8 文本文件。",
        args_schema=ReadFileInput,
        execute=read_file,
        category="filesystem",
        danger_level="safe",
    ),
    ToolDefinition(
        name="write_file_tool",
        description="在当前工作区创建或覆盖 UTF-8 文本文件。",
        args_schema=WriteFileInput,
        execute=write_file,
        category="filesystem",
        danger_level="write",
    ),
    ToolDefinition(
        name="edit_file_tool",
        description="Edit a UTF-8 text file by replacing one uniquely matched text block.",
        args_schema=EditFileInput,
        execute=edit_file,
        category="filesystem",
        danger_level="write",
    ),
    ToolDefinition(
        name="run_bash_tool",
        description="在当前工作区执行 shell 命令。",
        args_schema=RunBashInput,
        execute=run_bash,
        category="shell",
        danger_level="command",
    ),
    ToolDefinition(
        name="list_files_tool",
        description="列出当前工作区内某个目录的内容。",
        args_schema=ListFilesInput,
        execute=list_files,
        category="filesystem",
        danger_level="safe",
    ),
    ToolDefinition(
        name="find_files_tool",
        description="按 glob pattern 查找文件，例如 '*.py' 或 'src/**/*.py'。",
        args_schema=FindFilesInput,
        execute=find_files,
        category="filesystem",
        danger_level="safe",
    ),
    ToolDefinition(
        name="grep_text_tool",
        description="在文本文件中搜索字符串，返回文件、行号和命中行。",
        args_schema=GrepTextInput,
        execute=grep_text,
        category="filesystem",
        danger_level="safe",
    ),
    ToolDefinition(
        name="get_weather_tool",
        description="根据城市名查询当前天气，例如 Beijing、Shanghai、New York。",
        args_schema=GetWeatherInput,
        execute=get_weather,
        category="network",
        danger_level="network",
        requires_network=True,
    ),
]

def get_tool_definitions(
    *,
    allow_write: bool = False,
    allow_bash: bool = False,
    allow_destructive: bool = False,
    allow_network: bool = True,
) -> list[ToolDefinition]:
    """返回本轮允许暴露给 agent 的工具定义。"""
    return filter_tool_definitions(
        TOOL_DEFINITIONS,
        allow_write=allow_write,
        allow_command=allow_bash,
        allow_destructive=allow_destructive,
        allow_network=allow_network,
    )


def get_langchain_tools(
    *,
    allow_write: bool = False,
    allow_bash: bool = False,
    allow_destructive: bool = False,
    allow_network: bool = True,
) -> list[BaseTool]:
    """返回本轮允许暴露给 LangGraph/LangChain 的工具对象。"""
    return build_langchain_tools(
        get_tool_definitions(
            allow_write=allow_write,
            allow_bash=allow_bash,
            allow_destructive=allow_destructive,
            allow_network=allow_network,
        )
    )


DEFAULT_TOOLS = get_langchain_tools()
ALL_TOOLS = build_langchain_tools(TOOL_DEFINITIONS)
