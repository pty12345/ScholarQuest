"""Explicit model profiles and validated text-tool adapters (no eval/exec)."""
from __future__ import annotations

import html
import json
import re
from types import SimpleNamespace


PROFILES = {
    "gpt-5.6-sol": {"api_model": "gpt-5.6-sol", "temperature": 0.1,
                    "tool_parser": "native", "prompt_format": "legacy"},
    # Gemini profiles use the validated native/legacy protocol with provider defaults.
    "gemini-3-pro-preview": {"api_model": "gemini-3-pro-preview", "temperature": 0.1,
                             "tool_parser": "native", "prompt_format": "legacy"},
    "gemini-3.1-pro-preview": {"api_model": "gemini-3.1-pro-preview", "temperature": 0.1,
                               "tool_parser": "native", "prompt_format": "legacy", "planner_timeout": 120},
    # Explicit smoke-only opt-in; not added to the existing four-model batch.
    "kimi-k2.5": {"api_model": "kimi-k2.5", "temperature": 0.6, "tool_parser": "native", "prompt_format": "native_v1"},
    "kimi-k3": {"api_model": "kimi-k3", "temperature": 1.0, "tool_parser": "native", "prompt_format": "legacy"},
    "mimo-v2.5-pro": {"api_model": "mimo-v2.5-pro", "temperature": 0.1, "tool_parser": "native_or_text_v1", "prompt_format": "legacy"},
    "glm5.3": {"api_model": "glm-5.3", "temperature": 0.1, "tool_parser": "native_or_text_v1", "prompt_format": "native_v1"},
    "deepseek-v4-pro": {"api_model": "deepseek-v4-pro", "temperature": 0.1, "tool_parser": "native", "prompt_format": "legacy"},
    # M3 occasionally answers from invented search results even when the
    # gateway receives tool_choice=required. Keep the normal two-tool choice,
    # but remove prose as an allowed output and retry bounded format failures.
    "minimax-m3": {"api_model": "MiniMax-M3", "temperature": 0.1,
                   "tool_parser": "native_or_text_v2", "prompt_format": "native_strict_v1",
                   "tool_parse_retries": 2, "planner_max_tokens": 256,
                   "thinking_planner_max_tokens": 1024},
}
PARSER_VERSION = "native_or_text_v1"
FALLBACK_PARSER_VERSION = "native_or_text_v2"
GEMINI_DEFAULT_API_SOURCE = "gemini_default_api_v3"
TOOL_PARSE_RETRIES_ENV = "PAPER_AGENT_V2_TOOL_PARSE_RETRIES"


def profile_for(requested_model):
    return dict(PROFILES[requested_model])


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Text tool contains duplicate JSON keys")
        result[key] = value
    return result


def _json(text):
    return json.loads(text, object_pairs_hook=_object)


def _validated(name, arguments, index):
    if name not in {"search", "expand"}:
        raise ValueError("Unknown text tool name")
    if isinstance(arguments, str):
        arguments = _json(arguments)
    key = "query" if name == "search" else "paper_id"
    if not isinstance(arguments, dict) or set(arguments) != {key}:
        raise ValueError("Text tool must contain exactly the required argument")
    if not isinstance(arguments[key], str) or not arguments[key].strip():
        raise ValueError("Text tool argument must be a nonempty string")
    return SimpleNamespace(id=f"adapted_text_{index}", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))


def _parse_json_block(block, index):
    data = _json(block)
    if not isinstance(data, dict):
        raise ValueError("Text tool must be a JSON object")
    if "function" in data:
        if not isinstance(data["function"], dict):
            raise ValueError("Invalid function object in text tool")
        data = data["function"]
    name = data.get("name")
    variants = [data[key] for key in ("arguments", "parameters", "args") if key in data]
    if not variants and name in {"search", "expand"}:
        key = "query" if name == "search" else "paper_id"
        if set(data) == {"name", key}:
            variants = [{key: data[key]}]
    if not variants or any(value != variants[0] for value in variants[1:]):
        raise ValueError("Missing or conflicting text tool arguments")
    return _validated(name, variants[0], index)


def _parse_parameter_block(block, index):
    # Explicit observed MiMo variants, including a missing outer closing tag.
    names = re.findall(r'<function\s*>\s*(search|expand)\s*</function\s*>', block)
    names += re.findall(r'<(?:function|invoke)\s+name=[\"\'](search|expand)[\"\']\s*>', block)
    names += re.findall(r'<parameter\s+name=[\"\'](search|expand)[\"\']\s*>', block)
    names += re.findall(r'<function=(search|expand)>', block)
    names += re.findall(r'<(search|expand)>', block)
    if len(names) > 1:
        raise ValueError("Missing or ambiguous XML text tool name")
    argument_pattern = r'<parameter(?:\s+name=[\"\']|=)(query|paper_id)(?:[\"\'])?\s*>(.*?)</parameter\s*>'
    pairs = re.findall(argument_pattern, block, flags=re.DOTALL)
    tag_argument_pattern = r'<(query|paper_id)>(.*?)</\1>'
    pairs += re.findall(tag_argument_pattern, block, flags=re.DOTALL)
    if len(pairs) != 1:
        raise ValueError("XML text tool must contain one argument")
    key, value = pairs[0]
    if not names:
        # Observed GLM parameter-only blocks. The schemas have disjoint single
        # argument names, so this is an explicit, unambiguous signature map;
        # unknown markup is still rejected by the full residual check below.
        names = [{"query": "search", "paper_id": "expand"}[key]]
    residual = re.sub(argument_pattern, "", block, flags=re.DOTALL)
    residual = re.sub(tag_argument_pattern, "", residual, flags=re.DOTALL)
    residual = re.sub(r'<function\s*>\s*(search|expand)\s*</function\s*>', "", residual)
    residual = re.sub(r'<(?:function|invoke|parameter)\s+name=[\"\'](search|expand)[\"\']\s*>', "", residual)
    residual = re.sub(r'<function=(search|expand)>', "", residual)
    residual = re.sub(r'</?(?:search|expand)>', "", residual)
    residual = re.sub(r'</(?:function|invoke|parameter)\s*>', "", residual)
    if residual.strip():
        raise ValueError("Unexpected text outside XML tool argument")
    return _validated(names[0], {key: html.unescape(value).strip()}, index)


_GEMINI_DEFAULT_API_BLOCK = re.compile(
    r'<tool_call>\s*(.*?)\s*</tool_call>', re.DOTALL,
)
_GEMINI_DEFAULT_API_CALL = re.compile(
    r'(?:(?:(?:call|instruction):)?default_api:)?(search|expand)'
    r'\{(query|paper_id):(.*?)\}', re.DOTALL,
)


def _parse_gemini_default_api_action(text, index):
    text = text.strip()
    if text.startswith("{"):
        data = _json(text)
        if not isinstance(data, dict) or set(data) != {"name", "arguments"}:
            raise ValueError("Gemini default_api JSON must contain only name and arguments")
        qualified_name = data["name"]
        name_match = (re.fullmatch(r'default_api:(search|expand)', qualified_name)
                      if isinstance(qualified_name, str) else None)
        if name_match is None or not isinstance(data["arguments"], dict):
            raise ValueError("Unrecognized Gemini default_api JSON action")
        return _validated(name_match.group(1), data["arguments"], index)

    match = _GEMINI_DEFAULT_API_CALL.fullmatch(text)
    if match is None:
        raise ValueError("Unrecognized Gemini default_api tool action")
    name, key, value = match.groups()
    expected_key = "query" if name == "search" else "paper_id"
    value = value.strip()
    if key != expected_key:
        raise ValueError("Gemini default_api tool has the wrong argument")
    if any(character in value for character in "{}<>\r\n"):
        raise ValueError("Gemini default_api argument is not an atomic value")
    if re.search(r',\s*[A-Za-z_][A-Za-z0-9_]*\s*:', value):
        raise ValueError("Gemini default_api tool contains multiple arguments")
    return _validated(name, {key: value}, index)


def parse_gemini_default_api_message(message):
    """Parse Gemini's observed textual default_api actions, all or none.

    This is deliberately separate from the configured parser mode. It accepts
    only complete, explicitly delimited actions emitted by the provider and
    never changes the outbound request or the run's parser setting.
    """
    native = getattr(message, "tool_calls", None)
    if native:
        return native, "native"
    content = getattr(message, "content", None) or ""
    if not isinstance(content, str):
        raise ValueError("Gemini text tools require string assistant content")
    if "<tool_call>" not in content and "</tool_call>" not in content:
        return None, "none"

    blocks = list(_GEMINI_DEFAULT_API_BLOCK.finditer(content))
    if not blocks:
        raise ValueError("Incomplete Gemini default_api tool block")

    prefix = content[:blocks[0].start()]
    if prefix.strip():
        closed = re.fullmatch(r'\s*<analysis>(.*?)</analysis>\s*', prefix, re.DOTALL)
        unclosed = re.fullmatch(r'\s*<analysis>((?:(?!</analysis>).)*)', prefix, re.DOTALL)
        analysis = closed or unclosed
        if (analysis is None
                or re.search(r'</?(?:analysis|tool_call)>', analysis.group(1))):
            raise ValueError("Unexpected content before Gemini default_api tools")

    position = blocks[0].start()
    calls = []
    for index, block in enumerate(blocks):
        if content[position:block.start()].strip():
            raise ValueError("Unexpected content between Gemini default_api tools")
        calls.append(_parse_gemini_default_api_action(block.group(1), index))
        position = block.end()
    if content[position:].strip():
        raise ValueError("Unexpected content after Gemini default_api tools")
    return calls, GEMINI_DEFAULT_API_SOURCE


def parse_tool_message(message, mode="native"):
    if mode == FALLBACK_PARSER_VERSION:
        return _parse_tool_message_v2(message)
    native = getattr(message, "tool_calls", None)
    if native:
        return native, "native"  # Never duplicate native and textual proposals.
    if mode == "native":
        return None, "none"
    if mode != PARSER_VERSION:
        raise ValueError("Unsupported tool parser mode")
    content = getattr(message, "content", None) or ""
    if not isinstance(content, str):
        raise ValueError("Text tools require string assistant content")
    # Do not execute tool examples quoted in analysis/reasoning sections.
    content = re.sub(r'<analysis>.*?</analysis>', "", content, flags=re.DOTALL).strip()
    # Some observed responses omit </tool_call>, but their JSON objects or
    # XML function bodies are complete. Split only at explicit action markers;
    # validate the entire body, never salvage an incomplete JSON/argument.
    parts = content.split("<tool_call>")
    if len(parts) == 1:
        return None, "none"
    wrappers = r'(?:</?(?:tool_calls|function_calls)>|</tool_call>|</function>)'
    # GLM sometimes puts multiple <search> actions inside one tool_call,
    # with surplus/missing outer closures. Each action must still have one
    # complete argument; all remaining content must be recognized wrappers.
    if re.search(r'<(?:search|expand)>', content):
        action = (r'<(search|expand)>\s*(?:<(query|paper_id)>(.*?)</\2>\s*(?:</\1>)?'
                  r'|(query|paper_id)\s*:\s*([^<]+?)\s*</\1>)')
        matches = list(re.finditer(action, content, flags=re.DOTALL))
        remainder = re.sub(action, "", content, flags=re.DOTALL)
        remainder = re.sub(wrappers + r'|<tool_call>', "", remainder).strip()
        if not matches or remainder:
            raise ValueError("Incomplete or unrecognized plain XML text tool action")
        calls = [_validated(match[1], {match[2] or match[4]: html.unescape(match[3] or match[5] or "").strip()}, index)
                 for index, match in enumerate(matches)]
        return calls, PARSER_VERSION
    if re.sub(wrappers, "", parts[0]).strip():
        raise ValueError("Unexpected content outside text tool blocks")
    calls = []
    for index, part in enumerate(parts[1:]):
        # Only known surrounding wrappers may follow a complete action. Keep
        # XML </function> when it is part of the function body.
        trailing = wrappers if part.lstrip().startswith(("{", "```")) else r'(?:</?(?:tool_calls|function_calls)>|</tool_call>)'
        block = re.sub(r'(?:\s*' + trailing + r')+\s*$', "", part).strip()
        if "<function=" in block and not re.search(r'</function>\s*$', block):
            raise ValueError("Incomplete XML function body")
        fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', block, flags=re.DOTALL)
        if fenced:
            block = fenced.group(1).strip()
        if block.startswith("{"):
            call = _parse_json_block(block, index)
        else:
            call = _parse_parameter_block(block, index)
        calls.append(call)
    return calls, PARSER_VERSION


def _json_call_v2(data, index):
    if not isinstance(data, dict):
        raise ValueError("Text tool must be a JSON object")
    data = dict(data)
    function = data.pop("function", None)
    if isinstance(function, dict):
        if set(data) - {"id", "type"}:
            raise ValueError("Conflicting outer function fields")
        data = dict(function)
    elif function is not None:
        if not isinstance(function, str) or data.get("name", function) != function:
            raise ValueError("Conflicting tool names")
        data["name"] = function
    aliases = ("arguments", "parameters", "parameter", "args")
    if set(data) - {"name", "query", "paper_id", "id", "type", *aliases}:
        raise ValueError("Unknown JSON tool fields")
    name = data.get("name")
    variants = [_json(data[k]) if isinstance(data[k], str) else data[k] for k in aliases if k in data]
    direct = {k: data[k] for k in ("query", "paper_id") if k in data}
    if direct:
        variants.append(direct)
    if not variants or any(v != variants[0] for v in variants[1:]):
        raise ValueError("Missing or conflicting text tool arguments")
    return _validated(name, variants[0], index)


# Values are consumed as atomic spans, so tool-looking text inside a JSON
# string/XML argument is never treated as an additional action.
_V2_ARGUMENT = re.compile(
    r'<parameter(?:\s+name=[\"\']|=)(query|paper_id|name|tool)(?:[\"\'])?\s*>(.*?)</parameter\s*>'
    r'|<(query|paper_id)>(.*?)</\3>', re.DOTALL)
_V2_NAME = re.compile(
    r'<function\s*>\s*(search|expand)\s*</function\s*>'
    r'|<(?:function|invoke|parameter)\s+name=[\"\'](search|expand)[\"\']\s*>'
    r'|<function=(search|expand)>|<(search|expand)>'
    r'|<(?P<name_tag>name|tool_name|function_name)>\s*(search|expand)\s*</(?P=name_tag)>')
_V2_WRAPPER = re.compile(
    r'</?(?:tool_calls|function_calls)>|</(?:tool_call|toolcall|function|invoke|parameter|search|expand|'
    r'analysis|arguments|parameters|function_results|function_call|antml:function_calls)>')


def _xml_call_v2(text, position, index, expected_name=None, require_name=False):
    name, arguments = expected_name, {}
    start = position
    while position < len(text):
        space = re.match(r'\s+', text[position:])
        if space:
            position += space.end()
            continue
        match = _V2_ARGUMENT.match(text, position)
        if match:
            key = match[1] or match[3]
            value = html.unescape(match[2] if match[1] else match[4]).strip()
            if key in {"name", "tool"}:
                if value not in {"search", "expand"} or name not in {None, value}:
                    raise ValueError("Conflicting XML tool names")
                name = value
            else:
                if arguments:
                    raise ValueError("XML text tool must contain one argument")
                arguments[key] = value
            position = match.end()
            continue
        match = _V2_NAME.match(text, position)
        if match:
            proposed = next(g for g in match.groups() if g in {"search", "expand"})
            if arguments or name not in {None, proposed}:
                raise ValueError("Conflicting or multiple XML actions")
            name = proposed
            position = match.end()
            # Explicit shorthand: <search>literal query</search>. A complete
            # closing action is mandatory; no unfinished argument is guessed.
            literal = re.match(r'([^<]+)</' + name + r'>', text[position:])
            if literal:
                key = "query" if name == "search" else "paper_id"
                value = literal[1].strip()
                prefix = key + ":"
                wrong_key = "paper_id:" if key == "query" else "query:"
                if value.startswith(wrong_key):
                    raise ValueError("XML action has the wrong argument name")
                if value.startswith(prefix):
                    value = value[len(prefix):].strip()
                arguments[key] = html.unescape(value)
                position += literal.end()
                break
            continue
        container = re.match(r'<(?:arguments|parameters)>', text[position:])
        if container:
            position += container.end()
            continue
        if text.startswith("{", position) and name is not None and not arguments:
            arguments, position = json.JSONDecoder(object_pairs_hook=_object).raw_decode(text, position)
            if not isinstance(arguments, dict):
                raise ValueError("XML arguments must be a JSON object")
            continue
        closing = re.match(r'</(?:function|invoke|parameter|search|expand|arguments|parameters)>', text[position:])
        if closing:
            position += closing.end()
            if arguments:
                break
            continue
        break
    if position == start or not arguments:
        raise ValueError("Incomplete or unrecognized XML tool arguments")
    if name is None:
        if require_name:
            raise ValueError("XML argument requires an explicit action marker")
        name = "search" if "query" in arguments else "expand"
    return _validated(name, arguments, index), position


def _text_calls_v2(text):
    position, calls, in_block, block_count, action_context = 0, [], False, 0, False
    decoder = json.JSONDecoder(object_pairs_hook=_object)
    while position < len(text):
        space = re.match(r'\s+', text[position:])
        if space:
            position += space.end()
            continue
        if text.startswith("<analysis>", position):
            end = text.find("</analysis>", position + len("<analysis>"))
            if end < 0 or "<analysis>" in text[position + len("<analysis>"):end]:
                raise ValueError("Unclosed or nested analysis section")
            position = end + len("</analysis>")
            continue
        opening = re.match(r'<(?:tool_call|toolcall)>', text[position:])
        if opening:
            in_block, block_count, action_context = True, 0, True
            position += opening.end()
            continue
        wrapper = _V2_WRAPPER.match(text, position)
        if wrapper:
            tag = wrapper[0]
            if tag in {"</tool_call>", "</toolcall>"}:
                in_block, block_count, action_context = False, 0, False
            position = wrapper.end()
            continue
        # Some responses enclose a complete JSON object in <function>.
        if text.startswith("<function>", position) and text[position + 10:].lstrip().startswith("{"):
            position += 10
            action_context = True
            continue
        if text.startswith(("{", "```"), position):
            if not action_context:
                raise ValueError("JSON tool requires an explicit action marker")
            if in_block and block_count:
                raise ValueError("Ambiguous mixed actions in one tool block")
            fence = re.match(r'```(?:json)?\s*', text[position:])
            if fence:
                position += fence.end()
            data, position = decoder.raw_decode(text, position)
            call = _json_call_v2(data, len(calls))
            if fence:
                ending = re.match(r'\s*```', text[position:])
                if not ending:
                    raise ValueError("Incomplete JSON tool fence")
                position += ending.end()
        elif _V2_NAME.match(text, position) or _V2_ARGUMENT.match(text, position):
            argument_only = _V2_ARGUMENT.match(text, position)
            if in_block and block_count:
                raise ValueError("Ambiguous mixed actions in one tool block")
            call, position = _xml_call_v2(text, position, len(calls),
                require_name=bool(argument_only and not in_block and not action_context))
        else:
            raise ValueError("Unrecognized text outside tool arguments")
        calls.append(call)
        if in_block:
            block_count += 1
        action_context = False
    return calls


def _parse_tool_message_v2(message):
    native = getattr(message, "tool_calls", None)
    if native:
        calls, adapted = [], False
        for index, call in enumerate(native):
            function = call.get("function") if isinstance(call, dict) else call.function
            name = function.get("name") if isinstance(function, dict) else function.name
            raw = function.get("arguments") if isinstance(function, dict) else function.arguments
            if isinstance(raw, str) and raw.lstrip().startswith("<"):
                normalized, end = _xml_call_v2(raw, 0, index, expected_name=name)
                if raw[end:].strip():
                    raise ValueError("Unexpected text in native XML arguments")
                adapted = True
            else:
                normalized = _validated(name, _json(raw) if isinstance(raw, str) else raw, index)
            normalized.id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
            calls.append(normalized)
        # Preserve raw native proposal objects/IDs when no conversion is needed.
        return (calls, FALLBACK_PARSER_VERSION) if adapted else (native, "native")
    text = getattr(message, "content", None) or ""
    if not isinstance(text, str):
        raise ValueError("Text tools require string assistant content")
    calls = _text_calls_v2(text)
    return (calls, FALLBACK_PARSER_VERSION) if calls else (None, "none")
