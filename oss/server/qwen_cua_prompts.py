#!/usr/bin/env python3
"""Qwen computer-use schema and prompts for the OSS server."""

from __future__ import annotations

import json
from typing import Any

QWEN_COMPUTER_USE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "computer_use",
        "description": (
            "Use a mouse and keyboard to interact with a computer, and take screenshots.\n\n"
            "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. "
            "You must click on desktop icons to start applications.\n"
            "* Some applications may take time to start or process actions, so you may need to wait and take "
            "successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window "
            "doesn't open, try wait and taking another screenshot.\n"
            "* Raw desktop coordinates use a top-left 0-1000 grid, not pixels.\n"
            "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a "
            "screenshot to determine the coordinates of the element before moving the cursor.\n"
            "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting "
            "your cursor position so that the tip of the cursor visually falls on the element that you want to click.\n"
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. "
            "Don't click boxes on their edges."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "key",
                        "hold_key",
                        "key_down",
                        "key_up",
                        "left_mouse_down",
                        "left_mouse_up",
                        "type",
                        "mouse_move",
                        "left_click",
                        "left_click_drag",
                        "right_click",
                        "middle_click",
                        "double_click",
                        "triple_click",
                        "scroll",
                        "hscroll",
                        "screenshot",
                        "wait",
                        "terminate",
                        "call_user",
                    ],
                    "description": (
                        "\n* `key`: Performs a brief key tap (key down presses in order, then immediate key releases in reverse order)."
                        "\n* `hold_key`: Press and hold one or more keys (`keys`) continuously for `time` seconds (e.g. `time=0.8`), then release them. Use this for continuous movement or sustained control actions (such as holding `W`/`A`/`S`/`D`/arrow keys to walk, steer, or move a character/target)."
                        "\n* `key_down`: Press and hold a single key without releasing it."
                        "\n* `key_up`: Release a previously held single key."
                        "\n* `left_mouse_down`: Press and hold the left mouse button."
                        "\n* `left_mouse_up`: Release the left mouse button."
                        "\n* `type`: Type a string of text on the keyboard."
                        "\n* `mouse_move`: Move the cursor to a specified [x, y] coordinate (raw desktop coordinates use a top-left 0-1000 grid, not pixels)."
                        "\n* `left_click`: Click the left mouse button."
                        "\n* `left_click_drag`: Click and drag the cursor to a specified [x, y] coordinate (raw desktop coordinates use a top-left 0-1000 grid, not pixels)."
                        "\n* `right_click`: Click the right mouse button."
                        "\n* `middle_click`: Click the middle mouse button at a specified [x, y] coordinate (raw desktop coordinates use a top-left 0-1000 grid, not pixels)."
                        "\n* `double_click`: Double-click the left mouse button."
                        "\n* `triple_click`: Triple-click the left mouse button."
                        "\n* `scroll`: Performs a scroll of the mouse scroll wheel."
                        "\n* `hscroll`: Performs a horizontal scroll."
                        "\n* `screenshot`: Capture a new screenshot of the current screen."
                        "\n* `wait`: Wait specified seconds for the change to happen."
                        "\n* `terminate`: Terminate the current task and report its completion status."
                        "\n* `call_user`: Ask user for information or confirmation.\n"
                    ),
                },
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Required only by `action=key`, `action=hold_key`, `action=key_down`, or `action=key_up`.",
                },
                "text": {
                    "type": "string",
                    "description": "Required only by `action=type` and `action=call_user`.",
                },
                "coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Raw desktop coordinates use a top-left 0-1000 grid, not pixels. Provide [x, y] integers in [0, 1000], where [0, 0] is top-left and [1000, 1000] is bottom-right.",
                },
                "pixels": {
                    "type": "integer",
                    "description": "The amount of scrolling. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`.",
                },
                "time": {
                    "type": "number",
                    "description": "The duration in seconds to hold keys for `action=hold_key` or to wait for `action=wait`.",
                },
                "status": {
                    "type": "string",
                    "enum": ["success", "failure"],
                    "description": "The status of the task.",
                },
            },
            "required": ["action"],
        },
    },
}

QWEN_USE_SYSTEM_PROMPT = """# Response format

For normal UI interaction steps:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block.

For terminal steps, you may either:
- output a final natural-language response with no tool call, or
- use a terminal tool call such as call_user or terminate.

Rules:
- For non-terminal UI steps, output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything after a tool call.
- Use call_user when you need user information or confirmation.
- Use terminate when you want to explicitly end the task with a success or failure status.
- If the task is infeasible, say so explicitly in the response."""

FULL_QWEN_SYSTEM_TEXT = (
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    + json.dumps(QWEN_COMPUTER_USE_TOOL, ensure_ascii=False)
    + "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>\n\n" + QWEN_USE_SYSTEM_PROMPT
)
