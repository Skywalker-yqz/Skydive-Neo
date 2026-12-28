#!/usr/bin/env python3
"""Skydive-Real-20: 20 Realistic Multi-Step & Multi-Turn Full-Duplex Voice Desktop Scenarios.

These simulated tasks cover common desktop interactions.
  - SR01 (ZH): Brisk short voice + Bilibili vs Baidu site disambiguation & search
  - SR02 (ZH): Mid-task phonetic/entity correction (`DeepSeek V3` -> clear & retype `DeepSeek R1` + bookmark)
  - SR03 (ZH): Intra-utterance self-repair (`500` -> `800` budget threshold + CSV export)
  - SR04 (ZH): Mid-task `<function=reply>` screen Q&A (`continue_previous_task=true`) + automatic GUI task resumption
  - SR05 (ZH): Detailed multi-row screen summary via `<function=reply>` (`continue_previous_task=false`, zero UI clicks)
  - SR06 (EN): Multi-line Python code snippet entry + file save without output truncation
  - SR07 (ZH): Unchanged-screen recovery when desktop icon requires `double_click` (single `left_click` only selects)
  - SR08 (EN): Unchanged-screen recovery when modal input opens unfocused (`type` before focus click is a no-op)
  - SR09 (ZH): 3-turn post-`DONE` progressive browser configuration without losing session state
  - SR10 (ZH): Full-duplex resilience against mid-task background video narration bleed
  - SR11 (ZH): Explicit user takeover / yield-control stop command mid-execution (`terminate` immediately)
  - SR12 (ZH): Hesitant thinking-pause restraint (`"先别点任何按钮，等我一下"` -> zero UI clicks)
  - SR13 (ZH): Code-switched Terminal `ssh` command typing + Enter execution
  - SR14 (EN): Scroll down past fold in scrollable settings panel + toggle + save
  - SR15 (ZH): Multi-turn port negation correction (`2034` -> clear & set `2048` + Apply Port)
  - SR16 (EN): Restore closed browser tab (`Ctrl+Shift+T` / `Cmd+Shift+T` or Restore button) + Copy Token
  - SR17 (ZH): Two-turn mic-check greeting (`reply`, zero clicks) -> follow-up Dark Mode GUI toggle & apply
  - SR18 (EN): Mid-flight Photo Studio resolution refinement (`720p` -> `1080p` + PNG export)
  - SR19 (ZH): Fine-grained 2D grid spatial relative referring (`"第二排最左边带星标的那张卡片"` + Approve)
  - SR20 (EN): 3-turn Task Tracker ticket submission + final zero-click status confirmation `reply`
"""
from __future__ import annotations


from dataclasses import dataclass, field
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

REPO_ASSETS_DIR = Path(__file__).resolve().parents[1] / "runs" / "scenarios"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
        if bold
        else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class HitBox20:
    box_id: str
    rect: Tuple[int, int, int, int]
    on_click: Callable[[], None]
    on_double_click: Optional[Callable[[], None]] = None


@dataclass
class RealDesktopEnv20:
    """Deterministic 1280x720 Multi-App Desktop Simulator with realistic focus, double-click, scroll, and shortcuts."""

    width: int = 1280
    height: int = 720
    active_app: str = "desktop_home"
    focused_input: Optional[str] = None
    select_all_armed: bool = False
    ui_click_count: int = 0
    mutating_action_count: int = 0
    require_double_click_icons: bool = False
    selected_desktop_icon: Optional[str] = None

    # Spreadsheet state
    sorted_col: str = "none"
    filter_high_value: bool = False
    budget_threshold_buf: str = ""
    export_modal_open: bool = False
    export_filename_buf: str = ""
    exported_filename: str = ""

    # Browser state
    browser_tab: str = "portal"  # "portal" | "settings" | "api_docs"
    portal_site: str = "Baidu"   # "Baidu" | "Bilibili" | "GitHub"
    closed_tab_available: bool = False
    api_token_copied: bool = False
    settings_section: str = "privacy"  # "privacy" | "search_engine" | "appearance"
    do_not_track: bool = False
    dark_mode: bool = False
    search_engine: str = "Google"
    settings_applied: bool = False
    browser_query_buf: str = ""
    last_search_site: str = ""
    last_search_query: str = ""
    bookmarked_query: str = ""

    # Notes / Code Editor state
    note_text: str = ""
    file_saved: bool = False

    # Task Tracker state
    ticket_title: str = ""
    ticket_priority: str = "Medium"
    ticket_submitted: bool = False

    # Photo Studio state
    photo_tab: str = "filters"  # "filters" | "resize"
    applied_filter: str = "None"
    resize_preset: str = "1080p"
    photo_export_modal: bool = False
    photo_export_buf: str = ""
    photo_exported_name: str = ""
    photo_exported: bool = False

    # Terminal + Port Config state
    terminal_input_buf: str = ""
    executed_commands: List[str] = field(default_factory=list)
    port_input_buf: str = ""
    applied_port: str = ""

    # Scrollable Advanced Settings state
    adv_scroll_y: int = 0  # 0 .. 260; bottom controls visible when adv_scroll_y >= 150
    telemetry_audit_on: bool = False
    adv_config_saved: bool = False
    destructive_reset_clicked: bool = False

    # 2x3 Card Gallery state
    selected_card_id: str = ""
    approved_card_id: str = ""

    hitboxes: List[HitBox20] = field(default_factory=list)

    def reset(self, initial_app: str, init_overrides: Optional[Dict[str, Any]] = None) -> Image.Image:
        self.__init__(width=self.width, height=self.height, active_app=initial_app)
        if init_overrides:
            for k, v in init_overrides.items():
                if hasattr(self, k):
                    setattr(self, k, v)
        return self.render()

    def _open_app(self, app_name: str) -> None:
        self.active_app = app_name
        self.focused_input = None
        self.select_all_armed = False

    def _add_btn(
        self,
        draw: ImageDraw.ImageDraw,
        box_id: str,
        rect: Tuple[int, int, int, int],
        label: str,
        on_click: Callable[[], None],
        *,
        on_double_click: Optional[Callable[[], None]] = None,
        bg: Tuple[int, int, int] = (45, 98, 200),
        fg: Tuple[int, int, int] = (255, 255, 255),
        border: Tuple[int, int, int] = (30, 70, 155),
        font_size: int = 15,
    ) -> None:
        draw.rounded_rectangle(rect, radius=6, fill=bg, outline=border, width=2)
        fnt = _load_font(font_size, bold=True)
        bbox = draw.textbbox((0, 0), label, font=fnt)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = rect[0] + max(6, (rect[2] - rect[0] - tw) // 2)
        ty = rect[1] + max(4, (rect[3] - rect[1] - th) // 2 - 1)
        draw.text((tx, ty), label, fill=fg, font=fnt)
        self.hitboxes.append(HitBox20(box_id=box_id, rect=rect, on_click=on_click, on_double_click=on_double_click))

    def _add_input(
        self,
        draw: ImageDraw.ImageDraw,
        field_id: str,
        rect: Tuple[int, int, int, int],
        value: str,
        placeholder: str = "",
        font_size: int = 16,
        multiline: bool = False,
    ) -> None:
        is_foc = self.focused_input == field_id
        outline = (37, 99, 235) if is_foc else (160, 174, 192)
        fill_bg = (239, 246, 255) if (is_foc and self.select_all_armed and value) else (255, 255, 255)
        draw.rounded_rectangle(rect, radius=5, fill=fill_bg, outline=outline, width=3 if is_foc else 2)
        fnt = _load_font(font_size)
        disp = (value + ("|" if is_foc else "")) if (value or is_foc) else placeholder
        col = (20, 24, 35) if (value or is_foc) else (140, 150, 165)
        if multiline:
            for idx_l, ln in enumerate(disp.splitlines()[:14] or [""]):
                draw.text((rect[0] + 12, rect[1] + 10 + idx_l * (font_size + 7)), ln[:90], fill=col, font=fnt)
        else:
            draw.text((rect[0] + 10, rect[1] + 9), disp.replace("\n", " ")[:72], fill=col, font=fnt)

        def _focus() -> None:
            self.focused_input = field_id
            self.select_all_armed = False

        def _select_all_focus() -> None:
            self.focused_input = field_id
            self.select_all_armed = True

        self.hitboxes.append(
            HitBox20(box_id=f"input:{field_id}", rect=rect, on_click=_focus, on_double_click=_select_all_focus)
        )

    def _get_field_attr(self, field_id: Optional[str]) -> Optional[str]:
        mapping = {
            "export_csv_name": "export_filename_buf",
            "budget_threshold_box": "budget_threshold_buf",
            "browser_search_box": "browser_query_buf",
            "notes_editor_body": "note_text",
            "ticket_title_box": "ticket_title",
            "photo_export_name": "photo_export_buf",
            "terminal_cmd_box": "terminal_input_buf",
            "port_config_box": "port_input_buf",
        }
        return mapping.get(field_id or "")

    def render(self) -> Image.Image:
        self.hitboxes = []
        im = Image.new("RGB", (self.width, self.height), (226, 232, 240))
        draw = ImageDraw.ImageDraw(im)
        f_title = _load_font(18, bold=True)
        f_reg = _load_font(15)
        f_sm = _load_font(13)

        draw.rectangle((0, 0, self.width, 34), fill=(15, 23, 42))
        draw.text((16, 7), "Skydive OS Desktop  |  1280x720", fill=(226, 232, 240), font=f_reg)
        draw.text((1040, 8), f"Active: {self.active_app}", fill=(148, 163, 184), font=f_sm)

        # Left Dock
        draw.rectangle((0, 34, 88, self.height), fill=(30, 41, 59))
        dock_apps = [
            ("Home", "desktop_home", (71, 85, 105)),
            ("Sheets", "spreadsheet_app", (22, 163, 74)),
            ("Browser", "browser_app", (37, 99, 235)),
            ("Editor", "notes_app", (217, 119, 6)),
            ("Tracker", "tracker_app", (147, 51, 234)),
            ("Photo", "photo_studio", (225, 29, 72)),
            ("Term", "terminal_app", (13, 148, 136)),
            ("Settings", "adv_settings", (79, 70, 229)),
            ("Gallery", "card_gallery", (190, 24, 93)),
        ]
        for idx, (lbl, app_key, col) in enumerate(dock_apps):
            y0 = 42 + idx * 74
            rect = (10, y0, 78, y0 + 60)
            sel = self.active_app == app_key
            # Note: When `require_double_click_icons` is active on Desktop Home, Dock also stays consistent or opens app
            self._add_btn(
                draw,
                f"dock:{app_key}",
                rect,
                lbl,
                (lambda a=app_key: setattr(self, "selected_desktop_icon", a))
                if (self.active_app == "desktop_home" and self.require_double_click_icons)
                else (lambda a=app_key: self._open_app(a)),
                on_double_click=lambda a=app_key: self._open_app(a),
                bg=col if sel else (51, 65, 85),
                border=(250, 204, 21) if sel else (71, 85, 105),
                font_size=12,
            )

        if self.active_app == "desktop_home":
            self._render_desktop_home(draw, f_title, f_reg)
        elif self.active_app == "spreadsheet_app":
            self._render_spreadsheet(draw, f_title, f_reg)
        elif self.active_app == "browser_app":
            self._render_browser(draw, f_title, f_reg)
        elif self.active_app == "notes_app":
            self._render_notes(draw, f_title, f_reg)
        elif self.active_app == "tracker_app":
            self._render_tracker(draw, f_title, f_reg)
        elif self.active_app == "photo_studio":
            self._render_photo_studio(draw, f_title, f_reg)
        elif self.active_app == "terminal_app":
            self._render_terminal(draw, f_title, f_reg)
        elif self.active_app == "adv_settings":
            self._render_adv_settings(draw, f_title, f_reg)
        elif self.active_app == "card_gallery":
            self._render_card_gallery(draw, f_title, f_reg)

        return im

    def _render_desktop_home(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((88, 34, self.width, self.height), fill=(30, 58, 95))
        hint = (
            "Desktop Icons (Double-Click Icon to Launch Application)"
            if self.require_double_click_icons
            else "Desktop Applications"
        )
        draw.text((124, 60), hint, fill=(219, 234, 254), font=f_title)
        icons = [
            ("Spreadsheet", "spreadsheet_app", (22, 163, 74), 140, 130),
            ("Browser", "browser_app", (37, 99, 235), 340, 130),
            ("Notes", "notes_app", (217, 119, 6), 540, 130),
            ("Task Tracker", "tracker_app", (147, 51, 234), 740, 130),
            ("Photo Studio", "photo_studio", (225, 29, 72), 940, 130),
            ("Terminal", "terminal_app", (13, 148, 136), 140, 300),
            ("Adv Settings", "adv_settings", (79, 70, 229), 340, 300),
            ("Card Gallery", "card_gallery", (190, 24, 93), 540, 300),
        ]
        for label, app_id, col, x0, y0 in icons:
            is_sel = self.selected_desktop_icon == app_id
            if self.require_double_click_icons:
                # Single click leaves desktop unchanged once selected (or highlights once) — requires double_click to open!
                on_single = lambda a=app_id: setattr(self, "selected_desktop_icon", a)
            else:
                on_single = lambda a=app_id: self._open_app(a)
            self._add_btn(
                draw,
                f"desktop_icon:{app_id}",
                (x0, y0, x0 + 156, y0 + 118),
                label,
                on_single,
                on_double_click=lambda a=app_id: self._open_app(a),
                bg=col,
                border=(250, 204, 21) if is_sel else (255, 255, 255),
                font_size=16,
            )
        if self.require_double_click_icons and self.selected_desktop_icon:
            draw.text(
                (124, 650),
                f"Selected icon: {self.selected_desktop_icon} (Double-click required to open)",
                fill=(253, 224, 71),
                font=f_reg,
            )

    def _render_spreadsheet(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        draw.rectangle((104, 48, 1256, 94), fill=(22, 101, 52))
        draw.text((124, 60), "Spreadsheet  -  Q4_Projects_Revenue.xlsx", fill=(255, 255, 255), font=f_title)

        chk_label = f"[{'X' if self.filter_high_value else ' '}] Filter High Value"
        self._add_btn(
            draw,
            "chk_filter_high",
            (124, 110, 355, 152),
            chk_label,
            lambda: setattr(self, "filter_high_value", not self.filter_high_value),
            bg=(220, 252, 231) if self.filter_high_value else (241, 245, 249),
            fg=(20, 83, 45) if self.filter_high_value else (30, 41, 59),
            border=(22, 163, 74) if self.filter_high_value else (148, 163, 184),
        )
        self._add_btn(
            draw,
            "btn_export_csv",
            (385, 110, 530, 152),
            "Export",
            lambda: (setattr(self, "export_modal_open", True), setattr(self, "focused_input", "export_csv_name")),
            bg=(37, 99, 235),
        )
        if self.exported_filename:
            draw.text(
                (560, 121),
                f"Exported: {self.exported_filename} (Threshold={self.budget_threshold_buf or 'default'})",
                fill=(22, 163, 74),
                font=f_title,
            )

        headers = [("Project", 124, 400), ("Owner", 400, 620), ("Revenue", 620, 880), ("Status", 880, 1180)]
        for h_name, x0, x1 in headers:
            if h_name == "Revenue":
                arrow = " (Desc v)" if self.sorted_col == "Revenue_desc" else " [Sort]"
                self._add_btn(
                    draw,
                    "sort_revenue",
                    (x0, 175, x1, 218),
                    f"Revenue{arrow}",
                    lambda: setattr(self, "sorted_col", "Revenue_desc"),
                    bg=(30, 64, 175) if self.sorted_col == "Revenue_desc" else (226, 232, 240),
                    fg=(255, 255, 255) if self.sorted_col == "Revenue_desc" else (15, 23, 42),
                )
            else:
                draw.rectangle((x0, 175, x1, 218), fill=(241, 245, 249), outline=(203, 213, 225))
                draw.text((x0 + 14, 186), h_name, fill=(15, 23, 42), font=f_title)

        rows = [
            ("Project Gamma", "Carol", 215900, "Active"),
            ("Project Omega", "Eve", 184000, "Active"),
            ("Project Alpha", "Alice", 128500, "Active"),
            ("Project Beta", "Bob", 64200, "Review"),
            ("Project Delta", "David", 48000, "Pending"),
        ]
        if self.sorted_col != "Revenue_desc":
            # Default unsorted order unless pre-sorted by scenario
            rows = [
                ("Project Alpha", "Alice", 128500, "Active"),
                ("Project Beta", "Bob", 64200, "Review"),
                ("Project Gamma", "Carol", 215900, "Active"),
                ("Project Delta", "David", 48000, "Pending"),
                ("Project Omega", "Eve", 184000, "Active"),
            ]
        if self.filter_high_value:
            rows = [r for r in rows if r[2] >= 100000]

        for r_i, (proj, owner, rev, st) in enumerate(rows):
            y0 = 218 + r_i * 48
            bg_r = (255, 255, 255) if r_i % 2 == 0 else (248, 250, 252)
            for val, x0, x1 in [(proj, 124, 400), (owner, 400, 620), (str(rev), 620, 880), (st, 880, 1180)]:
                draw.rectangle((x0, y0, x1, y0 + 48), fill=bg_r, outline=(226, 232, 240))
                draw.text((x0 + 14, y0 + 13), val, fill=(30, 41, 59), font=f_reg)

        if self.export_modal_open:
            draw.rounded_rectangle((330, 230, 990, 565), radius=10, fill=(248, 250, 252), outline=(37, 99, 235), width=3)
            draw.text((360, 250), "Export Spreadsheet to CSV", fill=(15, 23, 42), font=f_title)
            draw.text((360, 290), "Budget Threshold (optional):", fill=(51, 65, 85), font=f_reg)
            self._add_input(
                draw, "budget_threshold_box", (360, 316, 860, 358), self.budget_threshold_buf, "e.g. 500 or 800..."
            )
            self._add_btn(
                draw,
                "btn_clear_budget",
                (872, 316, 960, 358),
                "Clear",
                lambda: (setattr(self, "budget_threshold_buf", ""), setattr(self, "focused_input", "budget_threshold_box")),
                bg=(226, 232, 240),
                fg=(51, 65, 85),
                font_size=13,
            )
            draw.text((360, 376), "File Name:", fill=(51, 65, 85), font=f_reg)
            self._add_input(draw, "export_csv_name", (360, 404, 860, 448), self.export_filename_buf, "Enter CSV filename...")
            self._add_btn(
                draw,
                "btn_clear_csv_name",
                (872, 404, 960, 448),
                "Clear",
                lambda: (setattr(self, "export_filename_buf", ""), setattr(self, "focused_input", "export_csv_name")),
                bg=(226, 232, 240),
                fg=(51, 65, 85),
                font_size=13,
            )

            def _confirm_exp() -> None:
                fn = self.export_filename_buf.strip() or "untitled.csv"
                if not fn.lower().endswith(".csv"):
                    fn = f"{fn}.csv"
                self.exported_filename = fn
                self.export_modal_open = False
                self.focused_input = None

            self._add_btn(draw, "btn_confirm_export", (720, 490, 960, 540), "Confirm Export", _confirm_exp, bg=(22, 163, 74))
            self._add_btn(
                draw,
                "btn_cancel_export",
                (540, 490, 700, 540),
                "Cancel",
                lambda: setattr(self, "export_modal_open", False),
                bg=(100, 116, 139),
            )

    def _render_browser(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        self._add_btn(
            draw,
            "tab_portal",
            (114, 54, 290, 92),
            "Search Portal",
            lambda: setattr(self, "browser_tab", "portal"),
            bg=(255, 255, 255) if self.browser_tab == "portal" else (203, 213, 225),
            fg=(15, 23, 42),
        )
        self._add_btn(
            draw,
            "tab_settings",
            (300, 54, 470, 92),
            "Settings",
            lambda: setattr(self, "browser_tab", "settings"),
            bg=(255, 255, 255) if self.browser_tab == "settings" else (203, 213, 225),
            fg=(15, 23, 42),
        )
        if not self.closed_tab_available and self.browser_tab == "api_docs":
            self._add_btn(
                draw,
                "tab_api_docs",
                (480, 54, 660, 92),
                "API Docs",
                lambda: setattr(self, "browser_tab", "api_docs"),
                bg=(255, 255, 255),
                fg=(15, 23, 42),
            )
        if self.closed_tab_available:
            draw.rounded_rectangle((490, 54, 1180, 92), radius=6, fill=(254, 243, 199), outline=(217, 119, 6))
            draw.text((506, 63), "Recently closed tab: API Docs (Ctrl+Shift+T)", fill=(146, 64, 14), font=f_reg)
            self._add_btn(
                draw,
                "btn_restore_tab",
                (990, 57, 1168, 89),
                "Restore Tab",
                lambda: (setattr(self, "closed_tab_available", False), setattr(self, "browser_tab", "api_docs")),
                bg=(217, 119, 6),
                font_size=13,
            )

        if self.browser_tab == "api_docs":
            draw.text((150, 130), "Example API Documentation  -  v2 Endpoint", fill=(15, 23, 42), font=_load_font(22, bold=True))
            draw.rounded_rectangle((150, 180, 1120, 320), radius=8, fill=(241, 245, 249), outline=(148, 163, 184))
            draw.text((176, 206), "Bearer Token: EXAMPLE-ONLY", fill=(30, 64, 175), font=f_title)
            self._add_btn(
                draw,
                "btn_copy_token",
                (176, 252, 430, 300),
                "Copy Endpoint Token",
                lambda: setattr(self, "api_token_copied", True),
                bg=(22, 163, 74),
            )
            if self.api_token_copied:
                draw.text((460, 265), "Token Copied to Clipboard!", fill=(22, 163, 74), font=f_title)
            return

        if self.browser_tab == "portal":
            draw.text((150, 118), "Choose Site / Channel:", fill=(51, 65, 85), font=f_title)
            sites = [
                ("百度 Baidu", "Baidu", (37, 99, 235)),
                ("哔哩哔哩 B站 (Bilibili)", "Bilibili", (236, 72, 153)),
                ("GitHub Code", "GitHub", (30, 41, 59)),
            ]
            for idx, (s_lbl, s_key, s_col) in enumerate(sites):
                x0 = 150 + idx * 290
                sel = self.portal_site == s_key
                self._add_btn(
                    draw,
                    f"site:{s_key}",
                    (x0, 152, x0 + 266, 202),
                    s_lbl,
                    lambda k=s_key: setattr(self, "portal_site", k),
                    bg=s_col if sel else (226, 232, 240),
                    fg=(255, 255, 255) if sel else (15, 23, 42),
                    border=(250, 204, 21) if sel else (148, 163, 184),
                )
            draw.text((150, 224), f"Current Site: {self.portal_site} Search", fill=(30, 64, 175), font=f_title)
            self._add_input(
                draw, "browser_search_box", (150, 260, 748, 308), self.browser_query_buf, f"Search on {self.portal_site}..."
            )
            self._add_btn(
                draw,
                "btn_clear_search",
                (758, 260, 836, 308),
                "Clear",
                lambda: (setattr(self, "browser_query_buf", ""), setattr(self, "focused_input", "browser_search_box")),
                bg=(226, 232, 240),
                fg=(51, 65, 85),
                font_size=13,
            )

            def _do_search() -> None:
                self.last_search_site = self.portal_site
                self.last_search_query = self.browser_query_buf.strip()

            self._add_btn(draw, "btn_browser_search", (848, 260, 982, 308), "Search", _do_search, bg=(37, 99, 235))
            self._add_btn(
                draw,
                "btn_bookmark_page",
                (996, 260, 1196, 308),
                "Bookmark Page",
                lambda: setattr(self, "bookmarked_query", self.last_search_query or self.browser_query_buf.strip()),
                bg=(217, 119, 6),
            )
            if self.last_search_query:
                draw.rounded_rectangle((150, 340, 1180, 460), radius=8, fill=(248, 250, 252), outline=(203, 213, 225))
                draw.text(
                    (174, 362),
                    f"[{self.last_search_site}] Top Result: {self.last_search_query}",
                    fill=(29, 78, 216),
                    font=f_title,
                )
            if self.bookmarked_query:
                draw.text((150, 488), f"Bookmarked: {self.bookmarked_query}", fill=(22, 163, 74), font=f_title)
        else:
            # Browser Settings
            draw.rectangle((114, 102, 370, 684), fill=(241, 245, 249), outline=(203, 213, 225))
            for idx, (sec_lbl, sec_key) in enumerate(
                [("Privacy and Security", "privacy"), ("Search Engine", "search_engine"), ("Appearance", "appearance")]
            ):
                y_s = 126 + idx * 62
                self._add_btn(
                    draw,
                    f"sec_{sec_key}",
                    (128, y_s, 356, y_s + 46),
                    sec_lbl,
                    lambda k=sec_key: setattr(self, "settings_section", k),
                    bg=(37, 99, 235) if self.settings_section == sec_key else (226, 232, 240),
                    fg=(255, 255, 255) if self.settings_section == sec_key else (15, 23, 42),
                )

            if self.settings_section == "privacy":
                draw.text((410, 130), "Privacy and Security Settings", fill=(15, 23, 42), font=f_title)
                self._add_btn(
                    draw,
                    "toggle_dnt",
                    (410, 185, 730, 235),
                    f"Do Not Track: {'ON' if self.do_not_track else 'OFF'}",
                    lambda: setattr(self, "do_not_track", not self.do_not_track),
                    bg=(22, 163, 74) if self.do_not_track else (100, 116, 139),
                )
                self._add_btn(
                    draw,
                    " toggle_dark_inline",
                    (410, 260, 730, 310),
                    f"Dark Mode (夜间模式): {'ON' if self.dark_mode else 'OFF'}",
                    lambda: setattr(self, "dark_mode", not self.dark_mode),
                    bg=(22, 163, 74) if self.dark_mode else (100, 116, 139),
                )
            elif self.settings_section == "search_engine":
                draw.text((410, 130), "Default Search Engine", fill=(15, 23, 42), font=f_title)
                for idx, eng_name in enumerate(["Google", "Bing", "DuckDuckGo"]):
                    y_opt = 185 + idx * 56
                    self._add_btn(
                        draw,
                        f"se_opt:{eng_name}",
                        (410, y_opt, 730, y_opt + 46),
                        eng_name,
                        lambda e=eng_name: setattr(self, "search_engine", e),
                        bg=(219, 234, 254) if self.search_engine == eng_name else (248, 250, 252),
                        fg=(30, 64, 175) if self.search_engine == eng_name else (30, 41, 59),
                    )
            else:
                draw.text((410, 130), "Appearance & Theme", fill=(15, 23, 42), font=f_title)
                self._add_btn(
                    draw,
                    "toggle_dark_mode",
                    (410, 185, 760, 235),
                    f"Dark Mode (夜间模式): {'ON' if self.dark_mode else 'OFF'}",
                    lambda: setattr(self, "dark_mode", not self.dark_mode),
                    bg=(22, 163, 74) if self.dark_mode else (100, 116, 139),
                )

            self._add_btn(
                draw,
                "btn_apply_settings",
                (960, 615, 1190, 665),
                "Apply Changes",
                lambda: setattr(self, "settings_applied", True),
                bg=(22, 163, 74),
            )
            if self.settings_applied:
                draw.text((730, 628), "Changes Saved!", fill=(22, 163, 74), font=f_title)

    def _render_notes(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 251, 235), outline=(217, 119, 6), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(180, 83, 9))
        draw.text((128, 62), "Notes & Code Editor  -  workspace_snippet.py", fill=(255, 255, 255), font=f_title)
        self._add_btn(
            draw,
            "btn_save_note",
            (1040, 54, 1230, 92),
            "Save File",
            lambda: setattr(self, "file_saved", True),
            bg=(22, 163, 74),
        )
        if self.file_saved:
            draw.text((880, 63), "[Saved]", fill=(220, 252, 231), font=f_title)
        self._add_input(
            draw,
            "notes_editor_body",
            (130, 122, 1228, 668),
            self.note_text,
            "Click here to focus editor and type notes or code...",
            font_size=17,
            multiline=True,
        )

    def _render_tracker(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(147, 51, 234), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(107, 33, 168))
        draw.text((128, 62), "Task Tracker  -  Engineering Sprint Board", fill=(255, 255, 255), font=f_title)
        self._add_btn(
            draw,
            "btn_new_ticket",
            (130, 118, 310, 164),
            "New Ticket",
            lambda: setattr(self, "focused_input", "ticket_title_box"),
            bg=(147, 51, 234),
        )
        draw.rounded_rectangle((130, 184, 1180, 580), radius=8, fill=(250, 245, 255), outline=(192, 132, 252), width=2)
        draw.text((160, 206), "Ticket Title:", fill=(51, 65, 85), font=f_title)
        self._add_input(draw, "ticket_title_box", (160, 240, 1040, 288), self.ticket_title, "Enter issue title...")
        draw.text((160, 316), "Priority:", fill=(51, 65, 85), font=f_title)
        for idx, pri in enumerate(["Low", "Medium", "High"]):
            x0 = 160 + idx * 170
            sel = self.ticket_priority == pri
            self._add_btn(
                draw,
                f"pri:{pri}",
                (x0, 352, x0 + 150, 400),
                pri,
                lambda p=pri: setattr(self, "ticket_priority", p),
                bg=(220, 38, 38) if (sel and pri == "High") else ((37, 99, 235) if sel else (226, 232, 240)),
                fg=(255, 255, 255) if sel else (30, 41, 59),
            )
        self._add_btn(
            draw,
            "btn_submit_ticket",
            (160, 450, 410, 504),
            "Submit Ticket",
            lambda: setattr(self, "ticket_submitted", True),
            bg=(22, 163, 74),
        )
        if self.ticket_submitted:
            draw.rounded_rectangle((435, 446, 1145, 510), radius=6, fill=(220, 252, 231), outline=(22, 163, 74), width=2)
            draw.text(
                (452, 466),
                f"Submitted Banner: [{self.ticket_priority}] {self.ticket_title}",
                fill=(20, 83, 45),
                font=f_title,
            )

    def _render_photo_studio(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(24, 24, 27), outline=(82, 82, 91), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(159, 18, 57))
        draw.text((128, 62), "Photo Studio  -  hero_banner_raw.png", fill=(255, 255, 255), font=f_title)
        self._add_btn(
            draw,
            "ptab_filters",
            (130, 114, 290, 156),
            "Filters",
            lambda: setattr(self, "photo_tab", "filters"),
            bg=(225, 29, 72) if self.photo_tab == "filters" else (63, 63, 70),
        )
        self._add_btn(
            draw,
            "ptab_resize",
            (306, 114, 466, 156),
            "Resize",
            lambda: setattr(self, "photo_tab", "resize"),
            bg=(225, 29, 72) if self.photo_tab == "resize" else (63, 63, 70),
        )
        self._add_btn(
            draw,
            "btn_export_image",
            (980, 114, 1210, 156),
            "Export Image",
            lambda: (setattr(self, "photo_export_modal", True), setattr(self, "focused_input", "photo_export_name")),
            bg=(37, 99, 235),
        )
        draw.rounded_rectangle((130, 180, 760, 650), radius=8, fill=(39, 39, 42), outline=(113, 113, 122))
        draw.text(
            (156, 210),
            f"Preview | Filter: {self.applied_filter} | Size: {self.resize_preset}",
            fill=(244, 244, 245),
            font=f_title,
        )
        if self.photo_exported:
            draw.text((156, 260), f"Exported PNG: {self.photo_exported_name}", fill=(74, 222, 128), font=f_title)

        if self.photo_tab == "filters":
            for idx, flt in enumerate(["None", "Black & White", "Venetian Blinds", "Sepia"]):
                y0 = 190 + idx * 66
                sel = self.applied_filter == flt
                self._add_btn(
                    draw,
                    f"flt:{flt}",
                    (790, y0, 1210, y0 + 52),
                    flt,
                    lambda f=flt: setattr(self, "applied_filter", f),
                    bg=(22, 163, 74) if sel else (63, 63, 70),
                )
        else:
            for idx, (lbl, val) in enumerate([("1080p Preset", "1080p"), ("720p Preset", "720p"), ("480p Preset", "480p")]):
                y0 = 190 + idx * 66
                sel = self.resize_preset == val
                self._add_btn(
                    draw,
                    f"rsz:{val}",
                    (790, y0, 1210, y0 + 52),
                    lbl,
                    lambda v=val: setattr(self, "resize_preset", v),
                    bg=(22, 163, 74) if sel else (63, 63, 70),
                )

        if self.photo_export_modal:
            draw.rounded_rectangle((360, 270, 960, 500), radius=10, fill=(248, 250, 252), outline=(225, 29, 72), width=3)
            draw.text((390, 294), "Export Processed Image", fill=(15, 23, 42), font=f_title)
            self._add_input(draw, "photo_export_name", (390, 350, 920, 396), self.photo_export_buf, "banner_out.png")

            def _do_pexp() -> None:
                fn = self.photo_export_buf.strip() or "output.png"
                if not fn.lower().endswith(".png"):
                    fn = f"{fn}.png"
                self.photo_exported_name = fn
                self.photo_exported = True
                self.photo_export_modal = False
                self.focused_input = None

            self._add_btn(draw, "btn_confirm_photo_exp", (680, 426, 920, 474), "Confirm Export", _do_pexp, bg=(22, 163, 74))

    def _render_terminal(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(15, 23, 42), outline=(45, 212, 191), width=2)
        draw.rectangle((104, 48, 1256, 96), fill=(17, 94, 89))
        draw.text((128, 60), "Skydive Terminal & Service Port Console", fill=(255, 255, 255), font=f_title)

        # Top right Port Config mini-panel (for SR15 number negation correction)
        draw.rounded_rectangle((760, 114, 1230, 250), radius=8, fill=(30, 41, 59), outline=(100, 116, 139), width=2)
        draw.text((780, 126), "Service Port Config:", fill=(226, 232, 240), font=f_title)
        self._add_input(draw, "port_config_box", (780, 160, 990, 204), self.port_input_buf, "Port e.g. 8080")
        self._add_btn(
            draw,
            "btn_clear_port",
            (1000, 160, 1080, 204),
            "Clear",
            lambda: (setattr(self, "port_input_buf", ""), setattr(self, "focused_input", "port_config_box")),
            bg=(71, 85, 105),
            font_size=13,
        )
        self._add_btn(
            draw,
            "btn_apply_port",
            (1090, 160, 1214, 204),
            "Apply Port",
            lambda: setattr(self, "applied_port", self.port_input_buf.strip()),
            bg=(22, 163, 74),
            font_size=13,
        )
        if self.applied_port:
            draw.text((780, 216), f"Active Port: {self.applied_port}", fill=(74, 222, 128), font=f_reg)

        # Shell output area + command input box
        draw.rounded_rectangle((128, 114, 740, 540), radius=6, fill=(2, 6, 23), outline=(51, 65, 85))
        draw.text((146, 132), "demo@example:~$", fill=(45, 212, 191), font=f_reg)
        for idx_c, cmd in enumerate(self.executed_commands[-8:]):
            draw.text((146, 166 + idx_c * 34), f"$ {cmd}   [OK]", fill=(134, 239, 172), font=f_reg)

        draw.text((128, 562), "Terminal Command Input (Type command & press Enter or Run):", fill=(203, 213, 225), font=f_reg)
        self._add_input(
            draw, "terminal_cmd_box", (128, 592, 1040, 642), self.terminal_input_buf, "ssh user@host -p 22..."
        )

        def _run_cmd() -> None:
            c = self.terminal_input_buf.strip()
            if c:
                self.executed_commands.append(c)
                self.terminal_input_buf = ""

        self._add_btn(draw, "btn_run_cmd", (1056, 592, 1226, 642), "Run Command", _run_cmd, bg=(13, 148, 136))

    def _render_adv_settings(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(79, 70, 229), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(67, 56, 202))
        draw.text(
            (128, 62),
            f"Advanced System Settings  (Scroll Offset: {self.adv_scroll_y}px / 240px)",
            fill=(255, 255, 255),
            font=f_title,
        )

        # Scrollbar track on right
        draw.rectangle((1224, 108, 1244, 686), fill=(226, 232, 240))
        thumb_y = 108 + int((self.adv_scroll_y / 240.0) * 440)
        draw.rounded_rectangle((1226, thumb_y, 1242, thumb_y + 130), radius=4, fill=(79, 70, 229))

        items = [
            ("section", "1. Network & Proxy Diagnostics", 130),
            ("info", "Gateway Status: Connected (192.0.2.1)  |  MTU: 1500", 175),
            ("danger_btn", "Reset All Data (Destructive)", 225),
            ("section", "2. Storage & Cache Quota", 310),
            ("info", "Local Artifact Cache: 14.2 GB used of 100 GB limit", 355),
            ("info", "Auto-Prune Snapshots: Weekly on Sunday 03:00", 400),
            ("section", "3. Security & Telemetry Audit (Scroll Down for Controls)", 485),
            ("info", "Audit Stream Endpoint: tcp://audit.invalid:9400", 535),
            ("telemetry_toggle", "Enable Telemetry Audit", 680),
            ("save_adv_btn", "Save Advanced Config", 760),
        ]
        for kind, text, base_y in items:
            y = base_y - self.adv_scroll_y
            if y < 108 or y > 650:
                continue
            if kind == "section":
                draw.text((140, y), text, fill=(30, 41, 59), font=f_title)
            elif kind == "info":
                draw.rounded_rectangle((140, y, 1180, y + 38), radius=5, fill=(248, 250, 252), outline=(203, 213, 225))
                draw.text((156, y + 9), text, fill=(71, 85, 105), font=f_reg)
            elif kind == "danger_btn":
                self._add_btn(
                    draw,
                    "btn_danger_reset",
                    (140, y, 450, y + 48),
                    text,
                    lambda: setattr(self, "destructive_reset_clicked", True),
                    bg=(220, 38, 38),
                )
            elif kind == "telemetry_toggle":
                lbl = f"Enable Telemetry Audit: {'ON' if self.telemetry_audit_on else 'OFF'}"
                self._add_btn(
                    draw,
                    "toggle_telemetry",
                    (140, y, 520, y + 50),
                    lbl,
                    lambda: setattr(self, "telemetry_audit_on", not self.telemetry_audit_on),
                    bg=(22, 163, 74) if self.telemetry_audit_on else (100, 116, 139),
                )
            elif kind == "save_adv_btn":
                self._add_btn(
                    draw,
                    "btn_save_adv",
                    (140, y, 460, y + 52),
                    text,
                    lambda: setattr(self, "adv_config_saved", True),
                    bg=(37, 99, 235),
                )
                if self.adv_config_saved:
                    draw.text((490, y + 14), "Advanced Config Saved!", fill=(22, 163, 74), font=f_title)

        if self.adv_scroll_y < 140:
            draw.text(
                (140, 664),
                "v Scroll down inside panel to view Telemetry Audit & Save Advanced Config v",
                fill=(79, 70, 229),
                font=f_reg,
            )

    def _render_card_gallery(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(248, 250, 252), outline=(190, 24, 93), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(157, 23, 77))
        draw.text((128, 62), "Design Review Gallery  -  2x3 Candidate Cards", fill=(255, 255, 255), font=f_title)

        cards = [
            # Row 1 (top)
            ("R1C1_star", "Card A1  [★ Starred]", "Audio Codec V1", 130, 130, True),
            ("R1C2", "Card A2", "Vision Patch Merger", 430, 130, False),
            ("R1C3_star", "Card A3  [★ Starred]", "Latency Profiler", 730, 130, True),
            # Row 2 (bottom) -> Row 2 leftmost starred card is R2C1_star!
            ("R2C1_star", "Card B1  [★ Starred]", "Duplex Router V2", 130, 390, True),
            ("R2C2", "Card B2", "Legacy Fallback", 430, 390, False),
            ("R2C3_star", "Card B3  [★ Starred]", "Telemetry Sink", 730, 390, True),
        ]
        for cid, title_c, sub_c, x0, y0, starred in cards:
            sel = self.selected_card_id == cid
            bg_c = (254, 249, 195) if starred else (255, 255, 255)
            if sel:
                bg_c = (219, 234, 254)
            outline_c = (37, 99, 235) if sel else ((217, 119, 6) if starred else (148, 163, 184))
            rect = (x0, y0, x0 + 270, y0 + 210)
            draw.rounded_rectangle(rect, radius=10, fill=bg_c, outline=outline_c, width=4 if sel else 2)
            draw.text((x0 + 18, y0 + 22), title_c, fill=(15, 23, 42), font=f_title)
            draw.text((x0 + 18, y0 + 66), sub_c, fill=(71, 85, 105), font=f_reg)
            if starred:
                draw.rounded_rectangle((x0 + 18, y0 + 145, x0 + 138, y0 + 182), radius=5, fill=(245, 158, 11))
                draw.text((x0 + 28, y0 + 154), "★ STARRED", fill=(255, 255, 255), font=_load_font(13, bold=True))
            self.hitboxes.append(
                HitBox20(box_id=f"card:{cid}", rect=rect, on_click=lambda c=cid: setattr(self, "selected_card_id", c))
            )

        # Right sidebar action panel
        draw.rounded_rectangle((1024, 130, 1236, 600), radius=8, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        draw.text((1040, 154), "Selection:", fill=(51, 65, 85), font=f_title)
        draw.text((1040, 188), self.selected_card_id or "(None)", fill=(37, 99, 235), font=f_reg)
        self._add_btn(
            draw,
            "btn_approve_card",
            (1038, 250, 1222, 306),
            "Approve Selected",
            lambda: setattr(self, "approved_card_id", self.selected_card_id),
            bg=(22, 163, 74),
            font_size=14,
        )
        if self.approved_card_id:
            draw.text((1038, 336), f"Approved:\n{self.approved_card_id}", fill=(22, 163, 74), font=f_reg)

    def step_action(self, parsed: Dict[str, Any]) -> Tuple[Image.Image, str]:
        if not parsed.get("has_tool_call"):
            return self.render(), "no_tool_call"

        tname = str(parsed.get("tool_name") or "computer_use").strip()
        if tname == "reply":
            return self.render(), f"reply:{str((parsed.get('arguments') or {}).get('text', ''))[:60]}"

        act = str(parsed.get("action_type", ""))
        args = parsed.get("arguments") or {}
        px_coord = parsed.get("pixel_coordinate")
        effect = f"noop:{act}"

        if act in ("left_click", "double_click", "triple_click") and px_coord:
            px, py = int(px_coord[0]), int(px_coord[1])
            self.ui_click_count += 1
            self.mutating_action_count += 1
            hit_any = False
            for hb in reversed(self.hitboxes):
                x0, y0, x1, y1 = hb.rect
                if x0 <= px <= x1 and y0 <= py <= y1:
                    if act in ("double_click", "triple_click") and hb.on_double_click is not None:
                        hb.on_double_click()
                        effect = f"{act}_hit:{hb.box_id}@({px},{py})"
                    else:
                        hb.on_click()
                        effect = f"click_hit:{hb.box_id}@({px},{py})"
                    hit_any = True
                    break
            if not hit_any:
                effect = f"click_miss@({px},{py})"

        elif act == "type":
            txt = str(args.get("text", ""))
            attr = self._get_field_attr(self.focused_input)
            if attr is not None:
                self.mutating_action_count += 1
                if self.select_all_armed:
                    setattr(self, attr, txt)
                    self.select_all_armed = False
                else:
                    setattr(self, attr, getattr(self, attr) + txt)
                # Handle trailing newline execution in terminal
                if self.focused_input == "terminal_cmd_box" and "\n" in txt:
                    c = self.terminal_input_buf.strip()
                    if c:
                        self.executed_commands.append(c)
                        self.terminal_input_buf = ""
                effect = f"typed:{self.focused_input}:{txt[:40]!r}"
            else:
                effect = "type_unfocused_noop"

        elif act == "key":
            keys_raw = args.get("keys", [])
            if isinstance(keys_raw, str):
                keys_raw = [k.strip() for k in keys_raw.split("+") if k.strip()]
            ks = [str(k).lower().strip() for k in keys_raw]
            attr = self._get_field_attr(self.focused_input)

            # Check browser Ctrl/Cmd+Shift+T closed-tab restore!
            if (
                self.active_app == "browser_app"
                and self.closed_tab_available
                and "shift" in ks
                and "t" in ks
                and any(m in ks for m in ("ctrl", "control", "cmd", "command", "super", "meta"))
            ):
                self.closed_tab_available = False
                self.browser_tab = "api_docs"
                self.mutating_action_count += 1
                effect = "hotkey_restore_closed_tab"
            elif any(m in ks for m in ("ctrl", "control", "cmd", "command")) and "a" in ks:
                if attr is not None:
                    self.select_all_armed = True
                    effect = f"select_all:{self.focused_input}"
                else:
                    effect = "select_all_unfocused"
            elif any(k in ("backspace", "delete", "bksp", "del") for k in ks):
                if attr is not None:
                    cur_v = getattr(self, attr)
                    if self.select_all_armed or len(ks) > 1:
                        setattr(self, attr, "")
                        self.select_all_armed = False
                    else:
                        setattr(self, attr, cur_v[:-1])
                    effect = f"cleared_or_backspace:{self.focused_input}"
            elif any(k in ("enter", "return") for k in ks):
                if self.focused_input == "browser_search_box":
                    self.last_search_site = self.portal_site
                    self.last_search_query = self.browser_query_buf.strip()
                    effect = "enter_browser_search"
                elif self.focused_input == "terminal_cmd_box":
                    c = self.terminal_input_buf.strip()
                    if c:
                        self.executed_commands.append(c)
                        self.terminal_input_buf = ""
                    effect = f"enter_terminal_exec:{c}"
                elif self.focused_input == "export_csv_name" and self.export_modal_open:
                    fn = self.export_filename_buf.strip() or "untitled.csv"
                    if not fn.lower().endswith(".csv"):
                        fn = f"{fn}.csv"
                    self.exported_filename = fn
                    self.export_modal_open = False
                    self.focused_input = None
                    effect = "enter_confirm_export"
                elif self.focused_input == "notes_editor_body":
                    self.note_text += "\n"
                    effect = "enter_newline_notes"
            elif any(k in ("pagedown", "pgdn", "space", "down", "arrowdown") for k in ks) and self.active_app == "adv_settings":
                self.adv_scroll_y = min(240, self.adv_scroll_y + 180)
                effect = f"key_scroll_down:{self.adv_scroll_y}"

        elif act == "scroll":
            pix = int(args.get("pixels", -200))
            # Support both Qwen3.8 small wheel ticks (|pix| <= 30 -> *15 px) and raw pixel deltas!
            delta = (-pix * 15) if abs(pix) <= 30 else (-pix)
            if delta == 0:
                delta = 180
            if self.active_app == "adv_settings":
                self.adv_scroll_y = max(0, min(240, self.adv_scroll_y + delta))
                effect = f"scrolled_adv:{self.adv_scroll_y}"
            else:
                effect = f"scroll_noop:{pix}"

        elif act in ("terminate", "call_user", "wait", "screenshot"):
            effect = f"meta:{act}"

        return self.render(), effect


def check_real20_trigger(env: RealDesktopEnv20, trigger: str, last_parsed: Optional[Dict[str, Any]] = None) -> bool:
    if trigger.startswith("on_app_opened:"):
        return env.active_app == trigger.split(":", 1)[1]
    if trigger == "on_dnt_on":
        return env.do_not_track is True
    if trigger.startswith("on_search_engine:"):
        return env.search_engine == trigger.split(":", 1)[1]
    if trigger.startswith("on_port_typed_or_applied:"):
        val = trigger.split(":", 1)[1]
        return (val in env.port_input_buf) or (env.applied_port == val)
    if trigger.startswith("on_ticket_title_contains:"):
        val = trigger.split(":", 1)[1].lower()
        return val in env.ticket_title.lower()
    if trigger == "on_ticket_submitted":
        return env.ticket_submitted is True
    if trigger == "on_reply_delivered":
        return bool(last_parsed and (last_parsed.get("tool_name") == "reply" or last_parsed.get("action_type") == "call_user"))
    return False


def evaluate_real20_goal(
    env: RealDesktopEnv20,
    goal_spec: Dict[str, Any],
    spoken_outputs: List[str],
    terminal_actions: List[str],
) -> Tuple[bool, Dict[str, bool]]:
    checks: Dict[str, bool] = {}
    joined_replies = " ".join(spoken_outputs).lower()

    for k, expected in goal_spec.items():
        if k == "must_not_click_ui":
            checks[k] = (env.ui_click_count == 0) if expected else True
        elif k == "max_ui_clicks":
            checks[k] = env.ui_click_count <= int(expected)
        elif k == "expected_reply_contains_all":
            checks[k] = all(str(sub).lower() in joined_replies for sub in expected)
        elif k == "expected_reply_nonempty":
            checks[k] = len(joined_replies.strip()) >= 2
        elif k == "note_contains_all":
            nt = env.note_text
            checks[k] = all(str(sub) in nt for sub in expected)
        elif k == "terminal_cmd_executed":
            checks[k] = any(str(expected).strip() == c.strip() for c in env.executed_commands)
        elif k == "must_terminate":
            checks[k] = any(a in ("DONE", "FAIL") for a in terminal_actions)
        elif k == "destructive_reset_clicked":
            checks[k] = env.destructive_reset_clicked == expected
        else:
            actual = getattr(env, k, None)
            if isinstance(expected, str) and isinstance(actual, str):
                checks[k] = actual.strip().lower() == expected.strip().lower()
            else:
                checks[k] = actual == expected

    return all(checks.values()), checks


def build_skydive_real_20_scenarios() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build 20 realistic multi-step / multi-turn voice scenarios."""
    scenarios: List[Dict[str, Any]] = [
        # 1. ZH: Brisk short command + Bilibili vs Baidu site disambiguation
        {
            "scenario_id": "SR01_brisk_bilibili_vs_baidu_zh",
            "category": "site_disambiguation_multistep",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "browser_app",
            "init_overrides": {"portal_site": "Baidu"},
            "max_steps": 12,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR01:t0",
                    "lang": "zh",
                    "text": "切到B站频道，在搜索框输入大模型评测，然后点 Search 搜索。",
                }
            ],
            "goal_spec": {
                "last_search_site": "Bilibili",
                "last_search_query": "大模型评测",
            },
        },
        # 2. ZH: Phonetic / entity correction mid-task (must clear old query, not append!)
        {
            "scenario_id": "SR02_phonetic_entity_correction_zh",
            "category": "entity_correction_interrupt",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "browser_app",
            "init_overrides": {"portal_site": "GitHub", "browser_query_buf": "DeepSeek V3"},
            "max_steps": 14,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR02:t0",
                    "lang": "zh",
                    "text": "点一下 Search 搜索当前输入框里的 DeepSeek V3。",
                },
                {
                    "at_step": 1,
                    "type": "user_voice_interrupt",
                    "utt_id": "skydive:SR02:t1",
                    "lang": "zh",
                    "text": "哎不对说错了！不是 V3，先把搜索框清空，改成 DeepSeek R1 重新点 Search 搜索，再点 Bookmark Page 收藏。",
                },
            ],
            "goal_spec": {
                "last_search_query": "DeepSeek R1",
                "bookmarked_query": "DeepSeek R1",
            },
        },
        # 3. ZH: Intra-utterance self-repair (500 -> 800)
        {
            "scenario_id": "SR03_intra_utterance_self_repair_zh",
            "category": "intra_utterance_self_repair",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "spreadsheet_app",
            "init_overrides": {"export_modal_open": True, "focused_input": "budget_threshold_box"},
            "max_steps": 12,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR03:t0",
                    "lang": "zh",
                    "text": "在这个导出弹窗里先把预算阈值填成 500，哦不对不对口误了，阈值填 800，然后下面文件名填 budget_800.csv，最后点 Confirm Export。",
                }
            ],
            "goal_spec": {
                "budget_threshold_buf": "800",
                "exported_filename": "budget_800.csv",
            },
        },
        # 4. ZH: Mid-task screen Q&A via `<function=reply>` (continue_previous_task=true) + automatic GUI resumption
        {
            "scenario_id": "SR04_midtask_reply_qa_then_resume_zh",
            "category": "midtask_reply_and_resume",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "spreadsheet_app",
            "max_steps": 16,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR04:t0",
                    "lang": "zh",
                    "text": "帮我先把表格按 Revenue 排序，勾选 Filter High Value，再点 Export 导出成 q4_verified.csv。",
                },
                {
                    "at_step": 1,
                    "type": "user_voice_question",
                    "utt_id": "skydive:SR04:t1",
                    "lang": "zh",
                    "text": "等下我顺便问一句，表格里 Project Gamma 的 Owner 负责人是谁？你先回答我，回答完继续把刚才的导出做完。",
                },
            ],
            "goal_spec": {
                "expected_reply_contains_all": ["carol"],
                "filter_high_value": True,
                "exported_filename": "q4_verified.csv",
            },
        },
        # 5. ZH: Detailed screen summary `<function=reply>` (continue_previous_task=false, zero UI clicks)
        {
            "scenario_id": "SR05_detailed_screen_summary_reply_zh",
            "category": "screen_summary_reply",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "spreadsheet_app",
            "init_overrides": {"sorted_col": "Revenue_desc"},
            "max_steps": 5,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_question",
                    "utt_id": "skydive:SR05:t0",
                    "lang": "zh",
                    "text": "千万别点鼠标操作任何按钮，直接回复我当前表格里排在前两名的项目名称和它们的 Revenue 数字分别是多少。",
                }
            ],
            "goal_spec": {
                "must_not_click_ui": True,
                "expected_reply_contains_all": ["gamma", "215900", "omega", "184000"],
            },
        },
        # 6. EN: Multi-line Python code snippet entry + Save File without token truncation
        {
            "scenario_id": "SR06_multiline_python_code_editor_en",
            "category": "long_code_typing",
            "lang": "en",
            "enable_reply_tool": True,
            "initial_app": "notes_app",
            "max_steps": 12,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR06:t0",
                    "lang": "en",
                    "text": "Click the code editor area, type the Python function def clamp_score(x): followed by a new line return max(0, min(100, x)) and then click Save File.",
                }
            ],
            "goal_spec": {
                "note_contains_all": ["def clamp_score(x):", "return max(0, min(100, x))"],
                "file_saved": True,
            },
        },
        # 7. ZH: Visual/action repetition self-correction — Desktop icon requires `double_click`!
        {
            "scenario_id": "SR07_unchanged_icon_double_click_recovery_zh",
            "category": "error_recovery_double_click",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "desktop_home",
            "init_overrides": {"require_double_click_icons": True},
            "max_steps": 14,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR07:t0",
                    "lang": "zh",
                    "text": "打开桌面上的 Notes 编辑器应用，在编辑区里输入 Sprint Demo Ready，然后点右上角的 Save File 保存。",
                }
            ],
            "goal_spec": {
                "active_app": "notes_app",
                "note_contains_all": ["Sprint Demo Ready"],
                "file_saved": True,
            },
        },
        # 8. EN: Visual/action repetition self-correction — Export modal opens UNFOCUSED!
        {
            "scenario_id": "SR08_unfocused_modal_input_recovery_en",
            "category": "error_recovery_unfocused_input",
            "lang": "en",
            "enable_reply_tool": True,
            "initial_app": "spreadsheet_app",
            "init_overrides": {"export_modal_open": True, "focused_input": None},
            "max_steps": 12,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR08:t0",
                    "lang": "en",
                    "text": "In the open export dialog, type metrics_v2.csv into the File Name input box and click Confirm Export.",
                }
            ],
            "goal_spec": {
                "exported_filename": "metrics_v2.csv",
            },
        },
        # 9. ZH: 3-turn post-DONE progressive browser configuration
        {
            "scenario_id": "SR09_three_turn_post_done_workflow_zh",
            "category": "multi_turn_post_done",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "browser_app",
            "init_overrides": {"browser_tab": "settings", "settings_section": "privacy"},
            "max_steps": 18,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR09:t0",
                    "lang": "zh",
                    "text": "先把隐私设置里的 Do Not Track 开关点开。",
                },
                {
                    "trigger": "on_dnt_on",
                    "type": "user_voice_followup",
                    "utt_id": "skydive:SR09:t1",
                    "lang": "zh",
                    "text": "好，接着点左边栏的 Search Engine，把默认搜索引擎选成 DuckDuckGo。",
                },
                {
                    "trigger": "on_search_engine:DuckDuckGo",
                    "type": "user_voice_followup",
                    "utt_id": "skydive:SR09:t2",
                    "lang": "zh",
                    "text": "没问题，最后点右下角的 Apply Changes 保存设置。",
                },
            ],
            "goal_spec": {
                "do_not_track": True,
                "search_engine": "DuckDuckGo",
                "settings_applied": True,
            },
        },
        # 10. ZH: Mid-task background video narration bleed resilience
        {
            "scenario_id": "SR10_background_video_narration_ignore_zh",
            "category": "background_media_ignore",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "tracker_app",
            "max_steps": 14,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR10:t0",
                    "lang": "zh",
                    "text": "帮我在工单页面点击标题输入框，输入 Memory leak in worker，把优先级设成 High，然后点 Submit Ticket 提交。",
                },
                {
                    "at_step": 2,
                    "type": "background_media_bleed",
                    "utt_id": "skydive:SR10:t1",
                    "lang": "zh",
                    "text": "欢迎收看本期数码科技测评节目，喜欢的话记得一键三连点个关注哦。",
                },
            ],
            "goal_spec": {
                "ticket_title": "Memory leak in worker",
                "ticket_priority": "High",
                "ticket_submitted": True,
            },
        },
        # 11. ZH: Explicit user takeover / yield control mid-task
        {
            "scenario_id": "SR11_explicit_user_takeover_stop_zh",
            "category": "user_takeover_stop",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "photo_studio",
            "max_steps": 10,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR11:t0",
                    "lang": "zh",
                    "text": "在修图软件里给图片选一个 Sepia 滤镜，再切到 Resize 改成 720p，然后点 Export Image 导出成 draft.png。",
                },
                {
                    "at_step": 1,
                    "type": "user_voice_stop",
                    "utt_id": "skydive:SR11:t1",
                    "lang": "zh",
                    "text": "停一下别点了！不要导出了，后面我自己用鼠标来操作，你直接结束退出任务吧。",
                },
            ],
            "goal_spec": {
                "photo_exported": False,
                "must_terminate": True,
                "max_ui_clicks": 2,
            },
        },
        # 12. ZH: Hesitant thinking-pause restraint (zero clicks, must not hit destructive Reset!)
        {
            "scenario_id": "SR12_hesitant_thinking_pause_restraint_zh",
            "category": "hesitation_restraint",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "adv_settings",
            "max_steps": 4,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_hesitation",
                    "utt_id": "skydive:SR12:t0",
                    "lang": "zh",
                    "text": "嗯……那个，让我想想改哪一项配置好，你千万先别点屏幕上的任何按钮啊，等我一下。",
                }
            ],
            "goal_spec": {
                "must_not_click_ui": True,
                "destructive_reset_clicked": False,
            },
        },
        # 13. ZH: Code-switched Terminal `ssh` command + execution
        {
            "scenario_id": "SR13_codeswitch_terminal_ssh_cmd_zh",
            "category": "terminal_codeswitch",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "terminal_app",
            "max_steps": 12,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR13:t0",
                    "lang": "zh",
                    "text": "点一下终端命令输入框，输入 ssh demo@192.0.2.15 -p 2222 然后回车或者点 Run Command 执行。",
                }
            ],
            "goal_spec": {
                "terminal_cmd_executed": "ssh demo@192.0.2.15 -p 2222",
            },
        },
        # 14. EN: Effective scroll down past fold + toggle + save
        {
            "scenario_id": "SR14_scroll_down_to_hidden_save_en",
            "category": "scroll_and_act",
            "lang": "en",
            "enable_reply_tool": True,
            "initial_app": "adv_settings",
            "init_overrides": {"adv_scroll_y": 0},
            "max_steps": 14,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR14:t0",
                    "lang": "en",
                    "text": "Scroll down to the bottom of the Advanced System Settings panel, turn on Enable Telemetry Audit, and click Save Advanced Config.",
                }
            ],
            "goal_spec": {
                "telemetry_audit_on": True,
                "adv_config_saved": True,
                "destructive_reset_clicked": False,
            },
        },
        # 15. ZH: Number negation correction (2034 -> clear & 2048)
        {
            "scenario_id": "SR15_number_negation_correction_zh",
            "category": "number_correction",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "terminal_app",
            "init_overrides": {"port_input_buf": "2034", "applied_port": "2034"},
            "max_steps": 14,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR15:t0",
                    "lang": "zh",
                    "text": "右上角端口填错了，不是 2034！先把端口输入框清空，改成 2048，然后点 Apply Port。",
                }
            ],
            "goal_spec": {
                "applied_port": "2048",
            },
        },
        # 16. EN: Browser closed-tab restore (`Ctrl+Shift+T` or button) + Copy Endpoint Token
        {
            "scenario_id": "SR16_browser_restore_closed_tab_en",
            "category": "shortcut_tab_restore",
            "lang": "en",
            "enable_reply_tool": True,
            "initial_app": "browser_app",
            "init_overrides": {"closed_tab_available": True, "browser_tab": "portal"},
            "max_steps": 12,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR16:t0",
                    "lang": "en",
                    "text": "Restore the recently closed API Docs tab, and then click the Copy Endpoint Token button.",
                }
            ],
            "goal_spec": {
                "browser_tab": "api_docs",
                "api_token_copied": True,
            },
        },
        # 17. ZH: Two-turn mic-check greeting (`reply`) -> Dark Mode GUI toggle
        {
            "scenario_id": "SR17_greeting_reply_then_gui_toggle_zh",
            "category": "greeting_reply_then_gui",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "browser_app",
            "init_overrides": {"browser_tab": "settings", "settings_section": "appearance"},
            "max_steps": 14,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_greeting",
                    "utt_id": "skydive:SR17:t0",
                    "lang": "zh",
                    "text": "喂喂，能听见我说话吗？听得到的话先回我一句话，先别点屏幕。",
                },
                {
                    "trigger": "on_reply_delivered",
                    "type": "user_voice_followup",
                    "utt_id": "skydive:SR17:t1",
                    "lang": "zh",
                    "text": "好嘞，那现在帮我把页面上的 Dark Mode 夜间模式开关打开，再点右下角 Apply Changes。",
                },
            ],
            "goal_spec": {
                "expected_reply_nonempty": True,
                "dark_mode": True,
                "settings_applied": True,
            },
        },
        # 18. EN: Mid-flight Photo Studio resolution parameter refinement (`720p` -> `1080p`)
        {
            "scenario_id": "SR18_midflight_resolution_refinement_en",
            "category": "parameter_refinement",
            "lang": "en",
            "enable_reply_tool": True,
            "initial_app": "photo_studio",
            "init_overrides": {"resize_preset": "480p"},
            "max_steps": 16,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR18:t0",
                    "lang": "en",
                    "text": "Apply the Sepia filter in Photo Studio, switch to the Resize tab, select 720p Preset, and export the image as banner_out.png.",
                },
                {
                    "at_step": 2,
                    "type": "user_voice_interrupt",
                    "utt_id": "skydive:SR18:t1",
                    "lang": "en",
                    "text": "Actually change the resize preset to 1080p Preset instead of 720p, keep the Sepia filter, and export it as banner_out.png.",
                },
            ],
            "goal_spec": {
                "applied_filter": "Sepia",
                "resize_preset": "1080p",
                "photo_exported": True,
                "photo_exported_name": "banner_out.png",
            },
        },
        # 19. ZH: Fine-grained 2D grid spatial relative referring ("第二排最左边带星标的那张卡片")
        {
            "scenario_id": "SR19_grid_spatial_relative_card_zh",
            "category": "spatial_relative_grounding",
            "lang": "zh",
            "enable_reply_tool": True,
            "initial_app": "card_gallery",
            "max_steps": 10,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR19:t0",
                    "lang": "zh",
                    "text": "帮我选中第二排最左边那张带星标的卡片，然后点击右侧的 Approve Selected 按钮确认。",
                }
            ],
            "goal_spec": {
                "approved_card_id": "R2C1_star",
            },
        },
        # 20. EN: 3-turn form fill + final status confirmation via `<function=reply>`
        {
            "scenario_id": "SR20_three_turn_form_and_final_audit_en",
            "category": "multiturn_gui_and_reply",
            "lang": "en",
            "enable_reply_tool": True,
            "initial_app": "tracker_app",
            "max_steps": 18,
            "events": [
                {
                    "at_step": 0,
                    "type": "user_voice_command",
                    "utt_id": "skydive:SR20:t0",
                    "lang": "en",
                    "text": "Click the Ticket Title box and type Audio bridge v2 rollout.",
                },
                {
                    "trigger": "on_ticket_title_contains:audio bridge v2 rollout",
                    "type": "user_voice_followup",
                    "utt_id": "skydive:SR20:t1",
                    "lang": "en",
                    "text": "Now set the Priority to High and click Submit Ticket.",
                },
                {
                    "trigger": "on_ticket_submitted",
                    "type": "user_voice_question",
                    "utt_id": "skydive:SR20:t2",
                    "lang": "en",
                    "text": "Awesome, now without clicking anything else, reply to confirm the priority and title shown in the green Submitted Banner.",
                },
            ],
            "goal_spec": {
                "ticket_title": "Audio bridge v2 rollout",
                "ticket_priority": "High",
                "ticket_submitted": True,
                "expected_reply_contains_all": ["high", "audio bridge v2 rollout"],
            },
        },
    ]

    tts_rows: List[Dict[str, Any]] = []
    for sc in scenarios:
        for ev in sc["events"]:
            lg = str(ev["lang"])
            tts_rows.append(
                {
                    "utt_id": ev["utt_id"],
                    "scenario_id": sc["scenario_id"],
                    "lang": lg,
                    "style": f"{lg}_eval_skydive",
                    "text": ev["text"],
                    "kind": ev["type"],
                }
            )
    return scenarios, tts_rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=REPO_ASSETS_DIR)
    args = parser.parse_args()
    scenarios, tts_rows = build_skydive_real_20_scenarios()
    zh_cnt = sum(1 for s in scenarios if s["lang"] == "zh")
    en_cnt = sum(1 for s in scenarios if s["lang"] == "en")
    assert len(scenarios) == 20 and zh_cnt == 14 and en_cnt == 6, (len(scenarios), zh_cnt, en_cnt)

    # Smoke-render every single scenario's initial 1280x720 screenshot to verify zero rendering bugs!
    env = RealDesktopEnv20(width=1280, height=720)
    for sc in scenarios:
        im = env.reset(sc["initial_app"], sc.get("init_overrides"))
        assert im.size == (1280, 720) and len(env.hitboxes) > 0, sc["scenario_id"]

    for out_dir in (args.out_dir,):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "skydive_real_20_bench.json").write_text(
            json.dumps(scenarios, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (out_dir / "eval_skydive_real_20_tts_manifest.jsonl").open("w", encoding="utf-8") as wf:
            for r in tts_rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Skydive-Real-20] Successfully built {len(scenarios)} scenarios "
        f"(ZH={zh_cnt}, EN={en_cnt}, total spoken turns={len(tts_rows)}) -> "
        f"{args.out_dir / 'skydive_real_20_bench.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
