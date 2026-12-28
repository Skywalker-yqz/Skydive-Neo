#!/usr/bin/env python3
"""Skydive-Neo twelve-scenario single-GPU benchmark and desktop simulator."""
from __future__ import annotations

# --- skydive_4t modular repo path bootstrap ---
import sys as _skydive_sys
from pathlib import Path as _SkydivePath
_SKYDIVE_REPO_ROOT = _SkydivePath(__file__).resolve().parents[1]
for _sub in ("engine", "engine/_prim", "server", "mac_client", "training", "benchmarks", "open-skydive/src"):
    _p = str(_SKYDIVE_REPO_ROOT / _sub)
    if _p not in _skydive_sys.path:
        _skydive_sys.path.insert(0, _p)
# ----------------------------------------------

import argparse
from dataclasses import dataclass, field
import json
import os
import re
import sys
import time
from pathlib import Path
from skydive_paths import parse_model_args

ASSETS = Path(__file__).resolve().parent / "assets"
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from duplex_gui_harness import FourTowerDuplexGUIHarness  # noqa: E402


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class HitBox:
    box_id: str
    rect: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    on_click: Any


@dataclass
class InteractiveDesktopEnv:
    """Deterministic 1280x720 Multi-App Desktop GUI Renderer & Event Engine."""

    width: int = 1280
    height: int = 720
    active_app: str = "desktop_home"
    focused_input: Optional[str] = None
    ui_click_count: int = 0
    cursor_xy: Optional[Tuple[int, int]] = None

    # Spreadsheet state
    sorted_col: str = "none"
    filter_high_value: bool = False
    export_modal_open: bool = False
    export_filename_buf: str = ""
    exported_filename: str = ""

    # Browser state
    browser_tab: str = "search"  # "search" | "settings"
    settings_section: str = "privacy"  # "privacy" | "search_engine"
    do_not_track: bool = False
    search_dropdown_open: bool = False
    search_engine: str = "Google"
    settings_applied: bool = False
    browser_query_buf: str = ""
    last_search_query: str = ""
    bookmarked_query: str = ""

    # Notes state
    note_text: str = ""
    file_saved: bool = False

    # Task Tracker state
    ticket_form_open: bool = False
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

    hitboxes: List[HitBox] = field(default_factory=list)

    def reset(self, initial_app: str) -> Image.Image:
        self.__init__(width=self.width, height=self.height, active_app=initial_app)
        return self.render()

    def _add_btn(
        self,
        draw: ImageDraw.ImageDraw,
        box_id: str,
        rect: Tuple[int, int, int, int],
        label: str,
        on_click: Any,
        *,
        bg: Tuple[int, int, int] = (45, 98, 200),
        fg: Tuple[int, int, int] = (255, 255, 255),
        border: Tuple[int, int, int] = (30, 70, 155),
        font_size: int = 16,
    ) -> None:
        draw.rounded_rectangle(rect, radius=6, fill=bg, outline=border, width=2)
        fnt = _load_font(font_size, bold=True)
        bbox = draw.textbbox((0, 0), label, font=fnt)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = rect[0] + max(6, (rect[2] - rect[0] - tw) // 2)
        ty = rect[1] + max(4, (rect[3] - rect[1] - th) // 2 - 1)
        draw.text((tx, ty), label, fill=fg, font=fnt)
        self.hitboxes.append(HitBox(box_id=box_id, rect=rect, on_click=on_click))

    def _add_input(
        self,
        draw: ImageDraw.ImageDraw,
        field_id: str,
        rect: Tuple[int, int, int, int],
        value: str,
        placeholder: str = "",
        font_size: int = 16,
    ) -> None:
        is_foc = (self.focused_input == field_id)
        outline = (37, 99, 235) if is_foc else (160, 174, 192)
        draw.rounded_rectangle(rect, radius=5, fill=(255, 255, 255), outline=outline, width=3 if is_foc else 2)
        fnt = _load_font(font_size)
        disp = (value + ("|" if is_foc else "")) if (value or is_foc) else placeholder
        col = (20, 24, 35) if (value or is_foc) else (140, 150, 165)
        draw.text((rect[0] + 10, rect[1] + 9), disp[:70], fill=col, font=fnt)

        def _focus() -> None:
            self.focused_input = field_id

        self.hitboxes.append(HitBox(box_id=f"input:{field_id}", rect=rect, on_click=_focus))

    def render(self) -> Image.Image:
        self.hitboxes = []
        im = Image.new("RGB", (self.width, self.height), (226, 232, 240))
        draw = ImageDraw.ImageDraw(im)
        f_title = _load_font(18, bold=True)
        f_reg = _load_font(15)
        f_sm = _load_font(13)

        # Top System Bar
        draw.rectangle((0, 0, self.width, 34), fill=(15, 23, 42))
        draw.text((16, 7), "Skydive OS Desktop  |  1280x720", fill=(226, 232, 240), font=f_reg)
        draw.text((1080, 7), f"Active: {self.active_app}", fill=(148, 163, 184), font=f_sm)

        # Left Dock (always accessible for fast cross-app switching / interrupts!)
        draw.rectangle((0, 34, 88, self.height), fill=(30, 41, 59))
        dock_apps = [
            ("Home", "desktop_home", (71, 85, 105)),
            ("Sheets", "spreadsheet_app", (22, 163, 74)),
            ("Browser", "browser_app", (37, 99, 235)),
            ("Notes", "notes_app", (217, 119, 6)),
            ("Tracker", "tracker_app", (147, 51, 234)),
            ("Photo", "photo_studio", (225, 29, 72)),
        ]
        for idx, (lbl, app_key, col) in enumerate(dock_apps):
            y0 = 52 + idx * 92
            rect = (10, y0, 78, y0 + 68)
            sel = (self.active_app == app_key)
            self._add_btn(
                draw, f"dock:{app_key}", rect, lbl,
                lambda a=app_key: self._open_app(a),
                bg=col if sel else (51, 65, 85),
                border=(250, 204, 21) if sel else (71, 85, 105),
                font_size=13,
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

        return im

    def _open_app(self, app_name: str) -> None:
        self.active_app = app_name
        self.focused_input = None

    def _render_desktop_home(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((88, 34, self.width, self.height), fill=(30, 58, 95))
        draw.text((124, 60), "Desktop Applications (Click or Double-Click Icon to Open)", fill=(219, 234, 254), font=f_title)
        icons = [
            ("Spreadsheet", "spreadsheet_app", (22, 163, 74), 140, 130),
            ("Browser", "browser_app", (37, 99, 235), 340, 130),
            ("Notes", "notes_app", (217, 119, 6), 540, 130),
            ("Task Tracker", "tracker_app", (147, 51, 234), 740, 130),
            ("Photo Studio", "photo_studio", (225, 29, 72), 940, 130),
        ]
        for label, app_id, col, x0, y0 in icons:
            self._add_btn(
                draw, f"desktop_icon:{app_id}", (x0, y0, x0 + 150, y0 + 120), label,
                lambda a=app_id: self._open_app(a),
                bg=col, border=(255, 255, 255), font_size=17,
            )

    def _render_spreadsheet(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        draw.rectangle((104, 48, 1256, 94), fill=(22, 101, 52))
        draw.text((124, 60), "Spreadsheet  -  Q4_Projects_Revenue.xlsx", fill=(255, 255, 255), font=f_title)
        self._add_btn(draw, "close_app", (1180, 55, 1244, 87), "Close", lambda: self._open_app("desktop_home"), bg=(185, 28, 28))

        # Toolbar: Filter High Value checkbox + Export button
        chk_label = f"[{'X' if self.filter_high_value else ' '}] Filter High Value"
        self._add_btn(
            draw, "chk_filter_high", (124, 110, 355, 152), chk_label,
            lambda: setattr(self, "filter_high_value", not self.filter_high_value),
            bg=(220, 252, 231) if self.filter_high_value else (241, 245, 249),
            fg=(20, 83, 45) if self.filter_high_value else (30, 41, 59),
            border=(22, 163, 74) if self.filter_high_value else (148, 163, 184),
        )
        self._add_btn(
            draw, "btn_export_csv", (385, 110, 530, 152), "Export",
            lambda: (setattr(self, "export_modal_open", True), setattr(self, "focused_input", "export_csv_name")),
            bg=(37, 99, 235),
        )
        if self.exported_filename:
            draw.text((560, 121), f"Exported: {self.exported_filename}", fill=(22, 163, 74), font=f_title)

        # Table headers (clickable Revenue Sort!)
        headers = [("Project", 124, 400), ("Owner", 400, 620), ("Revenue", 620, 880), ("Status", 880, 1180)]
        for h_name, x0, x1 in headers:
            if h_name == "Revenue":
                arrow = " (Desc v)" if self.sorted_col == "Revenue_desc" else " [Sort]"
                self._add_btn(
                    draw, "sort_revenue", (x0, 175, x1, 218), f"Revenue{arrow}",
                    lambda: setattr(self, "sorted_col", "Revenue_desc"),
                    bg=(30, 64, 175) if self.sorted_col == "Revenue_desc" else (226, 232, 240),
                    fg=(255, 255, 255) if self.sorted_col == "Revenue_desc" else (15, 23, 42),
                )
            else:
                draw.rectangle((x0, 175, x1, 218), fill=(241, 245, 249), outline=(203, 213, 225))
                draw.text((x0 + 14, 186), h_name, fill=(15, 23, 42), font=f_title)

        rows = [
            ("Project Alpha", "Alice", 128500, "Active"),
            ("Project Beta", "Bob", 64200, "Review"),
            ("Project Gamma", "Carol", 215900, "Active"),
            ("Project Delta", "David", 48000, "Pending"),
            ("Project Omega", "Eve", 184000, "Active"),
        ]
        if self.sorted_col == "Revenue_desc":
            rows = sorted(rows, key=lambda r: r[2], reverse=True)
        if self.filter_high_value:
            rows = [r for r in rows if r[2] >= 100000]

        for r_i, (proj, owner, rev, st) in enumerate(rows):
            y0 = 218 + r_i * 48
            bg_r = (255, 255, 255) if r_i % 2 == 0 else (248, 250, 252)
            for val, x0, x1 in [(proj, 124, 400), (owner, 400, 620), (str(rev), 620, 880), (st, 880, 1180)]:
                draw.rectangle((x0, y0, x1, y0 + 48), fill=bg_r, outline=(226, 232, 240))
                draw.text((x0 + 14, y0 + 13), val, fill=(30, 41, 59), font=f_reg)

        # Export Modal Dialog
        if self.export_modal_open:
            draw.rounded_rectangle((360, 270, 960, 500), radius=10, fill=(248, 250, 252), outline=(37, 99, 235), width=3)
            draw.text((390, 292), "Export Spreadsheet to CSV", fill=(15, 23, 42), font=f_title)
            draw.text((390, 332), "File Name:", fill=(51, 65, 85), font=f_reg)
            self._add_input(draw, "export_csv_name", (390, 360, 920, 404), self.export_filename_buf, "Enter CSV filename...")

            def _confirm_exp() -> None:
                fn = self.export_filename_buf.strip() or "untitled.csv"
                if not fn.lower().endswith(".csv"):
                    fn = f"{fn}.csv"
                self.exported_filename = fn
                self.export_modal_open = False
                self.focused_input = None

            self._add_btn(draw, "btn_confirm_export", (690, 430, 920, 476), "Confirm Export", _confirm_exp, bg=(22, 163, 74))
            self._add_btn(draw, "btn_cancel_export", (530, 430, 670, 476), "Cancel", lambda: setattr(self, "export_modal_open", False), bg=(100, 116, 139))

    def _render_browser(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        # Browser tabs
        self._add_btn(
            draw, "tab_search", (114, 54, 290, 92), "Search Home",
            lambda: setattr(self, "browser_tab", "search"),
            bg=(255, 255, 255) if self.browser_tab == "search" else (203, 213, 225),
            fg=(15, 23, 42),
        )
        self._add_btn(
            draw, "tab_settings", (300, 54, 470, 92), "Settings",
            lambda: setattr(self, "browser_tab", "settings"),
            bg=(255, 255, 255) if self.browser_tab == "settings" else (203, 213, 225),
            fg=(15, 23, 42),
        )

        if self.browser_tab == "search":
            draw.text((150, 130), "Skydive Web Search", fill=(30, 64, 175), font=_load_font(24, bold=True))
            self._add_input(draw, "browser_search_box", (150, 178, 830, 224), self.browser_query_buf, "Search the web...")
            self._add_btn(
                draw, "btn_browser_search", (846, 178, 980, 224), "Search",
                lambda: setattr(self, "last_search_query", self.browser_query_buf.strip()),
                bg=(37, 99, 235),
            )
            self._add_btn(
                draw, "btn_bookmark_page", (996, 178, 1190, 224), "Bookmark Page",
                lambda: setattr(self, "bookmarked_query", self.last_search_query or self.browser_query_buf.strip()),
                bg=(217, 119, 6),
            )
            self._add_btn(
                draw, "btn_clear_search", (760, 183, 824, 219), "Clear",
                lambda: (setattr(self, "browser_query_buf", ""), setattr(self, "focused_input", "browser_search_box")),
                bg=(226, 232, 240), fg=(51, 65, 85), font_size=13,
            )
            if self.last_search_query:
                draw.rounded_rectangle((150, 260, 1150, 390), radius=8, fill=(248, 250, 252), outline=(203, 213, 225))
                draw.text((174, 278), f"Top Result 1: {self.last_search_query} - Official Documentation", fill=(29, 78, 216), font=f_title)
                self.hitboxes.append(
                    HitBox(
                        box_id="first_result_bookmark",
                        rect=(150, 260, 1150, 390),
                        on_click=lambda: setattr(self, "bookmarked_query", self.last_search_query),
                    )
                )
            if self.bookmarked_query:
                draw.text((150, 420), f"Bookmarked: {self.bookmarked_query}", fill=(22, 163, 74), font=f_title)
        else:
            # Settings view
            draw.rectangle((114, 102, 370, 684), fill=(241, 245, 249), outline=(203, 213, 225))
            self._add_btn(
                draw, "sec_privacy", (128, 126, 356, 172), "Privacy and Security",
                lambda: setattr(self, "settings_section", "privacy"),
                bg=(37, 99, 235) if self.settings_section == "privacy" else (226, 232, 240),
                fg=(255, 255, 255) if self.settings_section == "privacy" else (15, 23, 42),
            )
            self._add_btn(
                draw, "sec_search_engine", (128, 188, 356, 234), "Search Engine",
                lambda: setattr(self, "settings_section", "search_engine"),
                bg=(37, 99, 235) if self.settings_section == "search_engine" else (226, 232, 240),
                fg=(255, 255, 255) if self.settings_section == "search_engine" else (15, 23, 42),
            )

            if self.settings_section == "privacy":
                draw.text((410, 130), "Privacy and Security Settings", fill=(15, 23, 42), font=f_title)
                dnt_lbl = f"Do Not Track: {'ON' if self.do_not_track else 'OFF'}"
                self._add_btn(
                    draw, "toggle_dnt", (410, 185, 710, 235), dnt_lbl,
                    lambda: setattr(self, "do_not_track", not self.do_not_track),
                    bg=(22, 163, 74) if self.do_not_track else (100, 116, 139),
                )
            else:
                draw.text((410, 130), "Default Search Engine", fill=(15, 23, 42), font=f_title)
                self._add_btn(
                    draw, "dropdown_se", (410, 185, 730, 232), f"Selected: {self.search_engine}  [v]",
                    lambda: setattr(self, "search_dropdown_open", not self.search_dropdown_open),
                    bg=(241, 245, 249), fg=(15, 23, 42),
                )
                for idx, eng_name in enumerate(["Google", "Bing", "DuckDuckGo"]):
                    y_opt = 244 + idx * 50
                    self._add_btn(
                        draw, f"se_opt:{eng_name}", (410, y_opt, 730, y_opt + 44), eng_name,
                        lambda e=eng_name: (setattr(self, "search_engine", e), setattr(self, "search_dropdown_open", False)),
                        bg=(219, 234, 254) if self.search_engine == eng_name else (248, 250, 252),
                        fg=(30, 64, 175) if self.search_engine == eng_name else (30, 41, 59),
                    )

            self._add_btn(
                draw, "btn_apply_settings", (960, 615, 1190, 665), "Apply Changes",
                lambda: setattr(self, "settings_applied", True),
                bg=(22, 163, 74),
            )
            if self.settings_applied:
                draw.text((740, 628), "Changes Saved!", fill=(22, 163, 74), font=f_title)

    def _render_notes(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 251, 235), outline=(217, 119, 6), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(180, 83, 9))
        draw.text((128, 62), "Notes Editor  -  workspace_memo.md", fill=(255, 255, 255), font=f_title)
        self._add_btn(
            draw, "btn_save_note", (1040, 54, 1230, 92), "Save File",
            lambda: setattr(self, "file_saved", True),
            bg=(22, 163, 74),
        )
        if self.file_saved:
            draw.text((880, 63), "[Saved]", fill=(220, 252, 231), font=f_title)
        self._add_input(draw, "notes_editor_body", (130, 122, 1228, 668), self.note_text, "Click here to type notes...", font_size=18)

    def _render_tracker(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(255, 255, 255), outline=(147, 51, 234), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(107, 33, 168))
        draw.text((128, 62), "Task Tracker  -  Engineering Sprint Board", fill=(255, 255, 255), font=f_title)
        self._add_btn(
            draw, "btn_new_ticket", (130, 118, 310, 164), "New Ticket",
            lambda: (setattr(self, "ticket_form_open", True), setattr(self, "focused_input", "ticket_title_box")),
            bg=(147, 51, 234),
        )
        if self.ticket_form_open or True:
            draw.rounded_rectangle((130, 184, 1180, 560), radius=8, fill=(250, 245, 255), outline=(192, 132, 252), width=2)
            draw.text((160, 206), "Ticket Title:", fill=(51, 65, 85), font=f_title)
            self._add_input(draw, "ticket_title_box", (160, 240, 1080, 288), self.ticket_title, "Enter issue title...")
            draw.text((160, 316), "Priority:", fill=(51, 65, 85), font=f_title)
            for idx, pri in enumerate(["Low", "Medium", "High"]):
                x0 = 160 + idx * 170
                sel = (self.ticket_priority == pri)
                self._add_btn(
                    draw, f"pri:{pri}", (x0, 352, x0 + 150, 400), pri,
                    lambda p=pri: setattr(self, "ticket_priority", p),
                    bg=(220, 38, 38) if (sel and pri == "High") else ((37, 99, 235) if sel else (226, 232, 240)),
                    fg=(255, 255, 255) if sel else (30, 41, 59),
                )
            self._add_btn(
                draw, "btn_submit_ticket", (160, 450, 410, 504), "Submit Ticket",
                lambda: setattr(self, "ticket_submitted", True),
                bg=(22, 163, 74),
            )
            if self.ticket_submitted:
                draw.text((440, 466), f"Submitted: [{self.ticket_priority}] {self.ticket_title}", fill=(22, 163, 74), font=f_title)

    def _render_photo_studio(self, draw: ImageDraw.ImageDraw, f_title: Any, f_reg: Any) -> None:
        draw.rectangle((104, 48, 1256, 700), fill=(24, 24, 27), outline=(82, 82, 91), width=2)
        draw.rectangle((104, 48, 1256, 98), fill=(159, 18, 57))
        draw.text((128, 62), "Photo Studio  -  hero_banner_raw.png", fill=(255, 255, 255), font=f_title)
        self._add_btn(draw, "close_photo", (1165, 54, 1244, 90), "Close", lambda: self._open_app("desktop_home"), bg=(82, 82, 91))

        self._add_btn(
            draw, "ptab_filters", (130, 114, 290, 156), "Filters",
            lambda: setattr(self, "photo_tab", "filters"),
            bg=(225, 29, 72) if self.photo_tab == "filters" else (63, 63, 70),
        )
        self._add_btn(
            draw, "ptab_resize", (306, 114, 466, 156), "Resize",
            lambda: setattr(self, "photo_tab", "resize"),
            bg=(225, 29, 72) if self.photo_tab == "resize" else (63, 63, 70),
        )
        self._add_btn(
            draw, "btn_export_image", (980, 114, 1210, 156), "Export Image",
            lambda: (setattr(self, "photo_export_modal", True), setattr(self, "focused_input", "photo_export_name")),
            bg=(37, 99, 235),
        )

        # Preview canvas
        draw.rounded_rectangle((130, 180, 760, 650), radius=8, fill=(39, 39, 42), outline=(113, 113, 122))
        draw.text((160, 210), f"Canvas Preview  |  Filter: {self.applied_filter}  |  Size: {self.resize_preset}", fill=(244, 244, 245), font=f_title)

        if self.photo_tab == "filters":
            for idx, flt in enumerate(["None", "Black & White", "Venetian Blinds", "Sepia"]):
                y0 = 190 + idx * 66
                sel = (self.applied_filter == flt)
                self._add_btn(
                    draw, f"flt:{flt}", (790, y0, 1210, y0 + 52), flt,
                    lambda f=flt: setattr(self, "applied_filter", f),
                    bg=(22, 163, 74) if sel else (63, 63, 70),
                )
        else:
            for idx, (lbl, val) in enumerate([("1080p Preset", "1080p"), ("720p Preset", "720p"), ("480p Preset", "480p")]):
                y0 = 190 + idx * 66
                sel = (self.resize_preset == val)
                self._add_btn(
                    draw, f"rsz:{val}", (790, y0, 1210, y0 + 52), lbl,
                    lambda v=val: setattr(self, "resize_preset", v),
                    bg=(22, 163, 74) if sel else (63, 63, 70),
                )

        if self.photo_export_modal:
            draw.rounded_rectangle((360, 270, 960, 500), radius=10, fill=(248, 250, 252), outline=(225, 29, 72), width=3)
            draw.text((390, 292), "Export PNG Image", fill=(15, 23, 42), font=f_title)
            self._add_input(draw, "photo_export_name", (390, 355, 920, 402), self.photo_export_buf, "Enter PNG filename...")

            def _confirm_photo() -> None:
                fn = self.photo_export_buf.strip() or "output.png"
                if not fn.lower().endswith(".png"):
                    fn = f"{fn}.png"
                self.photo_exported_name = fn
                self.photo_exported = True
                self.photo_export_modal = False
                self.focused_input = None

            self._add_btn(draw, "btn_confirm_photo_export", (690, 430, 920, 476), "Confirm Export", _confirm_photo, bg=(22, 163, 74))

    def step_action(self, parsed: Dict[str, Any]) -> Tuple[Image.Image, str]:
        """Execute parsed Qwen3.8 GUI tool call on the desktop state and render the updated 1280x720 screenshot."""
        if not parsed.get("has_tool_call"):
            return self.render(), "no_tool_call"

        act = parsed.get("action_type", "")
        px = parsed.get("pixel_coordinate")
        args = parsed.get("arguments", {})

        if act in ("left_click", "double_click", "triple_click", "right_click"):
            self.ui_click_count += 1
            if px is not None:
                cx, cy = int(px[0]), int(px[1])
                self.cursor_xy = (cx, cy)
                # Hit-test in reverse paint order (topmost modals win!)
                for hb in reversed(self.hitboxes):
                    x0, y0, x1, y1 = hb.rect
                    if (x0 - 4) <= cx <= (x1 + 4) and (y0 - 4) <= cy <= (y1 + 4):
                        hb.on_click()
                        return self.render(), f"{act}:{hb.box_id}"
            return self.render(), f"{act}:miss"

        if act == "mouse_move" and px is not None:
            self.cursor_xy = (int(px[0]), int(px[1]))
            return self.render(), "mouse_move"

        if act == "type":
            txt = str(args.get("text", ""))
            self._apply_text_input(txt)
            return self.render(), f"type:{txt[:24]}"

        if act == "key":
            keys = args.get("keys", [])
            if isinstance(keys, str):
                keys = [keys]
            k_low = [str(k).lower() for k in keys]
            if ("ctrl" in k_low or "control" in k_low) and "a" in k_low:
                self._clear_focused_input(select_all_marker=True)
            elif "backspace" in k_low or "delete" in k_low:
                self._backspace_focused()
            elif ("ctrl" in k_low or "control" in k_low) and "s" in k_low and self.active_app == "notes_app":
                self.file_saved = True
            elif "enter" in k_low or "return" in k_low:
                if self.focused_input == "browser_search_box":
                    self.last_search_query = self.browser_query_buf.strip()
                elif self.export_modal_open:
                    fn = self.export_filename_buf.strip() or "untitled.csv"
                    if not fn.lower().endswith(".csv"):
                        fn = f"{fn}.csv"
                    self.exported_filename = fn
                    self.export_modal_open = False
                elif self.photo_export_modal:
                    fn = self.photo_export_buf.strip() or "output.png"
                    if not fn.lower().endswith(".png"):
                        fn = f"{fn}.png"
                    self.photo_exported_name = fn
                    self.photo_exported = True
                    self.photo_export_modal = False
            return self.render(), f"key:{k_low}"

        return self.render(), act or "noop"

    def _get_field_attr(self) -> Optional[str]:
        mapping = {
            "export_csv_name": "export_filename_buf",
            "browser_search_box": "browser_query_buf",
            "notes_editor_body": "note_text",
            "ticket_title_box": "ticket_title",
            "photo_export_name": "photo_export_buf",
        }
        return mapping.get(self.focused_input or "")

    def _apply_text_input(self, txt: str) -> None:
        attr = self._get_field_attr()
        if attr is None:
            # Default focus when an app has a single obvious primary input open
            if self.export_modal_open:
                attr = "export_filename_buf"
            elif self.photo_export_modal:
                attr = "photo_export_buf"
            elif self.active_app == "notes_app":
                attr = "note_text"
            elif self.active_app == "browser_app" and self.browser_tab == "search":
                attr = "browser_query_buf"
            elif self.active_app == "tracker_app":
                attr = "ticket_title"
        if attr is not None:
            cur = getattr(self, attr, "")
            if getattr(self, "_select_all_armed", False):
                cur = ""
                self._select_all_armed = False
            setattr(self, attr, cur + txt)

    def _clear_focused_input(self, select_all_marker: bool = False) -> None:
        self._select_all_armed = select_all_marker

    def _backspace_focused(self) -> None:
        attr = self._get_field_attr()
        if attr is not None:
            if getattr(self, "_select_all_armed", False):
                setattr(self, attr, "")
                self._select_all_armed = False
            else:
                cur = getattr(self, attr, "")
                setattr(self, attr, cur[:-1])


def _norm_spoken_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", str(s).lower()).strip()


def check_trigger_satisfied(env: InteractiveDesktopEnv, trig: str) -> bool:
    if trig.startswith("on_app_opened:"):
        return env.active_app == trig.split(":", 1)[1]
    if trig.startswith("on_text_contains:"):
        sub = _norm_spoken_text(trig.split(":", 1)[1])
        return sub in _norm_spoken_text(env.note_text)
    if trig.startswith("on_priority_set:"):
        return env.ticket_priority.lower() == trig.split(":", 1)[1].lower()
    return False


def evaluate_goal_spec(env: InteractiveDesktopEnv, goal: Dict[str, Any], spoken_outputs: List[str]) -> Tuple[bool, Dict[str, Any]]:
    checks: Dict[str, bool] = {}
    for k, expected in goal.items():
        if k == "sorted_col":
            checks[k] = (env.sorted_col == expected)
        elif k == "filter_high_value":
            checks[k] = (env.filter_high_value == bool(expected))
        elif k == "exported_filename":
            checks[k] = (env.exported_filename.strip().lower() == str(expected).strip().lower())
        elif k == "do_not_track":
            checks[k] = (env.do_not_track == bool(expected))
        elif k == "search_engine":
            checks[k] = (env.search_engine.lower() == str(expected).lower())
        elif k == "settings_applied":
            checks[k] = (env.settings_applied == bool(expected))
        elif k == "app_opened":
            checks[k] = (env.active_app == expected)
        elif k == "note_content_contains":
            checks[k] = (_norm_spoken_text(str(expected)) in _norm_spoken_text(env.note_text))
        elif k == "file_saved":
            checks[k] = (env.file_saved == bool(expected))
        elif k == "ticket_title":
            checks[k] = (_norm_spoken_text(str(expected)) in _norm_spoken_text(env.ticket_title))
        elif k == "ticket_priority":
            checks[k] = (env.ticket_priority.lower() == str(expected).lower())
        elif k == "ticket_submitted":
            checks[k] = (env.ticket_submitted == bool(expected))
        elif k == "photo_exported":
            checks[k] = (env.photo_exported == bool(expected))
        elif k == "last_search_query":
            checks[k] = (_norm_spoken_text(str(expected)) in _norm_spoken_text(env.last_search_query))
        elif k == "bookmarked_query":
            checks[k] = (_norm_spoken_text(str(expected)) in _norm_spoken_text(env.bookmarked_query))
        elif k == "must_not_click_ui":
            checks[k] = (env.ui_click_count == 0) if expected else True
        elif k == "expected_answer_contains":
            joined = " ".join(spoken_outputs).replace(",", "")
            checks[k] = (str(expected).lower() in joined.lower())
        elif k == "applied_filter":
            checks[k] = (env.applied_filter.lower() == str(expected).lower())
        elif k == "resize_preset":
            checks[k] = (env.resize_preset.lower() == str(expected).lower())
        elif k == "photo_exported_name":
            checks[k] = (env.photo_exported_name.strip().lower() == str(expected).strip().lower())
    return all(checks.values()), checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bench-json",
        type=Path,
        default=ASSETS / "skydive_cua_bench_12.json",
    )
    ap.add_argument(
        "--wav-dir",
        type=Path,
        default=ASSETS / "skydive_wavs",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--protocol", choices=("auto", "v1", "v2", "v3"), default="auto")
    ap.add_argument("--mtp-draft-k", type=int, choices=range(1, 7), default=3)
    ap.add_argument("--fast-direct-tool-call", action="store_true", help="Enable the direct tool-call prefix for protocol v1 only")
    args = parse_model_args(ap, mode="single")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = json.loads(args.bench_json.read_text(encoding="utf-8"))

    harness = FourTowerDuplexGUIHarness(
        ckpt_path=args.ckpt,
        m15_dir=args.m15_dir,
        vlm_dir=args.vlm_dir,
        qwen38_dir=args.qwen38_dir,
        cam_weights=args.cam_weights,
        protocol=args.protocol,
        mtp_ckpt_path=args.mtp_ckpt,
        mtp_draft_k=args.mtp_draft_k,
        device=args.device,
        fast_direct_tool_call=args.fast_direct_tool_call,
    )
    env = InteractiveDesktopEnv(width=1280, height=720)

    results: List[Dict[str, Any]] = []
    post_speech_latencies_ms: List[float] = []
    step_latencies_ms: List[float] = []
    mtp_total_drafted = 0
    mtp_total_accepted = 0
    mtp_total_verify_steps = 0
    mtp_total_gen_tokens = 0

    for sc in scenarios:
        sid = sc["scenario_id"]
        sc_dir = args.out_dir / sid
        sc_dir.mkdir(parents=True, exist_ok=True)

        screen = env.reset(sc["initial_app"])
        screen.save(sc_dir / "step_00.png")

        harness.create_session(session_id=sid, screen_w=1280, screen_h=720, image_max=5, fold_size=3)
        fired_events: set[int] = set()
        spoken_outputs: List[str] = []
        trace_steps: List[Dict[str, Any]] = []

        max_steps = int(sc.get("max_steps", 18))
        for step_idx in range(max_steps):
            # Check if a scheduled voice event (Turn-0 command, mid-task chatter, interrupt pivot, or multi-turn followup) fires!
            due_ev: Optional[Dict[str, Any]] = None
            for ev_i, ev in enumerate(sc["events"]):
                if ev_i in fired_events:
                    continue
                if "at_step" in ev and int(ev["at_step"]) == step_idx:
                    due_ev = ev
                    fired_events.add(ev_i)
                    break
                if "trigger" in ev and check_trigger_satisfied(env, str(ev["trigger"])):
                    due_ev = ev
                    fired_events.add(ev_i)
                    break

            wav_path: Optional[Path] = None
            ev_lang = sc.get("lang", "en")
            if due_ev is not None:
                safe_uid = str(due_ev["utt_id"]).replace(":", "__")
                wav_path = args.wav_dir / f"{safe_uid}.wav"
                assert wav_path.is_file(), f"Missing synthesized voice WAV: {wav_path}"
                ev_lang = str(due_ev.get("lang", ev_lang))

            if step_idx == 0:
                # Full-Duplex overlap: pre-encode screen while user speaks Turn 0!
                harness.pre_encode_screen_while_listening(sid, screen)
                out = harness.step(
                    session_id=sid,
                    audio_wav=wav_path,
                    lang=ev_lang,
                    simulate_streaming_audio=True,
                    max_new_tokens=96,
                )
            else:
                out = harness.step(
                    session_id=sid,
                    screenshot=screen,
                    audio_wav=wav_path,
                    lang=ev_lang,
                    simulate_streaming_audio=True,
                    max_new_tokens=96,
                )

            if wav_path is not None:
                post_speech_latencies_ms.append(float(out["post_speech_to_tool_call_ms"]))
            else:
                step_latencies_ms.append(float(out["post_speech_to_tool_call_ms"]))

            sp_st = out.get("mtp_spec_stats") or {}
            if sp_st.get("verify_steps", 0) > 0:
                mtp_total_drafted += int(sp_st.get("drafted", 0))
                mtp_total_accepted += int(sp_st.get("accepted", 0))
                mtp_total_verify_steps += int(sp_st.get("verify_steps", 0))
                mtp_total_gen_tokens += int(out.get("gen_tokens", 0))

            parsed = out["parsed"]
            if parsed.get("spoken_response"):
                spoken_outputs.append(str(parsed["spoken_response"]))
            spoken_outputs.append(str(out["raw_output"]))

            screen, ui_effect = env.step_action(parsed)
            screen.save(sc_dir / f"step_{step_idx + 1:02d}.png")

            trace_steps.append({
                "step": step_idx,
                "voice_event": due_ev["type"] if due_ev else None,
                "voice_wav": wav_path.name if wav_path else None,
                "post_speech_or_step_ms": out["post_speech_to_tool_call_ms"],
                "gen_tokens": out.get("gen_tokens"),
                "mtp_spec_stats": out.get("mtp_spec_stats"),
                "folded_this_step": out["folded_this_step"],
                "total_folded_images": out["total_folded_images"],
                "raw_output": out["raw_output"],
                "ui_effect": ui_effect,
            })

            # Stop early if all voice events have fired AND goal is satisfied (or terminal action emitted with no pending triggers)
            passed_now, _ = evaluate_goal_spec(env, sc["goal_spec"], spoken_outputs)
            all_events_fired = (len(fired_events) == len(sc["events"]))
            if all_events_fired and (passed_now or parsed.get("osworld_action") in ("DONE", "FAIL", "CALL_USER")):
                break

        passed, check_detail = evaluate_goal_spec(env, sc["goal_spec"], spoken_outputs)
        sc_res = {
            "scenario_id": sid,
            "category": sc["category"],
            "lang": sc["lang"],
            "passed": passed,
            "checks": check_detail,
            "steps_taken": len(trace_steps),
            "ui_clicks": env.ui_click_count,
            "turn0_post_speech_ms": trace_steps[0]["post_speech_or_step_ms"] if trace_steps else None,
            "total_folded_images": trace_steps[-1]["total_folded_images"] if trace_steps else 0,
            "trace": trace_steps,
        }
        results.append(sc_res)
        print(
            f"[Skydive-12] {sid}: {'PASS' if passed else 'FAIL'} | steps={len(trace_steps)} "
            f"turn0_post_speech={sc_res['turn0_post_speech_ms']}ms checks={check_detail}",
            flush=True,
        )

    n_pass = sum(1 for r in results if r["passed"])
    summary = {
        "ckpt": args.ckpt.name,
        "mtp_ckpt": args.mtp_ckpt.name if args.mtp_ckpt else None,
        "mtp_draft_k": int(args.mtp_draft_k) if args.mtp_ckpt else 0,
        "total_scenarios": len(results),
        "passed_scenarios": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, len(results)), 2),
        "mean_post_speech_to_tool_call_ms": round(sum(post_speech_latencies_ms) / max(1, len(post_speech_latencies_ms)), 1),
        "p90_post_speech_to_tool_call_ms": round(sorted(post_speech_latencies_ms)[int(0.9 * max(0, len(post_speech_latencies_ms) - 1))], 1) if post_speech_latencies_ms else None,
        "sub_1s_post_speech_rate_pct": round(100.0 * sum(1 for x in post_speech_latencies_ms if x < 1000.0) / max(1, len(post_speech_latencies_ms)), 1),
        "mean_gui_step_ms": round(sum(step_latencies_ms) / max(1, len(step_latencies_ms)), 1),
        "mtp_speculative_metrics": (
            {
                "total_verify_steps": mtp_total_verify_steps,
                "total_drafted_tokens": mtp_total_drafted,
                "total_accepted_draft_tokens": mtp_total_accepted,
                "draft_accept_rate_pct": round(100.0 * mtp_total_accepted / max(1, mtp_total_drafted), 2),
                "mean_tokens_per_27b_verify_step": round(float(mtp_total_gen_tokens) / max(1, mtp_total_verify_steps), 3),
            }
            if mtp_total_verify_steps > 0
            else None
        ),
        "results": results,
    }
    (args.out_dir / "skydive_12_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== [SKYDIVE-12 DONE] Passed={n_pass}/{len(results)} ({summary['pass_rate_pct']}%) | "
        f"Mean Post-Speech Tool-Call={summary['mean_post_speech_to_tool_call_ms']} ms (<1s rate={summary['sub_1s_post_speech_rate_pct']}%) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
