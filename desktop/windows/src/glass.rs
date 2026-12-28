//! The transparent Slint surface paints the controls and soft shadows. A second,
//! non-interactive HWND supplies acrylic only inside the rounded surfaces. Never
//! clip the Slint window itself: it needs transparent space for the shadow.
use anyhow::{Result, ensure};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use skydive_neo::{
    action::Action,
    config::Config,
    media::Frame,
    windows::desktop::{self, Target},
};
use std::ptr::{null, null_mut};
use windows_sys::{
    Win32::{
        Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::{Dwm::*, Gdi::InvalidateRect},
        System::LibraryLoader::GetModuleHandleW,
        UI::{
            HiDpi::GetDpiForWindow,
            Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass},
            WindowsAndMessaging::*,
        },
    },
    core::w,
};

mod composition;
const PANEL: usize = 1;
const REPLY: usize = 2;
const FRAME: u32 = WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU;
// The input box is the only part of the overlay that needs keyboard focus.
// Remember the actual workspace window, never an arbitrary next window in Z order.
thread_local! {
    static WORKSPACE: std::cell::Cell<(HWND,u32)> = const {std::cell::Cell::new((null_mut(),0))};
}

fn external(window: HWND) -> Option<u32> {
    let mut pid = 0;
    unsafe {
        if window.is_null() || IsWindowVisible(window) == 0 || IsIconic(window) != 0 {
            return None;
        }
        GetWindowThreadProcessId(window, &mut pid);
    }
    (pid != 0 && pid != std::process::id()).then_some(pid)
}
fn remember(window: HWND) {
    if let Some(pid) = external(window) {
        WORKSPACE.set((window, pid));
    }
}
pub fn remember_foreground() {
    remember(unsafe { GetForegroundWindow() });
}
pub fn restore_foreground() {
    unsafe {
        let active = GetForegroundWindow();
        if external(active).is_some() {
            remember(active);
            return;
        }
        let (prev, pid) = WORKSPACE.get();
        if external(prev) == Some(pid) {
            SetForegroundWindow(prev);
        }
    }
}

fn over_editor(front: HWND) -> bool {
    let mut cursor = POINT::default();
    let mut rect = RECT::default();
    unsafe {
        if GetCursorPos(&mut cursor) == 0 || GetWindowRect(front, &mut rect) == 0 {
            return false;
        }
        let scale = GetDpiForWindow(front).max(96) as f32 / 96.;
        let x = (cursor.x - rect.left) as f32 / scale;
        let y = (cursor.y - rect.top) as f32 / scale;
        (77.0..327.0).contains(&x) && (27.0..67.0).contains(&y)
    }
}

// Store only a Win32 handle value, never move a Slint component across threads.
#[derive(Clone, Copy)]
pub struct Overlay(usize);

/// Exclude just our own top-level surfaces for the duration of a GDI read.
/// The visible window, its placement, and keyboard focus never change.
struct CaptureGuard(Vec<(HWND, u32)>);
impl CaptureGuard {
    fn exclude(&mut self, w: HWND) {
        unsafe {
            if w.is_null() || IsWindowVisible(w) == 0 {
                return;
            }
            let mut affinity = WDA_NONE;
            GetWindowDisplayAffinity(w, &mut affinity);
            if affinity != WDA_EXCLUDEFROMCAPTURE
                && SetWindowDisplayAffinity(w, WDA_EXCLUDEFROMCAPTURE) != 0
            {
                self.0.push((w, affinity));
            }
        }
    }
}
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        for &(window, previous) in self.0.iter().rev() {
            unsafe {
                SetWindowDisplayAffinity(window, previous);
            }
        }
    }
}
impl Overlay {
    pub fn new(window: &slint::Window) -> Self {
        Self(hwnd(window).unwrap_or(null_mut()) as usize)
    }
    fn exclude(self) -> CaptureGuard {
        let mut guard = CaptureGuard(Vec::with_capacity(2));
        let front = self.0 as HWND;
        if !front.is_null() {
            let layer = unsafe { GetPropW(front, w!("SkydiveNeo.Backdrop")) };
            guard.exclude(layer);
            guard.exclude(front);
            if !guard.0.is_empty() {
                unsafe {
                    DwmFlush();
                }
            }
        }
        guard
    }
    pub fn diagnose(self) -> Result<()> {
        let front = self.0 as HWND;
        let layer = unsafe { GetPropW(front, w!("SkydiveNeo.Backdrop")) };
        let visible = || unsafe {
            IsWindowVisible(front) != 0
                && IsIconic(front) == 0
                && (layer.is_null() || IsWindowVisible(layer) != 0)
        };
        ensure!(visible(), "window not visible");
        let guard = self.exclude();
        let mut affinity = 0;
        let (front_ok, layer_ok) = unsafe {
            (
                GetWindowDisplayAffinity(front, &mut affinity) != 0
                    && affinity == WDA_EXCLUDEFROMCAPTURE,
                layer.is_null()
                    || GetWindowDisplayAffinity(layer, &mut affinity) != 0
                        && affinity == WDA_EXCLUDEFROMCAPTURE,
            )
        };
        eprintln!(
            "capture: excluded {} surfaces, front={front_ok} backdrop={layer_ok} visible={}",
            guard.0.len(),
            visible()
        );
        ensure!(front_ok && layer_ok, "surface missing capture exclusion");
        ensure!(visible(), "window hidden during read");
        let (target, _) = desktop::capture_with(&Config::default())?;
        target.verify()?;
        drop(guard);
        for w in [front, layer] {
            if !w.is_null() {
                ensure!(
                    unsafe { GetWindowDisplayAffinity(w, &mut affinity) != 0 }
                        && affinity == WDA_NONE,
                    "capture affinity was not restored"
                );
            }
        }
        ensure!(visible(), "window hidden after read");
        Ok(())
    }
    pub fn capture(self, cfg: &Config) -> Result<(Target, Frame)> {
        let _guard = self.exclude();
        desktop::capture_with(cfg)
    }
    // The desktop under the overlay is visible in captured frames. If the
    // requested point is under the panel, slide it aside instead of clicking
    // a client control. Nothing moves just because a task starts.
    pub fn clear_pointer(self, target: Target, action: &Action) -> Result<()> {
        let p = match action {
            Action::Click(p, ..) | Action::Scroll(p, ..) | Action::Move(p) => p,
            Action::MouseButton(Some(p), _) => p,
            Action::Path(path, _) if !path.is_empty() => &path[0],
            _ => return Ok(()),
        };
        let (x, y) = p.pixels(target.width, target.height);
        let front = self.0 as HWND;
        let mut rect = RECT::default();
        unsafe {
            if GetWindowRect(front, &mut rect) != 0
                && let Some(top) = avoid_point(rect, x, y, target.height)
            {
                ensure!(
                    SetWindowPos(
                        front,
                        null_mut(),
                        rect.left,
                        top,
                        0,
                        0,
                        SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER
                    ) != 0,
                    "悬浮窗移动失败"
                );
                DwmFlush();
            }
        }
        Ok(())
    }
}
fn avoid_point(rect: RECT, x: i32, y: i32, screen_height: i32) -> Option<i32> {
    if !(rect.left..rect.right).contains(&x) || !(rect.top..rect.bottom).contains(&y) {
        return None;
    }
    let height = rect.bottom - rect.top;
    let above = y - height - 18;
    let below = y + 18;
    Some(
        if above >= 0 && (below + height > screen_height || rect.top - above <= below - rect.top) {
            above
        } else {
            below.min((screen_height - height).max(0))
        },
    )
}

fn popup(style: u32) -> u32 {
    (style & !FRAME) | WS_POPUP
}

// Only the left logo and the status readout move the panel. Decide before
// WM_LBUTTONDOWN: stealing Slint's mouse capture mid-press loses its release.
fn panel_hit(x: i32, y: i32, dpi: u32) -> u32 {
    let scale = dpi.max(96) as f32 / 96.;
    let (x, y) = (x as f32 / scale, y as f32 / scale);
    if ((34.0..72.0).contains(&x) && (29.0..65.0).contains(&y))
        || ((44.0..282.0).contains(&x) && (89.0..115.0).contains(&y))
    {
        HTCAPTION
    } else {
        HTCLIENT
    }
}

pub(crate) fn hwnd(window: &slint::Window) -> Option<HWND> {
    let provider = window.window_handle();
    let raw = provider.window_handle().ok()?;
    let RawWindowHandle::Win32(win) = raw.as_raw() else {
        return None;
    };
    Some(win.hwnd.get() as HWND)
}

// Logical bounds of the glass surfaces in ui.rs: x, y, width, height, diameter.
type Shape = (f32, f32, f32, f32, f32);
fn surfaces(kind: usize, width: f32, height: f32) -> Vec<Shape> {
    if kind == REPLY {
        return vec![(24., 18., width - 48., height - 46., 36.)];
    }
    let mut shapes = vec![(24., 18., 476., 58., 58.), (34., 84., 456., 36., 36.)];
    if height > 200. {
        shapes.push((34., 130., 456., 222., 38.));
    }
    shapes
}

unsafe fn sync(front: HWND, layer: HWND, kind: usize, resize: bool) {
    if layer.is_null() {
        return;
    }
    unsafe {
        if IsIconic(front) != 0 || IsWindowVisible(front) == 0 {
            ShowWindow(layer, SW_HIDE);
            return;
        }
        let mut r = RECT::default();
        if GetWindowRect(front, &mut r) == 0 {
            return;
        }
        let (w, h) = (r.right - r.left, r.bottom - r.top);
        if resize || IsWindowVisible(layer) == 0 {
            let scale = GetDpiForWindow(front).max(96) as f32 / 96.;
            let shapes = surfaces(kind, w as f32 / scale, h as f32 / scale);
            composition::draw(layer, scale, &shapes);
        }
        SetWindowPos(
            layer,
            front,
            r.left,
            r.top,
            w,
            h,
            SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
        );
    }
}

// Preserve the popup style when winit reapplies flags during a resize, focus
// change or restore. No heap pointer crosses the callback boundary.
unsafe extern "system" fn frame_proc(
    front: HWND,
    msg: u32,
    wp: WPARAM,
    lp: LPARAM,
    kind: usize,
    data: usize,
) -> LRESULT {
    let layer = data as HWND;
    unsafe {
        match msg {
            WM_MOUSEACTIVATE => {
                remember_foreground();
                if kind == REPLY || !over_editor(front) {
                    return MA_NOACTIVATE as LRESULT;
                }
            }
            WM_ACTIVATE if wp as u16 != WA_INACTIVE as u16 => {
                remember(lp as HWND);
            }
            WM_NCHITTEST if kind == PANEL => {
                let mut rect = RECT::default();
                if GetWindowRect(front, &mut rect) != 0 {
                    // Screen coordinates can be negative on secondary displays.
                    let x = lp as i16 as i32 - rect.left;
                    let y = (lp >> 16) as i16 as i32 - rect.top;
                    return panel_hit(x, y, GetDpiForWindow(front)) as LRESULT;
                }
            }
            WM_SETCURSOR if kind == PANEL && lp as u16 == HTCAPTION as u16 => {
                SetCursor(LoadCursorW(null_mut(), IDC_SIZEALL));
                return 1;
            }
            WM_NCLBUTTONDBLCLK if wp == HTCAPTION as usize => return 0,
            WM_STYLECHANGING if wp as i32 == GWL_STYLE && lp != 0 => {
                let s = &mut *(lp as *mut STYLESTRUCT);
                s.styleNew = popup(s.styleNew);
            }
            WM_NCPAINT | WM_NCCALCSIZE => return 0,
            WM_NCACTIVATE => return 1,
            WM_SIZE if wp == SIZE_RESTORED as usize => {
                // Windows can discard the backing pixels on minimize while
                // the software renderer still considers its buffer reusable.
                let ret = DefSubclassProc(front, msg, wp, lp);
                InvalidateRect(front, null(), 0);
                return ret;
            }
            WM_WINDOWPOSCHANGED => {
                let resized = lp != 0 && (*(lp as *const WINDOWPOS)).flags & SWP_NOSIZE == 0;
                let ret = DefSubclassProc(front, msg, wp, lp);
                sync(front, layer, kind, resized);
                return ret;
            }
            WM_SHOWWINDOW if wp == 0 && !layer.is_null() => {
                ShowWindow(layer, SW_HIDE);
            }
            WM_NCDESTROY => {
                RemovePropW(front, w!("SkydiveNeo.Backdrop"));
                RemoveWindowSubclass(front, Some(frame_proc), kind);
                if !layer.is_null() {
                    composition::remove(layer);
                    DestroyWindow(layer);
                }
            }
            _ => {}
        }
        DefSubclassProc(front, msg, wp, lp)
    }
}

unsafe fn backdrop() -> HWND {
    unsafe {
        let class = w!("SkydiveNeo.Acrylic");
        let instance = GetModuleHandleW(null());
        // No background brush: the compositor supplies all glass pixels.
        RegisterClassW(&WNDCLASSW {
            lpfnWndProc: Some(DefWindowProcW),
            hInstance: instance,
            lpszClassName: class,
            ..Default::default()
        });
        let layer = CreateWindowExW(
            WS_EX_NOREDIRECTIONBITMAP
                | WS_EX_NOACTIVATE
                | WS_EX_TOOLWINDOW
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST,
            class,
            null(),
            WS_POPUP | WS_DISABLED,
            0,
            0,
            1,
            1,
            null_mut(),
            null_mut(),
            instance,
            null(),
        );
        if layer.is_null() {
            return layer;
        }
        let yes = 1i32;
        if DwmSetWindowAttribute(
            layer,
            DWMWA_USE_HOSTBACKDROPBRUSH as u32,
            (&yes as *const i32).cast(),
            4,
        ) < 0
        {
            DestroyWindow(layer);
            return null_mut();
        }
        layer
    }
}

/// Called on the Slint UI thread after show(). A hidden reply can receive a
/// new HWND when shown again. The subclass owns exactly one backdrop per HWND.
pub fn install(window: &slint::Window, reply: bool) {
    let Some(front) = hwnd(window) else { return };
    let kind = if reply { REPLY } else { PANEL };
    unsafe {
        let data = GetPropW(front, w!("SkydiveNeo.Backdrop"));
        if !data.is_null() {
            sync(front, data as HWND, kind, true);
            return;
        }
        let layer = backdrop();
        if SetWindowSubclass(front, Some(frame_proc), kind, layer as usize) == 0 {
            if !layer.is_null() {
                composition::remove(layer);
                DestroyWindow(layer);
            }
            return;
        }
        if !layer.is_null() {
            SetPropW(front, w!("SkydiveNeo.Backdrop"), layer);
        }
        let style = GetWindowLongW(front, GWL_STYLE) as u32;
        SetWindowLongW(front, GWL_STYLE, popup(style) as i32);
        SetWindowPos(
            front,
            null_mut(),
            0,
            0,
            0,
            0,
            SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        );
        sync(front, layer, kind, true);
    }
    window.request_redraw();
}

pub fn borderless(window: &slint::Window) -> bool {
    hwnd(window).is_some_and(|h| unsafe { GetWindowLongW(h, GWL_STYLE) as u32 & FRAME == 0 })
}

#[test]
fn panel_moves_only_for_covered_pointer_actions() {
    let r = RECT {
        left: 120,
        top: 30,
        right: 780,
        bottom: 215,
    };
    assert_eq!(avoid_point(r, 90, 60, 1080), None);
    assert_eq!(avoid_point(r, 640, 250, 1080), None);
    for top in [0, 340, 895] {
        let r = RECT {
            top,
            bottom: top + 185,
            ..r
        };
        let y = top + 80;
        let new_top = avoid_point(r, 440, y, 1080).unwrap();
        assert!(new_top >= 0 && new_top + 185 <= 1080);
        assert!(!(new_top..new_top + 185).contains(&y));
    }
}

#[test]
fn drag_handles_exclude_every_control_at_common_dpis() {
    for dpi in [96, 120, 144, 168, 192, 240] {
        let hit = |x: i32, y: i32| panel_hit(x * dpi / 96, y * dpi / 96, dpi as u32);
        assert_eq!(hit(54, 47), HTCAPTION);
        assert_eq!(hit(190, 102), HTCAPTION);
        for (x, y) in [
            (77, 47),
            (295, 47),
            (360, 47),
            (427, 47),
            (475, 47),
            (294, 102),
            (322, 102),
            (387, 102),
            (436, 102),
            (466, 102),
            (90, 194),
            (150, 320),
            (370, 320),
        ] {
            assert_eq!(hit(x, y), HTCLIENT, "({x},{y}) at {dpi} DPI");
        }
    }
}

#[test]
fn glass_leaves_clear_margins_and_gaps() {
    for (kind, w, h, count) in [
        (PANEL, 524., 148., 2),
        (PANEL, 524., 380., 3),
        (REPLY, 504., 159., 1),
    ] {
        let shapes = surfaces(kind, w, h);
        assert_eq!(shapes.len(), count);
        let mut bottom = 0.;
        for (x, y, width, height, diameter) in shapes {
            assert!(x >= 24. && x + width <= w - 24.);
            assert!(y >= bottom + 8. && y + height <= h - 28.);
            assert!(diameter > 0. && diameter <= height.min(width));
            bottom = y + height;
        }
    }
}

#[test]
fn strip_frame_without_changing_window_state() {
    for style in [
        0x16ca0000,
        WS_OVERLAPPEDWINDOW | WS_VISIBLE | WS_MINIMIZE,
        WS_POPUP | WS_CLIPCHILDREN,
    ] {
        let new = popup(style);
        assert_eq!(new & FRAME, 0);
        assert_eq!(new & !WS_POPUP, style & !(FRAME | WS_POPUP));
        assert_eq!(new, popup(new));
    }
}
