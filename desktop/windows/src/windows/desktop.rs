use crate::{
    action::{Action, Button, Point},
    media::Frame,
};
use anyhow::{Result, bail, ensure};
use std::{
    mem::size_of,
    ptr::null_mut,
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Graphics::Gdi::*,
    UI::{HiDpi::*, Input::KeyboardAndMouse::*, WindowsAndMessaging::*},
};

pub fn init_dpi() {
    // Must be called before creating the first HWND.
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

pub fn display() -> (i32, i32) {
    unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub width: i32,
    pub height: i32,
    window: usize,
    process: u32,
}
impl Target {
    fn current() -> Self {
        unsafe {
            let h = GetForegroundWindow();
            let mut process = 0;
            GetWindowThreadProcessId(h, &mut process);
            Self {
                width: GetSystemMetrics(SM_CXSCREEN),
                height: GetSystemMetrics(SM_CYSCREEN),
                window: h as usize,
                process,
            }
        }
    }

    pub fn description(&self, a: &Action) -> String {
        a.describe(self.width, self.height)
    }

    pub fn verify(&self) -> Result<()> {
        ensure!(
            self.window != 0
                && self.process != 0
                && self.process != std::process::id()
                && *self == Self::current(),
            "目标窗口或分辨率已改变，已停止。请重新开始"
        );
        Ok(())
    }
}

// The desktop DC must be released on its owning thread. Do not hold GDI objects across await.
struct Surface {
    screen: HDC,
    temp: HDC,
    bitmap: HBITMAP,
}
impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            if !self.temp.is_null() {
                DeleteDC(self.temp);
            }
            if !self.bitmap.is_null() {
                DeleteObject(self.bitmap);
            }
            if !self.screen.is_null() {
                ReleaseDC(null_mut(), self.screen);
            }
        }
    }
}

pub fn capture() -> Result<(Target, Frame)> {
    capture_with(&crate::config::Config::default())
}
pub fn capture_with(cfg: &crate::config::Config) -> Result<(Target, Frame)> {
    let target = Target::current();
    let (w, h) = (target.width, target.height);
    ensure!(w > 0 && h > 0, "无法取得主显示器尺寸");
    let ratio = (cfg.max_edge as f64 / w.max(h) as f64).min(1.);
    let (dw, dh) = (
        (w as f64 * ratio).round() as i32,
        (h as f64 * ratio).round() as i32,
    );
    let mut pixels = vec![0u8; (dw * dh * 4) as usize];
    // 32-bpp BI_RGB rows are DWORD aligned. Negative biHeight requests top-down scanlines.
    unsafe {
        let mut dc = Surface {
            screen: GetDC(null_mut()),
            temp: null_mut(),
            bitmap: null_mut(),
        };
        ensure!(!dc.screen.is_null(), "GetDC");
        dc.temp = CreateCompatibleDC(dc.screen);
        dc.bitmap = CreateCompatibleBitmap(dc.screen, dw, dh);
        ensure!(!dc.temp.is_null() && !dc.bitmap.is_null(), "GDI bitmap");
        let old = SelectObject(dc.temp, dc.bitmap);
        ensure!(!old.is_null(), "SelectObject");
        SetStretchBltMode(dc.temp, HALFTONE);
        let copied = StretchBlt(
            dc.temp,
            0,
            0,
            dw,
            dh,
            dc.screen,
            0,
            0,
            w,
            h,
            SRCCOPY | CAPTUREBLT,
        );
        SelectObject(dc.temp, old);
        ensure!(copied != 0, "StretchBlt");
        let mut info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: dw,
                biHeight: -dh,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };
        ensure!(
            GetDIBits(
                dc.screen,
                dc.bitmap,
                0,
                dh as u32,
                pixels.as_mut_ptr().cast(),
                &mut info,
                DIB_RGB_COLORS
            ) == dh,
            "GetDIBits"
        );
    }
    Ok((
        target,
        Frame::encode(dw as u16, dh as u16, &pixels, cfg.jpeg_quality as u8)?,
    ))
}

fn mouse(flags: u32, data: i32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dwFlags: flags,
                mouseData: data as u32,
                ..Default::default()
            },
        },
    }
}
fn key(vk: u16, scan: u16, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: scan,
                dwFlags: flags,
                ..Default::default()
            },
        },
    }
}
fn virtual_key(name: &str) -> Result<u16> {
    Ok(match name {
        "ctrl" | "control" => VK_CONTROL,
        "shift" => VK_SHIFT,
        "win" => VK_LWIN,
        "alt" => VK_MENU,
        "delete" => VK_DELETE,
        s if s.starts_with('f') && s.len() > 1 => {
            let n = s[1..].parse::<u16>()?;
            ensure!((1..=12).contains(&n), "未知功能键");
            VK_F1 + n - 1
        }
        "enter" | "return" => VK_RETURN,
        "esc" | "escape" => VK_ESCAPE,
        "space" => VK_SPACE,
        "tab" => VK_TAB,
        "backspace" => VK_BACK,
        "left" => VK_LEFT,
        "right" => VK_RIGHT,
        "up" => VK_UP,
        "down" => VK_DOWN,
        "home" => VK_HOME,
        "end" => VK_END,
        "pageup" => VK_PRIOR,
        "pagedown" => VK_NEXT,
        s if s.len() == 1 && s.as_bytes()[0].is_ascii_alphanumeric() => {
            s.as_bytes()[0].to_ascii_uppercase() as u16
        }
        _ => bail!("未知按键"),
    })
}

// Build a single paired batch before touching the desktop; tests inspect this plan without injecting input.
fn plan(action: &Action) -> Result<(Option<Point>, Vec<INPUT>)> {
    let mut events = vec![];
    let pos = match action {
        Action::Click(point, button, count) => {
            let (down, up) = match button {
                Button::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                Button::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                Button::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
            };
            for _ in 0..*count {
                events.extend([mouse(down, 0), mouse(up, 0)]);
            }
            Some(*point)
        }
        Action::Move(point) => Some(*point),
        Action::Scroll(point, d, h) => {
            events.push(mouse(
                if *h {
                    MOUSEEVENTF_HWHEEL
                } else {
                    MOUSEEVENTF_WHEEL
                },
                *d,
            ));
            Some(*point)
        }
        Action::Text(text) => {
            // Unicode LF is text, not a physical Enter press.
            for c in text.replace('\n', "\r\n").encode_utf16() {
                events.extend([
                    key(0, c, KEYEVENTF_UNICODE),
                    key(0, c, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                ]);
            }
            None
        }
        Action::Keys(keys) => {
            let codes = keys
                .iter()
                .map(|k| virtual_key(k))
                .collect::<Result<Vec<_>>>()?;
            for &c in &codes {
                events.push(key(c, 0, 0));
            }
            for &c in codes.iter().rev() {
                events.push(key(c, 0, KEYEVENTF_KEYUP));
            }
            None
        }
        Action::Wait(_) | Action::Screenshot => None,
        _ => bail!("需要有状态执行器"),
    };
    Ok((pos, events))
}

fn pressed(vk: u16) -> bool {
    unsafe { GetAsyncKeyState(vk as i32) < 0 }
}

/// Drive dispatches only parsed actions and rechecks the captured target before input.
fn inject(events: &[INPUT]) -> Result<()> {
    if !events.is_empty() {
        let n = unsafe {
            SendInput(
                events.len() as u32,
                events.as_ptr(),
                size_of::<INPUT>() as i32,
            )
        };
        ensure!(n as usize == events.len(), "Windows 未接受全部输入，已中止");
    }
    Ok(())
}
fn cursor() -> Result<(i32, i32)> {
    let mut p = windows_sys::Win32::Foundation::POINT::default();
    ensure!(unsafe { GetCursorPos(&mut p) } != 0, "读取指针失败");
    Ok((p.x, p.y))
}
fn move_to(target: Target, x: i32, y: i32) -> Result<()> {
    target.verify()?;
    ensure!(
        (0..target.width).contains(&x) && (0..target.height).contains(&y),
        "指针超出主屏"
    );
    let mut pid = 0;
    unsafe {
        GetWindowThreadProcessId(
            WindowFromPoint(windows_sys::Win32::Foundation::POINT { x, y }),
            &mut pid,
        );
        ensure!(pid != std::process::id(), "操作位置被悬浮窗遮挡，已停止");
        ensure!(SetCursorPos(x, y) != 0, "移动指针失败");
    }
    Ok(())
}

/// A hold belongs to exactly one Drive goal. Cancellation and all errors release it.
#[derive(Default)]
pub struct Inputs {
    left: bool,
    held: Option<u16>,
}
impl Drop for Inputs {
    fn drop(&mut self) {
        if self.left {
            let _ = inject(&[mouse(MOUSEEVENTF_LEFTUP, 0)]);
        }
        if let Some(vk) = self.held {
            let _ = inject(&[key(vk, 0, KEYEVENTF_KEYUP)]);
        }
    }
}
impl Inputs {
    pub fn holding(&self) -> bool {
        self.left || self.held.is_some()
    }
    fn left(&mut self, down: bool) -> Result<()> {
        ensure!(self.left != down, "鼠标按放失配");
        inject(&[mouse(
            if down {
                MOUSEEVENTF_LEFTDOWN
            } else {
                MOUSEEVENTF_LEFTUP
            },
            0,
        )])?;
        self.left = down;
        Ok(())
    }
    pub async fn apply(&mut self, target: Target, action: &Action) -> Result<()> {
        target.verify()?;
        for vk in [
            VK_CONTROL, VK_SHIFT, VK_MENU, VK_LWIN, VK_RWIN, VK_ESCAPE, VK_LBUTTON, VK_RBUTTON,
        ] {
            if Some(vk) != self.held && !(self.left && vk == VK_LBUTTON) {
                ensure!(!pressed(vk), "请先释放按键");
            }
        }
        let at = |p: Point| {
            let (x, y) = p.pixels(target.width, target.height);
            move_to(target, x, y)
        };
        match action {
            Action::KeyState(k, down) => {
                let vk = virtual_key(k)?;
                if *down {
                    ensure!(!self.holding() && !pressed(vk), "按键已经按住");
                    inject(&[key(vk, 0, 0)])?;
                    self.held = Some(vk);
                } else {
                    ensure!(self.held == Some(vk), "只释放本轮按住的按键");
                    inject(&[key(vk, 0, KEYEVENTF_KEYUP)])?;
                    self.held = None;
                }
            }
            Action::MouseButton(p, down) => {
                if let Some(p) = p {
                    at(*p)?;
                }
                self.left(*down)?;
            }
            Action::Relative(dx, dy) => {
                let (x, y) = cursor()?;
                move_to(target, x + dx, y + dy)?;
            }
            Action::Path(points, drag) => {
                ensure!(!points.is_empty() && !self.left, "路径或按键状态错误");
                let mut rest = points.as_slice();
                if *drag {
                    if points.len() > 1 {
                        at(points[0])?;
                        rest = &points[1..];
                    }
                    self.left(true)?;
                }
                for p in rest {
                    let (x, y) = cursor()?;
                    let (bx, by) = p.pixels(target.width, target.height);
                    let n = (24 / rest.len() as i32).max(1);
                    for i in 1..=n {
                        move_to(target, x + (bx - x) * i / n, y + (by - y) * i / n)?;
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
                if *drag {
                    self.left(false)?;
                }
            }
            _ => {
                if self.holding() {
                    ensure!(
                        matches!(
                            action,
                            Action::Move(_) | Action::Screenshot | Action::Wait(_)
                        ) || (self.held.is_some() && matches!(action, Action::Click(..))),
                        "请先释放本轮按键"
                    );
                }
                let (pos, events) = plan(action)?;
                if let Some(p) = pos {
                    at(p)?;
                }
                target.verify()?;
                if let Err(e) = inject(&events) {
                    // A partially accepted batch must not leave synthetic modifiers down.
                    if let Action::Keys(keys) = action {
                        for k in keys.iter().rev() {
                            let _ = inject(&[key(virtual_key(k)?, 0, KEYEVENTF_KEYUP)]);
                        }
                    }
                    if let Action::Click(_, b, _) = action {
                        let up = match b {
                            Button::Left => MOUSEEVENTF_LEFTUP,
                            Button::Middle => MOUSEEVENTF_MIDDLEUP,
                            Button::Right => MOUSEEVENTF_RIGHTUP,
                        };
                        let _ = inject(&[mouse(up, 0)]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Escape {
    down: bool,
    last: Option<Instant>,
}
impl Escape {
    pub fn poll(&mut self) -> bool {
        self.tick(pressed(VK_ESCAPE), Instant::now())
    }
    fn tick(&mut self, held: bool, now: Instant) -> bool {
        let edge = held && !self.down;
        self.down = held;
        edge && self
            .last
            .replace(now)
            .is_some_and(|t| now.duration_since(t) <= Duration::from_millis(550))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn escape_edges() {
        let mut k = Escape::default();
        let t = Instant::now();
        assert!(!k.tick(true, t));
        assert!(!k.tick(true, t));
        assert!(!k.tick(false, t));
        assert!(!k.tick(true, t + Duration::from_secs(1)));
        assert!(!k.tick(false, t + Duration::from_secs(1)));
        assert!(k.tick(true, t + Duration::from_millis(1550)));
    }
    #[test]
    fn paired_input() {
        let (_, e) = plan(&Action::Text("中🚀".into())).unwrap();
        assert_eq!(e.len(), 6);
        let (_, e) = plan(&Action::Keys(vec!["ctrl".into(), "c".into()])).unwrap();
        assert_eq!(e.len(), 4);
        unsafe {
            assert_eq!(e[0].Anonymous.ki.wVk, VK_CONTROL);
            assert_eq!(e[3].Anonymous.ki.dwFlags, KEYEVENTF_KEYUP);
        }
    }
}
