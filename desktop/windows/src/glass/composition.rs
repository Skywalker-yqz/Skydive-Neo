use std::cell::RefCell;
use windows::{
    System::{DispatcherQueue, DispatcherQueueController},
    UI::Composition::{Compositor, Desktop::DesktopWindowTarget},
    Win32::{
        Foundation::HWND,
        System::WinRT::{
            Composition::ICompositorDesktopInterop, CreateDispatcherQueueController, DQTAT_COM_STA,
            DQTYPE_THREAD_CURRENT, DispatcherQueueOptions,
        },
    },
    core::{Interface, Result},
};
use windows_numerics::{Vector2, Vector3};

struct Context {
    targets: Vec<(HWND, DesktopWindowTarget)>,
    compositor: Compositor,
    _queue: Option<DispatcherQueueController>,
}

impl Context {
    fn new() -> Result<Self> {
        let queue = if DispatcherQueue::GetForCurrentThread().is_ok() {
            None
        } else {
            Some(unsafe {
                CreateDispatcherQueueController(DispatcherQueueOptions {
                    dwSize: size_of::<DispatcherQueueOptions>() as u32,
                    threadType: DQTYPE_THREAD_CURRENT,
                    apartmentType: DQTAT_COM_STA,
                })?
            })
        };
        Ok(Self {
            targets: Vec::new(),
            compositor: Compositor::new()?,
            _queue: queue,
        })
    }
    fn draw(&mut self, hwnd: HWND, scale: f32, shapes: &[super::Shape]) -> Result<()> {
        let c = &self.compositor;
        let root = c.CreateContainerVisual()?;
        let brush = c.CreateHostBackdropBrush()?;
        for &(x, y, w, h, d) in shapes {
            let size = Vector2 {
                X: w * scale,
                Y: h * scale,
            };
            let geometry = c.CreateRoundedRectangleGeometry()?;
            geometry.SetSize(size)?;
            let r = d * scale / 2.;
            geometry.SetCornerRadius(Vector2 { X: r, Y: r })?;
            let sprite = c.CreateSpriteVisual()?;
            sprite.SetSize(size)?;
            sprite.SetOffset(Vector3 {
                X: x * scale,
                Y: y * scale,
                Z: 0.,
            })?;
            sprite.SetClip(&c.CreateGeometricClipWithGeometry(&geometry)?)?;
            sprite.SetBrush(&brush)?;
            root.Children()?.InsertAtTop(&sprite)?;
        }
        if let Some((_, target)) = self.targets.iter().find(|t| t.0 == hwnd) {
            return target.SetRoot(&root);
        }
        let interop: ICompositorDesktopInterop = c.cast()?;
        let target = unsafe { interop.CreateDesktopWindowTarget(hwnd, false)? };
        target.SetRoot(&root)?;
        self.targets.push((hwnd, target));
        Ok(())
    }
}

// WinRT objects live exclusively on the Slint UI thread. A platform without
// host backdrop support simply displays the transparent Slint surfaces.
thread_local! {static CTX:RefCell<Option<Context>>=const {RefCell::new(None)};}
pub(super) fn draw(layer: super::HWND, scale: f32, shapes: &[super::Shape]) {
    let _ = CTX.try_with(|cell| {
        let Ok(mut state) = cell.try_borrow_mut() else {
            return;
        };
        let context = match state.as_mut() {
            Some(c) => c,
            None => match Context::new() {
                Ok(c) => state.insert(c),
                Err(e) => {
                    eprintln!("Compositor: {e}");
                    return;
                }
            },
        };
        if let Err(e) = context.draw(HWND(layer), scale, shapes) {
            eprintln!("Backdrop: {e}");
        }
    });
}
pub(super) fn remove(layer: super::HWND) {
    let _ = CTX.try_with(|cell| {
        if let Ok(mut state) = cell.try_borrow_mut()
            && let Some(ctx) = state.as_mut()
        {
            ctx.targets.retain(|item| item.0 != HWND(layer));
        }
    });
}
