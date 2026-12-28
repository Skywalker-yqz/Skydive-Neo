slint::slint! {
    #[edition = "1.19"]
    import { ScrollView } from "std-widgets.slint";

    export struct VadBar { level: float, speech: bool }

    // The native blur is underneath these translucent surfaces. Shadow margins
    // are part of the window, not the control's content or its hit target.
    component Surface inherits Rectangle {
        in property <bool> emphasis;
        in property <bool> raised;
        in property <length> radius;
        border-radius: radius;
        border-width: 1px;
        border-color: @linear-gradient(158deg, #e1f6ff66, #e3f4ff22 46%, #91bbe242);
        background: @linear-gradient(125deg, #363f50d1, #202838d9 48%, #242739ce);
        drop-shadow-color: raised ? #06112368 : #0208194f;
        drop-shadow-blur: raised ? 21px : 15px;
        drop-shadow-offset-y: raised ? 8px : 5px;
        Rectangle {
            border-radius: root.radius;
            border-width: 1.3px;
            border-color: @linear-gradient(114deg,#8de6fa,#79b8f1a8,#ab9effc0);
            opacity: root.emphasis ? 0.92 : 0;
            animate opacity { duration: 190ms; easing: ease-in-out; }
        }
    }

    component Control inherits Rectangle {
        in property <bool> enabled: true;
        in property <bool> accent;
        in property <bool> danger;
        in property <string> label;
        in property <string> glyph;
        in property <float> tilt;
        callback hit();
        border-radius: self.height / 2;
        background: !enabled ? transparent : touch.pressed ? #ffffff36 :
            touch.has-hover ? (danger ? #ff788b45 : #ffffff24) : accent ? #80dbff20 : transparent;
        animate background {duration: 130ms; easing: ease-out;}
        property <color> ink: !enabled ? #ffffff55 : danger && touch.has-hover ? #ffd5dc :
            accent ? #a3ecff : touch.has-hover ? white : #dbe1ef;
        animate ink {duration: 130ms;}
        if root.glyph != "": Path {
            x: root.label == "" ? (parent.width - self.width)/2 : 9px;
            y: (parent.height - self.height)/2;
            width: 16px; height: 16px; viewbox-width: 20; viewbox-height: 20;
            stroke: root.ink; stroke-width: 1.25px; stroke-line-cap: round;
            commands: root.glyph;
            transform-rotation: root.tilt * 1deg;
            animate transform-rotation {duration: 180ms; easing: ease-in-out;}
        }
        if root.label != "": Text {
            x: root.glyph == "" ? 0px : 26px; y: 0px; height: parent.height;
            width: parent.width - self.x - (root.glyph == "" ? 0px : 7px);
            horizontal-alignment: center; vertical-alignment: center;
            text: root.label; font-size: 12px; font-weight: 500; color: root.ink;
        }
        touch := TouchArea {
            enabled: root.enabled; mouse-cursor: pointer;
            clicked => {root.hit();}
        }
    }

    component Dot inherits Rectangle {
        in property <color> tint;
        width: 6px; height: 6px; border-radius: 3px; background: tint;
        drop-shadow-color: tint.transparentize(0.5); drop-shadow-blur: 6px;
    }

    export component Reply inherits Window {
        title: "SkydiveNeo · Reply";
        no-frame: true; always-on-top: true; background: transparent;
        width: 504px; height: min(320px, body.preferred-height) + 105px;
        default-font-family: "Microsoft YaHei UI";
        in property <string> message;
        in property <int> seconds;
        in property <bool> failed;
        in property <bool> presented;
        callback dismiss();
        public function rewind(){ scroll.content-y=0px; }
        Surface {
            x: 24px; y: 18px; width: 456px; height: root.height - 46px; radius: 18px;
            raised: true;
            Rectangle {
                x: 1px; y: 1px; width: parent.width - 2px; height: parent.height - 2px;
                background: #141c2b60; border-radius: 17px;
            }
            Dot { x: 18px; y: 17px; tint: root.failed ? #ff9b99 : #90e0fd; }
            Text { x: 32px; y: 10px; height: 20px; text: "SkydiveNeo"; font-family: "Segoe UI"; font-weight: 600; font-size: 12px; color: #c9d6e8; }
            Text { x: 386px; y: 10px; height: 20px; width: 50px; horizontal-alignment: right; text: root.seconds+"s"; font-size: 11px; color: #acb7cb; }
            scroll := ScrollView {
                x: 18px; y: root.presented ? 34px : 40px; width: parent.width - 36px;
                height: min(320px, body.preferred-height);
                content-width: self.visible-width;
                body := Text {
                    x:0; y:0; width: parent.visible-width;
                    text: root.message; wrap: char-wrap; font-size: 14px; color: #f6f9ff;
                    opacity: root.presented ? 1 : 0;
                    animate opacity {duration: 180ms; easing: ease-out;}
                }
            }
            Rectangle {
                x: 20px; y: parent.height - 7px; height: 1px; border-radius: 0.5px;
                width: (parent.width - 40px) * root.seconds / 15;
                background: #95e9ff66;
                animate width {duration: 1s; easing: linear;}
            }
            TouchArea { height:32px; clicked => {root.dismiss();} }
        }
    }

    export component Panel inherits Window {
        title: "SkydiveNeo"; no-frame: true; always-on-top: true; background: transparent;
        width: 524px; height: root.drawer > 0 ? 380px : 148px;
        default-font-family: "Microsoft YaHei UI";
        in property <bool> busy;
        in property <bool> failed;
        in property <bool> online;
        in property <bool> listening;
        in property <bool> continuous;
        in property <bool> following;
        in property <bool> controlling;
        in property <[VadBar]> levels;
        in property <string> context-label: "--/131K";
        in property <string> thinking: "med·200";
        in property <string> latency: "--ms";
        in property <string> headline: "等待指令";
        in property <string> detail: "输入指令后按 Enter，或点击麦克风说话。发送时会上传主屏截图和语音。";
        in property <string> metrics: continuous ? "连续语音  ·  静音 30 秒暂停  ·  双击 Esc 停止" : "主显示器   ·   16 kHz   ·   双击 Esc 停止";
        in property <bool> offline;
        in-out property <string> prompt;
        in-out property <bool> expanded;
        callback preferences();
        callback request(string);
        property <float> drawer: expanded ? 1 : 0;
        animate drawer { duration: 180ms; easing: ease-out; }
        property <string> hint: following ? (listening ? "继续说话…  ·  正在监听" : "准备继续对话…") : controlling ? (listening ? "操作中 · 可说话打断" : "Controlling computer…") : listening ? "Listening…"  : busy ? "Thinking…" : "Control computer";
        property <bool> typed: root.prompt != "" && !root.busy && !root.following;
        property <bool> in-progress: root.busy || root.following;
        property <color> status: failed ? #ff998c : busy ? #81ddff : online ? #63dbc4 : #adb8c8;
        function go() {
            if root.busy || root.following { root.request("stop"); }
            else if root.typed {root.request("text");}
            else {root.request("mic");}
        }


        pill := Surface {
            x: 24px; y: 18px; width: 476px; height: 58px; radius: 29px;
            raised: true; emphasis: editor.has-focus || root.busy;
            // The logo and the lower metrics are native drag handles in glass.rs.
            for value[i] in [0.28,0.70,1.0,0.57,0.23]: Rectangle {
                x: 20px + i * 4px; width: 2.5px; border-radius: 1.25px;
                property <float> signal: root.busy && !root.listening ?
                    0.50 + 0.43 * Math.sin(360deg * animation-tick()/1100ms - i*48deg) : value;
                height: 3px + 17px * signal;
                y: (parent.height - self.height)/2;
                background: i < 2 ? #a2ebff : i == 2 ? #85ccff : #a6adff;
                animate height {duration: root.listening ? 75ms : root.busy ? 0ms : 170ms; easing: ease-out;}
            }
            if !root.typed: Text {
                x: 53px; y: 0; width: 250px; height: 58px; text: root.hint;
                color: root.in-progress ? #f6fbff : #e2e8f2; font-family: "Segoe UI";
                font-weight: 500; font-size: 17px; vertical-alignment: center;
            }
            editor := TextInput {
                x: 53px; y: 9px; width: 250px; height: 40px; single-line: true;
                font-size: 16px; color: white; vertical-alignment: center;
                enabled: !root.in-progress; visible: self.enabled;
                text <=> root.prompt;
                accepted => { if root.typed {root.request("text");} }
            }
            // Fixed slots immediately before the mic. Only live audio drives
            // the heights, never the busy animation on the left.
            for bin[i] in root.levels: Rectangle {
                x: 318px + i * 3.5px; width: 2px; border-radius: 1px;
                y: (parent.height - self.height) / 2;
                height: !root.listening ? 3.5px :
                    4px + bin.level * (bin.speech ? 18px : 7px);
                background: !root.listening ? #afc4dc77 :
                    bin.speech ? #88e6ff : #bbd4eeaa;
                animate height { duration: 48ms; easing: ease-out; }
                animate background { duration: 60ms; easing: ease-out; }
            }
            mic := Rectangle {
                property <length> diameter: mic-tap.pressed ? 32px : mic-tap.has-hover ? 40px : 36px;
                animate diameter { duration: 150ms; easing: ease-out; }
                x: 403px - diameter/2; y: (parent.height - diameter)/2;
                width: diameter; height: diameter; border-radius: diameter/2;
                background: root.busy ? #80d8ff40 : root.typed ? #90dfff : mic-tap.has-hover ? #ffffff30 : #ffffff12;
                border-width: 1px; border-color: root.busy ? #83dfff9a : #ffffff1f;
                animate background, border-color {duration: 140ms;}
                if !root.typed && !root.busy: Path {
                    width: 17px; height: 20px; viewbox-width: 18; viewbox-height: 22;
                    stroke: #e6f2ff; stroke-width: 1.5px; stroke-line-cap: round;
                    commands: "M5.7 5 A3.3 3.3 0 0 1 12.3 5 L12.3 10 A3.3 3.3 0 0 1 5.7 10 Z M2.4 9.5 L2.4 10 A6.6 6.6 0 0 0 15.6 10 L15.6 9.5 M9 16.8 V20 M6 20 H12";
                }
                if root.typed: Path {
                    width: 18px; height: 18px; viewbox-width: 20; viewbox-height: 20; stroke: #142434;
                    stroke-width: 1.8px; stroke-line-cap: round; commands: "M10 17 V3 M3.5 9.5 L10 3 L16.5 9.5";
                }
                if root.busy: Rectangle { width: 10px; height: 10px; border-radius: 2px; background: #c5f4ff; }
                mic-tap := TouchArea { mouse-cursor: pointer; clicked => {root.go();} }
            }
            Rectangle { x: 431px; width: 1px; height: 17px; background: #ffffff26; }
            Control {
                x: 437px; width: 28px; height: 28px; danger: true;
                glyph: "M5 5 L15 15 M15 5 L5 15";
                hit => {root.request(root.in-progress ? "stop" : "quit");}
            }
        }

        Surface {
            x: 34px; y: 84px; width: 456px; height: 36px; radius: 18px;
            Dot { x: 16px; tint: root.status; }
            Text {
                x: 30px; width: 74px; text: root.context-label == "--/131K" ?
                    (root.failed ? "请求失败" : root.offline ? "本地模拟" : root.online ? "已连接" : "未连接") : root.context-label;
                color: #e0e6ef; font-size: 11.5px; font-weight: 500; vertical-alignment: center;
            }
            Text {
                x: 108px; width: 84px; text: root.thinking; color: #aedcff;
                font-family: "Consolas"; font-size: 12px; vertical-alignment: center;
            }
            Text {
                x: 195px; width: 54px; text: root.latency; color: #becbdc;
                font-family: "Consolas"; font-size: 12px; vertical-alignment: center;
            }
            Rectangle {x: 252px; width: 1px; height: 14px; background: #ffffff23;}
            Control {
                x: 260px; width: 57px; height: 26px; accent: true;
                label: root.busy || root.following ? "停止" : root.typed ? "发送" : "开始";
                glyph: root.busy ? "M7 4 V16 M13 4 V16" : "M6 4 L15 10 L6 16 Z";
                hit => {root.go();}
            }
            Control { x: 319px; width: 68px; height: 26px; label: "新对话"; glyph: "M4 10 H16 M10 4 V16"; hit => {root.request("reset");} }
            Control {
                x: 388px; width: 29px; height: 26px; enabled: !root.in-progress;
                glyph: "M2 6 H5 M9 6 H18 M2 14 H11 M15 14 H18 M9 6 A2 2 0 1 0 5 6 A2 2 0 1 0 9 6 M15 14 A2 2 0 1 0 11 14 A2 2 0 1 0 15 14";
                hit => {root.preferences();}
            }
            Control {
                x: 418px; width: 29px; height: 26px; tilt: root.expanded ? 180 : 0;
                glyph: "M4 7 L10 13 L16 7";
                hit => {root.expanded = !root.expanded;}
            }
        }
        if root.drawer > 0: Surface {
            x: 34px; y: 130px; width: 456px; height: 222px; radius: 19px;
            opacity: root.drawer; raised: true;
            VerticalLayout {
                x: 18px; y: 16px + 8px * (1-root.drawer); width: 420px; height: 190px;
                spacing: 10px;
                Text { text: root.headline; color: root.failed ? #ffaca9 : #f1f6ff; font-size: 15px; font-weight: 600; }
                ScrollView {
                    content-width: self.visible-width;
                    Text { x: 0; y: 0; width: parent.visible-width; text: root.detail; color: #dde6f6; font-size: 13px; wrap: char-wrap; }
                }
                Text { text: root.metrics; font-size: 11.5px; color: #aab9cd; overflow: elide; }
                HorizontalLayout {
                    height: 32px; spacing: 10px;
                    Control { label: root.in-progress ? "停止 / 丢弃" : "离线演示"; danger: root.in-progress; hit => {root.request(root.in-progress ? "stop" : "demo");} }
                    Control { label: "检测连接"; accent: true; enabled: !root.busy; hit => {root.request("health");} }
                }
            }
        }
    }
}
